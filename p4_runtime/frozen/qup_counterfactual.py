"""Test alternate reference sets against independent reciprocal-gallery support."""

import torch

from qup import REFERENCES, _inputs


@torch.inference_mode()
def apply_votes(graph, context):
    # Counterfactual whole-set ranking checks related to retrieval verification.
    # https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/iccv2007.pdf
    # Use an alternate image only to evaluate the selected set. A B5.2 slot
    # always keeps its physical reference identity and its A4 position.
    direct, candidates, refs, _, native, _, _ = _inputs(graph, context)
    gallery = context['gallery']
    vectors = gallery[candidates]
    backup_indices = candidates[:, REFERENCES:REFERENCES + 4]
    backup = gallery[backup_indices]
    alternative = (3. - 2. * torch.bmm(vectors, backup.transpose(1, 2)).clamp(-1., 1.)).reciprocal()
    alternative *= direct[:, None, REFERENCES:REFERENCES + 4]
    alternative = alternative.masked_fill(candidates[..., None].eq(backup_indices[:, None]), 0.)

    # Build an independent target on legal candidate indices using end-to-end
    # reciprocal 8NN links to the high-direct part of the slate.
    neighbors = context['neighbors']
    target_candidates = candidates[:, :18]
    outgoing = neighbors[candidates][:, :, None].eq(target_candidates[:, None, :, None]).any(-1)
    incoming = neighbors[target_candidates][:, None].eq(candidates[:, :, None, None]).any(-1)
    independent = (outgoing & incoming).float() * direct[:, None, :18]
    independent = independent.sum(-1) / independent.gt(0.).sum(-1).clamp_min(1.)
    observed = independent.gt(0.)
    full = direct + native.sum(-1) / REFERENCES
    swapped = full[..., None, None] + (alternative[..., None, :] - native[..., None]) / REFERENCES
    anchor = direct + .30 * independent
    anchor_gap = anchor[:, :, None] - anchor[:, None, :]
    comparisons = observed[:, :, None] & observed[:, None, :] & anchor_gap.abs().gt(.04)
    orientation = anchor_gap.sign()
    row, col = torch.triu_indices(direct.shape[1], direct.shape[1], offset=1, device=direct.device)
    selected = comparisons[:, row, col].float()
    preference = orientation[:, row, col]
    base_pair = (full[:, row] - full[:, col]) * preference
    replacement_pair = (swapped[:, row] - swapped[:, col]) * preference[..., None, None]
    impact = ((replacement_pair / .08).tanh() - (base_pair / .08).tanh()[..., None, None])
    improvement = (impact * selected[..., None, None]).sum(1) / selected.sum(1).clamp_min(1.)[:, None, None]
    credibility = direct[:, REFERENCES:REFERENCES + 4] / direct[:, :1]
    improvement *= credibility[:, None]
    best_swap = improvement.amax(-1)
    strongest = best_swap.argmax(1, keepdim=True)
    positive = best_swap.gather(1, strongest).clamp_min(0.)
    discount = (.80 * positive).clamp_max(.12) * selected.sum(1, keepdim=True).ge(8)
    mask = torch.zeros_like(best_swap).scatter_(1, strongest, discount)
    return native * (1. - mask[:, None]), {'q11_replacement_improved_queries': int(discount.gt(0).sum()),
                                         'q11_independent_rank_pairs': int(selected.sum())}
