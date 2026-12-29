"""Combine independent reference-set and sparse-code evidence within QUP."""

import torch

import qup_counterfactual
import qup_slate
import qup_transport
from qup import REFERENCES, _inputs


@torch.inference_mode()
def apply_votes(graph, context):
    """Use the validated Q11 head while allowing Q20 to refine its lower ranks."""
    direct, _, _, _, native, _, nonself = _inputs(graph, context)
    incumbent, anchor_stats = qup_counterfactual.apply_votes(graph, context)
    reconstruction, sparse_stats = qup_transport.apply_votes('q20', graph, context)
    plausible = (reconstruction - native).abs().amax(-1).gt(1.e-6)
    head = direct + incumbent.sum(-1) / REFERENCES
    margin = head.amax(1, keepdim=True) - head
    positions = torch.arange(head.shape[1], device=direct.device)
    editable = positions.ge(12) & margin.gt(.045) & plausible
    editable_votes = nonself & editable[..., None]
    transport = reconstruction.masked_fill(~editable_votes, 0.)
    budget = incumbent.masked_fill(~editable_votes, 0.).sum(dim=(1, 2), keepdim=True)
    mass = transport.sum(dim=(1, 2), keepdim=True)
    matched = transport * (budget / mass.clamp_min(1.e-8)).clamp(.5, 2.)
    adjustment = .55 * (matched - incumbent)
    delta = adjustment.masked_fill(~editable_votes | mass.le(1.e-8), 0.)
    projected_gain = delta.sum(-1) / REFERENCES
    ceiling = .30 * margin
    gate = (ceiling / projected_gain.clamp_min(1.e-8)).clamp_max(1.)
    mixed = incumbent + gate[..., None] * delta
    return mixed, {**anchor_stats, **sparse_stats, 'q22_tail_candidates_updated': int(delta.ne(0.).any(-1).sum()),
                   'q22_queries_with_tail_update': int(delta.flatten(1).ne(0.).any(1).sum())}


@torch.inference_mode()
def apply_slate(graph, context):
    """Merge Q11's validated original reference set with Q21's late admissions."""
    original_votes, ref_stats = qup_counterfactual.apply_votes(graph, context)
    updated, slate_stats = qup_slate.apply_slate(graph, context)
    actual = updated['candidate_indices']
    original = graph['candidate_indices']
    matches = actual[..., None].eq(original[:, None])
    slots = matches.long().argmax(dim=-1)
    inherited = original_votes.gather(1, slots[..., None].expand_as(original_votes))
    revised = torch.where(matches.any(-1)[..., None], inherited, updated['reference_weights'])
    revised = revised.masked_fill(actual[..., None].eq(updated['reference_indices'][:, None]), 0.)
    return {**updated, 'reference_weights': revised,
            'base_scores': updated['global_scores'] + revised.sum(-1) / REFERENCES}, {**ref_stats, **slate_stats}
