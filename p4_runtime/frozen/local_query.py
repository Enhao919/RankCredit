"""A2. Resolve an ambiguous raw shortlist by inspecting trusted query strips."""

import torch
from torch.nn import functional as F


STRIPE_ROWS = 16
STRIPE_COLS = 8
STRIPES = 6
CHECKED_STRIPES = 2
SHORTLIST = 16
CONFUSION_BAND = .045
NEAR_DUPLICATE = .90
MIN_VISIBLE = .60
MIN_PART_DISAGREEMENT = .025
MIN_LOCAL_AGREEMENT = .30
MIN_LOCAL_MARGIN = .025
LOCAL_WEIGHT = .50
MAX_SCORE_CHANGE = .055


def _as_patch_grid(cells, batch, device):
    cells = torch.as_tensor(cells, device=device)
    if cells.shape == (batch, 32):
        cells = cells.reshape(batch, 8, 4)
    if cells.shape == (batch, 8, 4):
        cells = cells.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    if cells.shape != (batch, STRIPE_ROWS, STRIPE_COLS):
        raise ValueError("Visibility labels must be B×32, B×8×4 or B×16×8")
    return (cells > 0).float()


@torch.inference_mode()
def stripe_descriptors(tokens, visibility_cells=None, *, excluded_rows=None):
    """Pool six horizontal strips over target cells from a frozen 16×8 patch grid.

    Supply zero/positive target-support cells from a verified weak mask. For a controlled
    mask, additionally pass the affected patch-row indices. In a natural view without
    supported target cells, reliability is zero and query refinement abstains.
    """
    if tokens.ndim == 3 and tokens.shape[1] == STRIPE_ROWS * STRIPE_COLS:
        tokens = tokens.reshape(len(tokens), STRIPE_ROWS, STRIPE_COLS, -1)
    if tokens.ndim != 4 or tokens.shape[1:3] != (STRIPE_ROWS, STRIPE_COLS):
        raise ValueError("Expected PersonViT patch tokens B×128×D or B×16×8×D")
    tokens = tokens.float()
    if not torch.isfinite(tokens).all():
        raise ValueError("Patch tokens must be finite")

    supplied_mask = visibility_cells is not None
    support = (
        _as_patch_grid(visibility_cells, len(tokens), tokens.device)
        if supplied_mask
        else tokens.new_ones(tokens.shape[:3])
    )
    calibrated = supplied_mask or excluded_rows is not None
    if excluded_rows is not None:
        if not 0 <= excluded_rows[0] <= excluded_rows[1] <= STRIPE_ROWS:
            raise ValueError("Specify a half-open interval of synthetically masked patch rows")
        start, stop = excluded_rows
        support[:, start:stop] = 0.

    parts, reliability = [], []
    for index in range(STRIPES):
        start = index * STRIPE_ROWS // STRIPES
        stop = (index + 1) * STRIPE_ROWS // STRIPES
        weights = support[:, start:stop]
        visible = weights.mean(dim=(1, 2))
        area = weights.sum(dim=(1, 2)).clamp_min(1)
        pooled = (tokens[:, start:stop] * weights[..., None]).sum(dim=(1, 2)) / area[:, None]
        descriptor = F.normalize(pooled, dim=-1)
        if calibrated:
            descriptor = descriptor.masked_fill(visible[:, None] < MIN_VISIBLE, 0.)
        parts.append(descriptor)
        reliability.append(visible if calibrated else torch.zeros_like(visible))
    return torch.stack(parts, dim=1), torch.stack(reliability, dim=1)


@torch.inference_mode()
def refine_a2(unit_query, unit_gallery, query_parts, gallery_parts, query_visibility, similarity=None):
    """Update a fixed shortlist's direct scores without changing query or gallery vectors.

    The full input similarity is the original QUP direct score, including any
    physical-source exclusions. A valid location can be rescored locally, while
    uninspected locations retain exactly their original direct scores.
    """
    device = unit_query.device
    if unit_query.ndim != 2 or unit_gallery.ndim != 2 or unit_query.shape[1] != unit_gallery.shape[1]:
        raise ValueError("Expected query and gallery CLS descriptors in the same space")
    if query_parts.shape[:2] != (len(unit_query), STRIPES) or gallery_parts.shape[:2] != (
        len(unit_gallery), STRIPES
    ):
        raise ValueError("The six-strip feature banks must follow the CLS roster")
    if query_parts.ndim != 3 or gallery_parts.ndim != 3 or query_parts.shape[2] != gallery_parts.shape[2]:
        raise ValueError("Query and gallery strips must share one patch feature space")
    if query_visibility is None:
        visibility = unit_query.new_zeros((len(unit_query), STRIPES))
    else:
        visibility = torch.as_tensor(query_visibility, device=device, dtype=torch.float32)
    if visibility.shape != (len(unit_query), STRIPES) or not torch.isfinite(visibility).all() or (
        (visibility < 0) | (visibility > 1)
    ).any():
        raise ValueError("Per-strip query visibility must be finite and inside [0, 1]")
    if callable(similarity):
        direct = similarity(unit_query, unit_gallery)
    elif similarity is None:
        direct = (1 + (2 - 2 * unit_query @ unit_gallery.T).clamp_min(0)).reciprocal()
    else:
        direct = similarity
    if direct.shape != (len(unit_query), len(unit_gallery)) or direct.device != device:
        raise ValueError("The original direct score matrix must share the query device and gallery roster")

    n_queries, n_gallery = direct.shape
    candidates = direct.argsort(dim=1, descending=True, stable=True)[:, :min(n_gallery, SHORTLIST)]
    raw = direct.gather(1, candidates)
    gap = raw[:, :1] - raw
    possible = (gap < CONFUSION_BAND) & (raw > 0)
    batch_query = query_parts.to(device=device, dtype=torch.float32)
    query_valid = (visibility >= MIN_VISIBLE) & (batch_query.norm(dim=-1) > 1e-8)
    gallery_parts = gallery_parts.to(device=device)
    candidate_parts = gallery_parts[candidates].float()
    candidate_valid = candidate_parts.norm(dim=-1) > 1e-8
    candidate_parts = F.normalize(candidate_parts, dim=-1)

    # Divide the influence of near duplicate candidates before finding disputed parts.
    candidate_cls = unit_gallery[candidates]
    resemblance = candidate_cls @ candidate_cls.transpose(1, 2)
    density = ((resemblance >= NEAR_DUPLICATE) & possible[:, None, :]).sum(dim=2).clamp_min(1)
    closeness = (1 - gap / CONFUSION_BAND).clamp_min(0) * possible
    candidate_weights = closeness / density
    part_weights = candidate_weights[..., None] * candidate_valid
    unit_weights = part_weights / part_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    center = torch.einsum("bcp,bcpd->bpd", unit_weights, candidate_parts)
    off_diagonal_mass = 1 - unit_weights.square().sum(dim=1)
    scatter = (1 - center.square().sum(dim=-1)).clamp_min(0) / off_diagonal_mass.clamp_min(1e-8)
    usable = query_valid & (off_diagonal_mass > 1e-6) & (part_weights.sum(dim=1) > 1e-8)
    usable &= scatter >= MIN_PART_DISAGREEMENT
    information = (visibility * scatter).masked_fill(~usable, 0.)
    significant = information.argsort(dim=1, descending=True, stable=True)[:, :CHECKED_STRIPES]
    chosen = torch.zeros_like(usable).scatter_(1, significant, True) & usable

    local_cosine = torch.einsum("bpd,bcpd->bcp", F.normalize(batch_query, dim=-1), candidate_parts)
    best_supported = local_cosine.masked_fill(~candidate_valid | ~possible[..., None], -1).amax(dim=1)
    chosen &= best_supported >= MIN_LOCAL_AGREEMENT
    shared = chosen[:, None, :] & candidate_valid
    contribution = shared * information[:, None, :]
    local = ((3 - 2 * local_cosine.clamp(-1, 1)).reciprocal() * contribution).sum(dim=-1)
    local = local / contribution.sum(dim=-1).clamp_min(1e-8)
    inspected = (shared.sum(dim=-1) >= CHECKED_STRIPES) & possible
    weights = candidate_weights * inspected
    weight_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    local_center = (local * weights).sum(dim=1, keepdim=True) / weight_sum
    raw_center = (raw * weights).sum(dim=1, keepdim=True) / weight_sum
    local_margin = local.masked_fill(~inspected, -1).amax(dim=1, keepdim=True) - local_center
    distinct = (resemblance < NEAR_DUPLICATE) & inspected[:, None, :] & inspected[:, :, None]
    has_competition = distinct.any(dim=2).any(dim=1, keepdim=True)
    reliable = inspected & has_competition & (local_margin >= MIN_LOCAL_MARGIN)

    # The local ranking supplies centered evidence. It cannot raise the whole shortlist.
    change = LOCAL_WEIGHT * ((local - local_center) - (raw - raw_center))
    change = change.clamp(min=-MAX_SCORE_CHANGE, max=MAX_SCORE_CHANGE)
    updated = torch.where(reliable, (raw + change).clamp(.2, 1.), raw)
    changed = updated != raw
    scores = direct.scatter(1, candidates, updated)
    stats = {
        "queries": n_queries,
        "queries_with_two_visible_strips": int((query_valid.sum(dim=1) >= CHECKED_STRIPES).sum()),
        "queries_refined": int(changed.any(dim=1).sum()),
        "entries_refined": int(changed.sum()),
        "direct_top1_changes": int((scores.argmax(dim=1) != candidates[:, 0]).sum()),
        "max_abs_direct_change": float((updated - raw).abs().max()) if updated.numel() else 0.,
    }
    return scores, stats


@torch.inference_mode()
def rebuild_a2_graph(graph, scores, unit_gallery):
    """Rebuild C50/R8 and both score terms after A2 changed direct affinity.

    Query-to-reference affinity uses the same refined direct table. Reference-to-
    candidate affinity is still the native QUP affinity of the frozen gallery.
    The voting method remains responsible for excluding candidate self-votes.
    """
    original = graph["full_global"]
    if scores.shape != original.shape or unit_gallery.device != scores.device:
        raise ValueError("A2 graph rebuilding requires the original full gallery and score shape")
    updated = (scores != original).any(dim=1, keepdim=True)
    if not updated.any():
        return graph
    n_candidates = graph["candidate_indices"].shape[1]
    n_references = graph["reference_indices"].shape[1]
    ranked = scores.masked_fill(original.eq(0), -torch.inf).argsort(dim=1, descending=True, stable=True)
    candidates = ranked[:, :n_candidates]
    references = ranked[:, :n_references]
    direct = scores.gather(1, candidates)
    query_reference = scores.gather(1, references)
    gallery = F.normalize(unit_gallery.float(), dim=-1)
    gallery_pair = torch.einsum("brd,bcd->bcr", gallery[references], gallery[candidates])
    reference_candidate = (1 + (2 - 2 * gallery_pair).clamp_min(0)).reciprocal()
    votes = query_reference[:, None, :] * reference_candidate
    base = direct + votes.sum(dim=2) / n_references
    current = dict(graph)
    current.update(
        candidate_indices=torch.where(updated, candidates, graph["candidate_indices"]),
        reference_indices=torch.where(updated, references, graph["reference_indices"]),
        global_scores=torch.where(updated, direct, graph["global_scores"]),
        base_scores=torch.where(updated, base, graph["base_scores"]),
        reference_weights=torch.where(updated[..., None], votes, graph["reference_weights"]),
        full_global=scores,
    )
    if "control_indices" in graph:
        count = graph["control_indices"].shape[1]
        controls = ranked[:, n_references:n_references + count]
        current["control_indices"] = torch.where(updated, controls, graph["control_indices"])
    return current
