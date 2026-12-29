"""A4 query-side score diffusion on the frozen gallery's reciprocal graph."""

import torch
from torch.nn import functional as F


A4_SETTINGS = {
    "neighbors": 8,
    "seed_count": 50,
    "restart": 0.50,
    "steps": 3,
    "range_gain": 0.75,
}
GALLERY_WORK_BLOCK = 1536


@torch.inference_mode()
def prepare_a4(unit_gallery, neighbor_table):
    """Construct row-normalized reciprocal transitions and their return mass."""
    if unit_gallery.ndim != 2 or len(unit_gallery) < A4_SETTINGS["seed_count"] or unit_gallery.dtype != torch.float32:
        raise ValueError("A4 requires a float32 frozen gallery with at least 50 rows")
    if not torch.isfinite(unit_gallery).all().item() or not (unit_gallery.norm(dim=1) > 0).all().item():
        raise ValueError("A4 gallery features must be finite and nonzero")
    gallery = F.normalize(unit_gallery, dim=1)
    size = len(gallery)
    neighbors = torch.as_tensor(neighbor_table, device=gallery.device, dtype=torch.long)
    width = A4_SETTINGS["neighbors"]
    if neighbors.ndim != 2 or len(neighbors) != size or neighbors.shape[1] < width:
        raise ValueError("A4 requires eight exact gallery neighbors in gallery order")
    neighbors = neighbors[:, :width].contiguous()
    if ((neighbors < 0) | (neighbors >= size)).any().item():
        raise ValueError("A4 neighbor indices must address the frozen gallery")

    rows = torch.arange(size, device=gallery.device)
    if (neighbors == rows[:, None]).any().item() or (neighbors.sort(1).values.diff(dim=1) == 0).any().item():
        raise ValueError("A4 gallery neighbors must be distinct and exclude the source image")
    reverse = neighbors[neighbors] == rows[:, None, None]
    mutual = reverse.any(dim=-1)
    transition = torch.empty((size, width), dtype=gallery.dtype, device=gallery.device)
    for start in range(0, size, GALLERY_WORK_BLOCK):
        stop = min(size, start + GALLERY_WORK_BLOCK)
        cosine = (gallery[start:stop, None] * gallery[neighbors[start:stop]]).sum(dim=-1)
        affinity = ((1 + cosine) * 0.5).clamp(0.0, 1.0).pow(3)
        weight = affinity * mutual[start:stop]
        transition[start:stop] = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-12)

    return_two = (transition * (transition[neighbors] * reverse).sum(dim=-1)).sum(dim=1)
    return_three = gallery.new_empty(size)
    for start in range(0, size, GALLERY_WORK_BLOCK):
        stop = min(size, start + GALLERY_WORK_BLOCK)
        first = neighbors[start:stop]
        second = neighbors[first]
        returned = neighbors[second] == rows[start:stop, None, None, None]
        weight_back = (transition[second] * returned).sum(dim=-1)
        return_three[start:stop] = (transition[start:stop, :, None] * transition[first] * weight_back).sum(dim=(1, 2))

    restart = A4_SETTINGS["restart"]
    walk = 1.0 - restart
    own_return = restart + restart * walk ** 2 * return_two + walk ** 3 * return_three
    return {
        "neighbors": neighbors,
        "transition": transition,
        "own_return": own_return,
        "reciprocal_edges": int(mutual.sum().item()),
        "isolated_gallery_rows": int((~mutual.any(dim=1)).sum().item()),
    }


@torch.inference_mode()
def refine_a4(graph, context):
    """Return revised direct affinities, still ordered over the entire gallery."""
    raw = graph["full_global"]
    candidates = graph["candidate_indices"]
    neighbors = context["neighbors"]
    transition = context["transition"]
    own_return = context["own_return"]
    n_seeds = A4_SETTINGS["seed_count"]
    if (raw.ndim != 2 or raw.shape[1] != len(neighbors) or raw.device != transition.device
            or raw.dtype != transition.dtype or candidates.shape != (len(raw), n_seeds)):
        raise ValueError("A4 requires a matching full direct-affinity table and raw C50")
    strongest = raw.gather(1, candidates)
    if (torch.any(strongest <= 0).item() or torch.any(strongest.diff(dim=1) > 0).item()):
        raise ValueError("A4 seed candidates must be valid and ordered by raw query affinity")

    floor = strongest[:, -1:]
    span = strongest[:, :1] - floor
    seed_values = (strongest - floor) / span.clamp_min(1e-12)
    seeds = torch.zeros_like(raw).scatter_(1, candidates, seed_values)
    valid = raw > 0
    restart = A4_SETTINGS["restart"]
    position = seeds
    for _ in range(A4_SETTINGS["steps"]):
        inbound = (position[:, neighbors] * transition).sum(dim=-1)
        position = (restart * seeds + (1.0 - restart) * inbound) * valid

    # A three-step restarted walk can revisit its origin after two or three edges.
    # Its own raw affinity should not qualify as independent contextual evidence.
    support = ((position - own_return * seeds) / (1.0 - restart)).clamp(0.0, 1.0)
    gain = A4_SETTINGS["range_gain"] * span * support
    revised = torch.where(valid, (raw + gain).clamp_max(1.0), raw)
    changed = revised != raw
    new_winner = revised.argmax(dim=1)
    return revised, {
        "queries": len(raw),
        "queries_refined": int(changed.any(dim=1).sum().item()),
        "entries_refined": int(changed.sum().item()),
        "direct_top1_changes": int((new_winner != candidates[:, 0]).sum().item()),
        "max_abs_direct_change": float((revised - raw).max().item()),
        "reciprocal_edges": context["reciprocal_edges"],
        "isolated_gallery_rows": context["isolated_gallery_rows"],
    }
