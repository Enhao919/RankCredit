"""Allocate a QUP score to independently supported entrants without evicting C50."""

import torch

from qup_slate import apply_slate
from qup_tail_density import _raw_ceiling


MAX_DELTA = .40


def prepare(gallery, table, gallery_cameras):
    from qup import prepare as prepare_graph

    return prepare_graph(gallery, table, gallery_cameras)


@torch.inference_mode()
def apply_tail(graph, context):
    # Q21 increased early-tail positive coverage in every development fold. Its
    # replacements also remove some existing candidates. Use those proposals as
    # separate votes on the original gallery and keep every original B5.2 slot.
    proposal, stats = apply_slate(graph, context)
    full = graph['full_global']
    if proposal is graph:
        return torch.zeros_like(full), {**stats, 'q31_outside_admissions': 0}
    original, proposed = graph['candidate_indices'], proposal['candidate_indices']
    outside = ~proposed[..., None].eq(original[:, None, :]).any(-1)
    physical_self = original[..., None].eq(graph['reference_indices'][:, None])
    native_votes = graph['reference_weights'].masked_fill(physical_self, 0.)
    reserve = (_raw_ceiling(graph['global_scores'], native_votes) - full.gather(1, proposed)).clamp_min(0.)
    extra = .45 * proposal['reference_weights'].mean(-1)
    delta = extra.minimum(reserve).clamp(0., MAX_DELTA) * outside
    delta *= (full.gather(1, proposed) + delta).ne(full.gather(1, proposed))
    result = torch.zeros_like(full).scatter_(1, proposed, delta)
    return result, {**stats, 'q31_outside_admissions': int(delta.gt(0).sum()),
                    'q31_queries_with_admissions': int(delta.gt(0).any(1).sum())}
