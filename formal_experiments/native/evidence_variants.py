"""Q41 temporal, admission and visual switches for the Stage 8 matrix runner."""

from dataclasses import dataclass
from hashlib import sha256
import re
from types import FunctionType

import torch
from torch.nn import functional as F

import q_evidence
import q_patch_density
import q_strip_path
from q_guard import project
from vote_norm import legal_reference_mask


EVIDENCE_GROUPS = {
    'temporal': {
        'no_time': 'time_none', 'camera_only': 'time_camera',
        'direct_only': 'time_direct', 'bridge_only': 'time_bridge',
        'direct_and_bridge': 'time_q48r', 'Q48R': 'time_q48r',
        'Q49': 'time_q49', 'camera_local_time_shuffle': 'time_shuffle',
    },
    'admission': {
        'no_admission': 'time_q48r', 'enlarged_native_pool': 'admit_wide',
        'raw_global_selection': 'admit_global', 'timing_selection': 'admit_timing',
        'protect_top30': 'admit_protect30', 'Q49': 'time_q49',
    },
    'visual': {
        'none': 'time_none', 'Q09': 'visual_q09', 'horizontal': 'visual_horizontal',
        'ordered': 'visual_ordered', 'Q26': 'visual_q26', 'query_only': 'visual_query',
        'gallery_only': 'visual_gallery', 'dual_side': 'visual_both_ordered',
        'mean_36': 'visual_both_mean', 'worst_36': 'visual_q41',
        'leader_protection_only': 'visual_guard', 'Q41': 'visual_q41',
        'off_plain': 'visual_ordered', 'off_robust': 'visual_q26',
        'on_plain': 'visual_both_ordered', 'on_robust': 'visual_q41',
    },
}

SENSITIVITY = {
    'direct_scale': (0.0075, 0.015, 0.030),
    'bridge_scale': (0.0, 0.00375, 0.0075),
    'protected_candidates': (20, 30, 40),
    'outside_pool': (7, 14, 28),
    'min_direct_log_ratio': (2, 3, 4),
    'max_replacements': (0, 1, 2),
}
DEFAULT = dict(direct_scale=.015, bridge_scale=.00375, protected_candidates=30,
               outside_pool=14, min_direct_log_ratio=3, max_replacements=1)
ADMISSION_GLOBALS = dict(protected_candidates='PROTECTED_CANDIDATES', outside_pool='OUTSIDE_POOL',
                         min_direct_log_ratio='MIN_DIRECT_LOG_RATIO', max_replacements='MAX_REPLACEMENTS')


def sensitivity_variants():
    return {(parameter, value): ('time_q49' if value == DEFAULT[parameter]
                                 else 'time_q48r' if parameter == 'max_replacements' and value == 0
                                 else f'sensitivity/{parameter}/{value}')
            for parameter, values in SENSITIVITY.items() for value in values}


@dataclass(frozen=True)
class CameraPairPrior:
    log_ratio: torch.Tensor
    fit_images: int
    fit_identities: int
    names_sha256: str

    def likelihood(self, source_camera, source_frame, destination_camera, destination_frame):
        known = source_camera.ge(0) & destination_camera.ge(0)
        value = self.log_ratio[source_camera.clamp_min(0), destination_camera.clamp_min(0)]
        return value.masked_fill(~known, 0.)


def fit_camera_only(training_names, device):
    """Fit ordered camera likelihood from identity-labeled training names without reading frame values."""
    names = sorted(training_names)
    if len(set(names)) != len(names):
        raise ValueError('Camera-only fitting names must be distinct official training crops')
    obs = [re.fullmatch(r'([0-9]+)_c([1-8])_f[0-9]+\.jpg', name) for name in names]
    if not obs or any(item is None for item in obs):
        raise ValueError('Camera-only fitting requires identity and camera codes from training crops')
    row_pairs = torch.tensor([(int(item[1]), int(item[2])-1) for item in obs], dtype=torch.long)
    identities, inverse = torch.unique(row_pairs[:, 0], return_inverse=True)
    counts = torch.bincount(inverse * 8 + row_pairs[:, 1], minlength=len(identities)*8).reshape(-1, 8).double()
    presence = counts.gt(0).double()
    total = counts.sum(0)
    negatives = total.outer(total) - counts.T @ counts
    support = presence.T @ presence
    diagonal = torch.eye(8, dtype=torch.bool)
    positives = support.masked_fill(diagonal, 0.)
    background = (negatives+1.).masked_fill(diagonal, 0.)
    background = background / background.sum(1, keepdim=True)
    posterior = (positives + 10.*background) / (positives.sum(1, keepdim=True) + 10.)
    valid = positives.ge(8) & ~diagonal
    value = (posterior / background.clamp_min(1.e-12)).clamp_min(1.e-12).log().clamp(-3., 4.)
    value = value.masked_fill(~valid, 0.).float().to(device)
    return CameraPairPrior(value, len(names), len(identities), sha256('\n'.join(names).encode()).hexdigest())


def prepare_metadata(variant, query_cameras, query_frames, gallery_cameras, gallery_frames, *, training_names=None):
    """Prepare metadata once over the whole roster before choosing a query batch width."""
    if variant == 'time_camera':
        if training_names is None:
            raise ValueError('Camera-only evidence needs the identity-bound training names')
        prior = fit_camera_only(training_names, query_cameras.device)
        return query_frames, gallery_frames, {'camera_pair_prior': prior}
    if variant != 'time_shuffle':
        return query_frames, gallery_frames, {}
    if query_frames is None or gallery_frames is None:
        raise ValueError('The shuffle control requires actual recorded frame numbers')
    frames = torch.cat((query_frames, gallery_frames))
    cameras = torch.cat((query_cameras, gallery_cameras))
    shuffled = frames.clone()
    rng = torch.Generator().manual_seed(48049)
    for camera in cameras.unique().tolist():
        rows = (cameras == camera).nonzero(as_tuple=True)[0]
        order = torch.randperm(len(rows), generator=rng).to(rows.device)
        shuffled[rows] = frames[rows[order]]
    nq = len(query_frames)
    return shuffled[:nq], shuffled[nq:], {'frame_shuffle_seed': 48049}


def _with_globals(function, replacements):
    """Evaluate an archived function with scoped constants without changing imported modules."""
    implementation = function.__wrapped__
    scope = {**implementation.__globals__, **replacements}
    return FunctionType(implementation.__code__, scope, implementation.__name__,
                        implementation.__defaults__, implementation.__closure__)


def _timing(graph, context, score_votes):
    revised, audit = score_votes(graph, context)
    legal = legal_reference_mask(graph)
    native = graph['reference_weights'].masked_fill(~legal, 0.)
    revised = revised.masked_fill(~legal, 0.)
    changed = revised.ne(native)
    base = graph['global_scores'] + revised.sum(-1)/revised.shape[-1]
    audit.update(activated_queries=int(changed.any((1, 2)).sum()), nonself_votes_changed=int(changed.sum()),
                 c50_head_scores_changed=int(base.ne(graph['base_scores']).sum()))
    return {**graph, 'reference_weights': revised, 'base_scores': base}, audit


def _ordinary_admission(graph, context, raw, variant):
    """Compare rescoring an A4-expanded pool while retaining R8 and a C50 downstream budget."""
    gallery, full = context['gallery'], graph['full_global']
    candidates, refs = graph['candidate_indices'], graph['reference_indices']
    width = candidates.shape[1]
    protected = 30 if variant == 'admit_protect30' else refs.shape[1]
    outside_pool = min(DEFAULT['outside_pool'], len(gallery)-width)
    if outside_pool < 1:
        raise ValueError('Candidate admission requires an external gallery pool')
    outside = full.scatter(1, candidates, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :outside_pool]
    all_rows = torch.cat((candidates, outside), 1)
    direct = full.gather(1, all_rows)
    similarity = torch.bmm(gallery[outside], gallery[refs].transpose(1, 2))
    votes = (1.+(2.-2.*similarity).clamp_min(0.)).reciprocal() * full.gather(1, refs)[:, None]
    votes = torch.cat((graph['reference_weights'], votes), 1)
    valid = all_rows[..., None].ne(refs[:, None])
    base = direct + votes.masked_fill(~valid, 0.).mean(2)
    if variant == 'admit_global':
        scores = raw.gather(1, all_rows)
    elif variant == 'admit_timing':
        scores = context['frame_prior'].likelihood(context['query_cameras'][:, None],
                                                    context['query_frames'][:, None],
                                                    context['gallery_cameras'][all_rows],
                                                    context['gallery_frames'][all_rows])
    else:
        scores = base
    outside_choice = scores[:, width:].argmax(1, keepdim=True)
    worst_inside = scores[:, protected:width].argmin(1, keepdim=True) + protected
    gain = scores[:, width:].gather(1, outside_choice) - scores.gather(1, worst_inside)
    accepted = gain.gt(0.)
    marked = torch.zeros_like(all_rows, dtype=torch.bool)
    marked[:, :width] = True
    marked.scatter_(1, worst_inside, ~accepted)
    marked.scatter_(1, outside_choice+width, accepted)
    index = torch.arange(width+outside_pool, device=full.device).expand_as(all_rows)
    selected = index.masked_fill(~marked, width+outside_pool).sort(1).values[:, :width]
    selected_rows = all_rows.gather(1, selected)
    revised = {**graph, 'candidate_indices': selected_rows, 'global_scores': direct.gather(1, selected),
               'reference_weights': votes.gather(1, selected[..., None].expand(-1, -1, refs.shape[1])),
               'base_scores': base.gather(1, selected)}
    audit = dict(admission_outside_considered=len(candidates)*outside_pool, admission_candidates_added=int(accepted.sum()),
                 admission_used_budget=outside_pool, admission_protected_prefix=protected)
    return revised, audit


def _panel(query, parts, candidates, slate, neighbors, legal, query_side=False, gallery_side=False):
    probes = parts[slate]
    paired = torch.einsum('bsd,bktd->bkst', query, probes)
    feasible = torch.ones_like(slate, dtype=torch.bool)
    if query_side:
        background = legal & ~candidates[..., None].eq(slate[:, None]).any(-1)
        values = torch.einsum('bsd,bctd->bsct', query, parts[candidates]).amax(-1)
        bias = q_patch_density.masked_median(values, background[:, None])
        paired -= .5*bias[:, None, :, None]
        feasible = feasible & background.any(-1, keepdim=True)
    if gallery_side:
        local = neighbors[slate]
        independent = ~local[..., None].eq(slate[:, None, None]).any(-1)
        values = torch.einsum('bkpd,bkrtd->bkprt', probes, parts[local]).amax(-1)
        paired -= .5*q_patch_density.masked_median(values, independent[:, :, None])[:, :, None, :]
        feasible = feasible & independent.any(-1)
    return paired, feasible


def _mean_missing_margin(similarity):
    count = similarity.shape[-1]
    strip = torch.arange(count, device=similarity.device)
    omitted = strip[:, None].eq(strip[None, :])
    table = similarity[:, :, None].masked_fill(omitted[None, None, :, :, None], -torch.inf)
    margins = []
    for gallery_omission in omitted:
        score = q_strip_path._three_part_path(table.masked_fill(gallery_omission, -torch.inf))
        margins.append(score[:, 1:]-score[:, :1])
    return torch.cat(margins, -1).mean(-1)


def _visual(graph, variant, raw, gallery, neighbors, query_parts, gallery_parts):
    kwargs = dict(gallery=gallery, neighbors=neighbors, raw=raw,
                  query_parts=query_parts, gallery_parts=gallery_parts)
    if variant == 'visual_q41':
        return q_patch_density.apply(graph, 'Q41', **kwargs)
    if variant == 'visual_q26':
        return q_strip_path.apply(graph, 'Q26', **kwargs)
    if variant == 'visual_guard':
        corrected, audit = graph, {}
    else:
        corrected, audit = q_evidence.apply(graph, 'Q09', **kwargs)
    if variant == 'visual_q09':
        return corrected, audit
    candidates = graph['candidate_indices']
    shortlist = raw.argsort(dim=1, descending=True, stable=True)[:, :8]
    anchor, rivals = shortlist[:, 0], shortlist[:, 1:]
    legal = legal_reference_mask(corrected)
    live = legal.any(-1)
    winner = anchor
    audit.update(visual_path_promotions=0, visual_path_certificates=0)
    if variant != 'visual_guard':
        if (query_parts is None or gallery_parts is None or query_parts.shape != (len(raw), 6, 768)
                or gallery_parts.shape != (len(gallery), 6, 768)):
            raise ValueError('Visual Q41 controls require aligned six-strip inputs')
        query_side = variant in {'visual_query', 'visual_both_ordered', 'visual_both_mean'}
        gallery_side = variant in {'visual_gallery', 'visual_both_ordered', 'visual_both_mean'}
        parts = F.normalize(gallery_parts, dim=-1)
        rows = zip(F.normalize(query_parts, dim=-1).split(128), candidates.split(128),
                   shortlist.split(128), live.split(128), strict=True)
        if query_side and gallery_side:
            panels = [q_patch_density.comparison_panels(q, parts, c, s, neighbors, l) for q, c, s, l in rows]
        else:
            panels = [_panel(q, parts, c, s, neighbors, l, query_side, gallery_side) for q, c, s, l in rows]
        similarity, feasible = (torch.cat(tuple(items)) for items in zip(*panels, strict=True))
        if variant in {'visual_query', 'visual_gallery'}:
            margin = q_patch_density.robust_margin(similarity)
        elif variant == 'visual_both_mean':
            margin = _mean_missing_margin(similarity)
        else:
            score = (similarity.diagonal(dim1=-2, dim2=-1).mean(-1) if variant == 'visual_horizontal'
                     else q_strip_path._three_part_path(similarity))
            margin = score[:, 1:]-score[:, :1]
        affinity = raw.gather(1, shortlist)
        gap = affinity[:, :-1]-affinity[:, 1:]
        close = (affinity[:, :1]-affinity[:, 1:]).le(gap[:, :1]+gap.median(1, keepdim=True).values)
        distance = affinity.clamp_min(1.e-8).reciprocal()/2.
        strength = margin - (distance[:, 1:]-distance[:, :1])
        in_panel = (live[:, None] & candidates[:, None].eq(rivals[..., None])).any(-1)
        accepted = in_panel & close & feasible[:, :1] & feasible[:, 1:] & strength.gt(0.)
        selection = strength.masked_fill(~accepted, -torch.inf).argmax(1, keepdim=True)
        moved = accepted.any(1)
        winner = torch.where(moved, rivals.gather(1, selection).squeeze(1), anchor)
        audit.update(visual_path_promotions=int(moved.sum()), visual_path_certificates=int(accepted.sum()),
                     visual_path_panels=int(feasible.sum()))
    supported = (candidates.eq(winner[:, None]) & live).any(1)
    revised, protection = project(corrected, winner, supported, corrected['reference_weights'], legal)
    return revised, {**audit, **protection}


@torch.inference_mode()
def apply(qup, graph, context, variant, *, raw, gallery, neighbors, query_parts=None, gallery_parts=None,
          query_cameras=None, query_frames=None):
    """Apply E at its frozen insertion point, before B5.2 and B13.6."""
    if isinstance(raw, dict):
        raw = raw['full_global']
    if variant == 'time_none':
        return qup.apply(graph, context, 'native')
    if variant.startswith('visual_'):
        if variant not in EVIDENCE_GROUPS['visual'].values():
            raise ValueError(f'Unknown visual Q41 intervention: {variant}')
        return _visual(graph, variant, raw, gallery, neighbors, query_parts, gallery_parts)
    context = {**context, 'query_cameras': query_cameras, 'query_frames': query_frames}
    if query_cameras is None:
        raise ValueError('Temporal and camera evidence require ordered query cameras')
    if variant == 'time_camera':
        prior = context.get('camera_pair_prior')
        if prior is None:
            raise ValueError('Camera-only temporal control needs its training-only lookup')
        context = {**context, 'frame_prior': prior, 'query_frames': torch.zeros_like(query_cameras),
                   'gallery_frames': torch.zeros_like(context['gallery_cameras'])}
        revised, audit = qup.apply(graph, context, 'q48')
        return revised, {**audit, 'camera_only_fit_images': prior.fit_images,
                         'camera_only_fit_identities': prior.fit_identities}
    if query_frames is None or context.get('gallery_frames') is None or context.get('frame_prior') is None:
        raise ValueError('Q41 temporal controls require the frozen frame prior and actual frame roster')
    if variant in {'time_q49', 'time_shuffle'}:
        if variant == 'time_shuffle' and context.get('frame_shuffle_seed') != 48049:
            raise ValueError('The timestamp-shuffle control needs global within-camera shuffling first')
        return qup.apply(graph, context, 'q49')
    if variant == 'time_q48r':
        return qup.apply(graph, context, 'q48')
    if variant.startswith('admit_'):
        if variant not in EVIDENCE_GROUPS['admission'].values():
            raise ValueError(f'Unknown candidate-admission control: {variant}')
        admitted, activity = _ordinary_admission(graph, context, raw, variant)
        revised, timing = qup.apply(admitted, context, 'q48')
        return revised, {**activity, **timing}

    from qup_frame_admission import apply_slate
    from qup_frame_votes import apply_votes

    if variant in {'time_direct', 'time_bridge'}:
        constants = {'DIRECT_LOG_RATIO_SCALE': 0. if variant == 'time_bridge' else DEFAULT['direct_scale'],
                     'BRIDGE_LOG_RATIO_SCALE': 0. if variant == 'time_direct' else DEFAULT['bridge_scale']}
        return _timing(graph, context, _with_globals(apply_votes, constants))
    _, parameter, declared = variant.split('/')
    allowed = SENSITIVITY.get(parameter, ())
    value = float(declared)
    if value not in allowed:
        raise ValueError(f'Unregistered Q41 sensitivity variant: {variant}')
    options = {**DEFAULT, parameter: value}
    score_votes = _with_globals(apply_votes, {'DIRECT_LOG_RATIO_SCALE': options['direct_scale'],
                                            'BRIDGE_LOG_RATIO_SCALE': options['bridge_scale']})
    if options['max_replacements'] == 0:
        return _timing(graph, context, score_votes)
    constants = {target: int(options[name]) for name, target in ADMISSION_GLOBALS.items()}
    admitted, activity = _with_globals(apply_slate, {**constants, 'score_frame_votes': score_votes})(graph, context)
    revised, temporal = _timing(admitted, context, score_votes)
    return revised, {**activity, **temporal}
