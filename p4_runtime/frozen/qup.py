"""Stage-five QUP operators on the actual nonself C50/R8 votes."""

import torch
from torch.nn import functional as F


CANDIDATES = 50
REFERENCES = 8
METHODS = ('native', 'q01', 'q02', 'q03', 'q04', 'q04r', 'q05', 'q06', 'q07', 'q08', 'q09',
           'q10', 'q10r', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20',
           'q21', 'q22', 'q23', 'q24', 'q25', 'q25r', 'q26', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33',
           'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q43r', 'q44', 'q45', 'q48', 'q49')
DATA_WIDTH = 1024
Q01_APPEARANCE = .86
Q01_PROFILE = .89
Q01_MAX_DISCOUNT = .42
Q03_MASS_CAP = .30


@torch.inference_mode()
def prepare(gallery,table=None,gallery_cameras=None):
    """Cache frozen gallery CLS and, if available, each endpoint's local radius."""
    if (gallery.ndim!=2 or len(gallery)<CANDIDATES or gallery.dtype!=torch.float32
            or not bool(torch.isfinite(gallery).all()) or not bool(gallery.norm(dim=1).gt(0.).all())):
        raise ValueError('QUP needs finite float32 gallery CLS vectors in exact order')
    unit = F.normalize(gallery,dim=1)
    cameras = None if gallery_cameras is None else torch.as_tensor(gallery_cameras,device=unit.device)
    if cameras is not None and (cameras.shape!=(len(unit),) or cameras.dtype not in (torch.int32,torch.int64)):
        raise ValueError('Gallery cameras must follow the gallery CLS order')
    radius = None
    neighbors = None
    if table is not None:
        neighbors = torch.as_tensor(table,device=unit.device)
        rows = torch.arange(len(unit),device=unit.device)
        if (neighbors.ndim!=2 or len(neighbors)!=len(unit) or neighbors.shape[1]<REFERENCES
                or neighbors.dtype!=torch.long):
            raise ValueError('Gallery neighborhood indices must follow the CLS order')
        neighbors = neighbors[:,:REFERENCES].contiguous()
        if bool((neighbors.lt(0) | neighbors.ge(len(unit)) | neighbors.eq(rows[:,None])).any()):
            raise ValueError('The gallery neighborhood contains an invalid or self index')
        local = []
        for lo in range(0,len(unit),DATA_WIDTH):
            hi = min(lo+DATA_WIDTH,len(unit))
            cosine = (unit[lo:hi,None]*unit[neighbors[lo:hi]]).sum(-1).clamp(-1.,1.)
            affinity = (3.-2.*cosine).reciprocal()
            local.append(affinity.sort(dim=1).values[:,2:6].mean(1))
        radius = torch.cat(local)
    return dict(gallery=unit,radius=radius,neighbors=neighbors,gallery_cameras=cameras)


def _inputs(graph,context):
    full,direct,candidates,refs,weights = (graph[key] for key in ('full_global','global_scores',
                                                                 'candidate_indices','reference_indices',
                                                                 'reference_weights'))
    count = len(full)
    if (not count or full.ndim!=2 or full.shape[1]!=len(context['gallery'])
            or full.device!=context['gallery'].device or full.dtype!=torch.float32
            or candidates.shape!=(count,CANDIDATES) or refs.shape!=(count,REFERENCES)
            or candidates.dtype!=torch.long or refs.dtype!=torch.long
            or candidates.device!=full.device or refs.device!=full.device
            or direct.shape!=candidates.shape or direct.dtype!=full.dtype or direct.device!=full.device
            or weights.shape!=(count,CANDIDATES,REFERENCES) or weights.dtype!=full.dtype or weights.device!=full.device
            or not torch.equal(candidates[:,:REFERENCES],refs)):
        raise ValueError('QUP expects native C50 and its first eight non-reordered reference indices')
    if bool((candidates.lt(0) | candidates.ge(full.shape[1])).any()):
        raise ValueError('QUP candidate indices are outside the pinned gallery roster')
    q_reference = full.gather(1,refs)
    if (not torch.equal(direct,full.gather(1,candidates))
            or bool(direct.le(0.).any() | (~torch.isfinite(direct)).any())
            or bool((weights.lt(0.) | ~torch.isfinite(weights)).any())):
        raise ValueError('QUP needs aligned positive direct affinities and finite nonnegative native votes')
    nonself = candidates[...,None].ne(refs[:,None])
    native = weights.masked_fill(~nonself,0.)
    affinity = native/q_reference[:,None]
    return direct,candidates,refs,weights,native,affinity,nonself


def _q01(votes,affinity,refs,gallery):
    # The other 42 entries describe the reference's real propensity to vote,
    # independent of query-to-reference amplitude and without its self vote.
    listening = affinity[:,REFERENCES:]
    centered = listening-listening.mean(1,keepdim=True)
    power = centered.square().mean(1).sqrt()
    informative = power.ge(.008)
    profile = F.normalize(centered.clamp_min(0.).transpose(1,2),dim=-1)
    choices = gallery[refs]
    appearance = (choices@choices.transpose(1,2)).clamp(-1.,1.)
    behavior = (profile@profile.transpose(1,2)).clamp(0.,1.)
    duplicate = ((appearance-Q01_APPEARANCE)/.12).clamp(0.,1.)
    duplicate *= ((behavior-Q01_PROFILE)/.10).clamp(0.,1.)
    duplicate *= informative[...,None] & informative[:,None,:]
    positions = torch.arange(REFERENCES,device=votes.device)
    # Native reference order follows the A4 query-to-reference score. A
    # higher reference can own only the mass it actually supplies here.
    duplicate *= positions[:,None].lt(positions)
    coverage = (votes[...,None]/votes[...,None,:].clamp_min(1.e-9)).clamp_max(1.)
    repeated = (duplicate[:,None]*coverage).amax(dim=-2)
    correction = Q01_MAX_DISCOUNT*repeated
    active = votes.gt(0.) & correction.gt(0.)
    return votes*(1.-correction),dict(q01_duplicate_pairs=int(duplicate.gt(0.).sum()),
                                      q01_duplicate_vote_edges=int(active.sum()))


def _row_median(values,valid):
    order = values.masked_fill(~valid,torch.inf).sort(dim=-1).values
    count = valid.sum(-1,keepdim=True)
    lo = ((count-1)//2).clamp_min(0)
    hi = (count//2).clamp_min(0)
    center = .5*(order.gather(-1,lo)+order.gather(-1,hi))
    return center.masked_fill(count.eq(0),0.)


def _q03(votes,affinity,candidates,radius):
    valid = votes.gt(0.)
    later = affinity[:,REFERENCES:]
    levels = later.new_tensor([.25,.50,.75])
    low,background,high = later.quantile(levels,dim=1).unbind(0)
    ref_scale = (high-low).clamp_min(.025)
    ref_reason = (affinity-background[:,None])/ref_scale[:,None]
    midpoint = _row_median(affinity,valid)
    closest = affinity.masked_fill(~valid,0.).amax(-1,keepdim=True)
    candidate_scale = (closest-midpoint).clamp_min(.025)
    if radius is not None:
        local = radius[candidates,None]
        midpoint = midpoint + .25*(local-midpoint).clamp(-candidate_scale,candidate_scale)
    candidate_reason = (affinity-midpoint)/candidate_scale
    credible = valid & ref_reason.ge(.10) & candidate_reason.ge(0.)
    supported = credible.sum(-1,keepdim=True).ge(2)
    rejected = valid & supported & ref_reason.lt(-.22) & candidate_reason.lt(-.12)

    # Select a real subset, preserving the fixed R8 meaning. A weak candidate
    # stays on the native route unless it has two defensible alternatives.
    priority = torch.minimum(-ref_reason,-candidate_reason).masked_fill(~rejected,-torch.inf)
    weakest = priority.argsort(dim=-1,descending=True,stable=True)
    cost = votes.gather(-1,weakest)*rejected.gather(-1,weakest)
    approved = cost.cumsum(-1).le(Q03_MASS_CAP*votes.sum(-1,keepdim=True)) & cost.gt(0.)
    removed = torch.zeros_like(rejected).scatter_(2,weakest,approved)
    return votes.masked_fill(removed,0.),dict(q03_candidates_with_two_references=int(supported.sum()),
                                             q03_rejected_edges=int(rejected.sum()),
                                             q03_effective_edges_removed=int(removed.sum()))


@torch.inference_mode()
def apply(graph,context,method='native'):
    """Apply the chosen QUP rule before B5.2 consumes the real reference weights."""
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f'Unknown QUP method: {method}')
    if method in ('native', 'q23', 'q25', 'q25r', 'q26', 'q28', 'q31', 'q32', 'q33', 'q34', 'q36', 'q37', 'q38', 'q40'):
        return graph,dict(queries=len(graph['full_global']),activated_queries=0,nonself_votes_changed=0)
    if method in ('q21', 'q45'):
        from qup_slate import apply_slate

        return apply_slate(graph, context)
    if method in ('q24', 'q44'):
        from qup_combination import apply_slate

        return apply_slate(graph, context)
    if method == 'q30':
        from qup_adaptive_slate import apply_slate

        return apply_slate(graph, context)
    if method == 'q49':
        from qup_frame_admission import apply_slate

        admitted, activity = apply_slate(graph, context)
        revised, temporal = apply(admitted, context, 'q48')
        return revised, {**activity, **temporal}
    direct,candidates,refs,weights,native,affinity,nonself = _inputs(graph,context)
    if method=='q01':
        revised,details = _q01(native,affinity,refs,context['gallery'])
    elif method=='q03':
        revised,details = _q03(native,affinity,candidates,context['radius'])
    else:
        if method in ('q06', 'q16'):
            from qup_triads import apply_votes

            revised, details = apply_votes(method, graph, context)
        elif method == 'q07':
            from qup_conflict import apply_votes

            revised, details = apply_votes(graph, context)
        elif method in ('q05', 'q17', 'q18'):
            from qup_spatial import apply_votes

            revised, details = apply_votes(method, graph, context)
        elif method == 'q19':
            from qup_listwise import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q29':
            from qup_head_gradient import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q39':
            from qup_auxiliary import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q41':
            from qup_occluder_consensus import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q42':
            from qup_pair_interventions import apply_votes

            revised, details = apply_votes(graph, context, baseline_scores=context['baseline_scores'],
                                           scorer=context['score_intervention'])
        elif method == 'q48':
            from qup_frame_votes import apply_votes

            revised, details = apply_votes(graph, context)
        elif method in ('q43', 'q43r'):
            from qup_rank_enrichment import apply_votes

            revised, details = apply_votes(graph, context, baseline_scores=context['baseline_scores'],
                                           scorer=context['score_intervention'], protect_full_bands=method == 'q43')
        elif method == 'q11':
            from qup_counterfactual import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q10r':
            from qup_uncertainty_recovery import apply_votes

            revised, details = apply_votes(graph, context)
        elif method == 'q22':
            from qup_combination import apply_votes

            revised, details = apply_votes(graph, context)
        elif method in ('q08', 'q09', 'q10', 'q12'):
            from qup_uncertainty import apply_votes

            revised, details = apply_votes(method, graph, context)
        elif method in ('q13', 'q14', 'q15', 'q20', 'q35'):
            from qup_transport import apply_votes

            revised, details = apply_votes('q15' if method == 'q35' else method, graph, context)
        else:
            from qup_extra import apply_votes

            revised, details = apply_votes(method, graph, context)
        if revised.shape!=native.shape or revised.dtype!=native.dtype or revised.device!=native.device:
            raise ValueError('The QUP variant changed the native vote interface')
        if bool((revised.lt(0.) | ~torch.isfinite(revised)).any()):
            raise ValueError('The QUP variant returned invalid real vote affinities')
    revised = revised.masked_fill(~nonself,0.)
    changed = revised.ne(native)
    base = direct + revised.sum(dim=-1)/REFERENCES
    previous = direct + native.sum(dim=-1)/REFERENCES
    stats = dict(queries=len(direct),activated_queries=int(changed.any(dim=(1,2)).sum()),
                 nonself_votes_changed=int(changed.sum()),self_votes_cleared=int((~nonself & weights.gt(0.)).sum()),
                 c50_head_scores_changed=int(base.ne(previous).sum()),
                 vote_mass_before=float(native.sum(dtype=torch.float64)),
                 vote_mass_after=float(revised.sum(dtype=torch.float64)),
                 max_nonself_vote_change=float((revised-native).abs().amax()),**details)
    return {**graph,'reference_weights':revised,'base_scores':base},stats
