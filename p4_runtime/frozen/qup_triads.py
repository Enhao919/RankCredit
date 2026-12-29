"""Conditional triad and shared-feature residual evidence on native QUP edges."""

import torch

from qup import REFERENCES, _inputs


def _conditional_triads(direct,q_ref,votes,affinity):
    """Ask whether a reference distinguishes candidates with comparable query evidence."""
    valid = votes.gt(0.)
    span = (direct[:,:1]-direct[:,-1:]).clamp_min(.025)
    width = .12*span+.005
    q_gap = (direct[...,None]-direct[:,None,:]).abs()
    position = torch.arange(direct.shape[1],device=direct.device)
    comparable = q_gap.le(2.5*width[...,None]) & position[:,None].ne(position)
    peer = (-q_gap/width[...,None]).exp()*comparable
    peer = peer[...,None]*valid[:,None,:,:]
    support = peer.sum(dim=2)
    spread = affinity[:,REFERENCES:].std(dim=1,unbiased=False).clamp(.025,.16)
    advantage = (affinity[:,:,None,:]-affinity[:,None,:,:])/spread[:,None,None,:]
    preference = (peer*advantage.tanh()).sum(dim=2)/support.clamp_min(1.e-9)
    reliability = ((q_ref-direct[:,-1:])/span).clamp(0.,1.)
    evidence = preference*(support/2.5).clamp(0.,1.)*(.55+.45*reliability[:,None,:])
    conditioned = (affinity+.28*spread[:,None,:]*evidence).clamp(0.,1.)
    revised = torch.where(valid & support.gt(.2),q_ref[:,None,:]*conditioned,votes)
    # Avoid altering an edge when its calibrated conditional affinity is identical.
    revised = torch.where(conditioned.eq(affinity),votes,revised)
    changed = revised.ne(votes)
    return revised,dict(q06_conditioned_edges=int(changed.sum()),
                        q06_queries_with_comparable_triads=int(changed.any(dim=(1,2)).sum()),
                        q06_edges_with_weighted_peer_support=int((valid & support.ge(2.)).sum()),
                        q06_positive_conditioning=int((changed & revised.gt(votes)).sum()),
                        q06_negative_conditioning=int((changed & revised.lt(votes)).sum()))


def _projection_inputs(direct,refs,candidates,context):
    """Express the A4 affinity geometry without modifying any frozen feature."""
    gallery = context['gallery']
    gallery_r = gallery[refs]
    gallery_c = gallery[candidates]
    observed_pair = (gallery_c@gallery_r.transpose(1,2)).clamp(-1.,1.)
    qr = ((3.-direct[:,:REFERENCES].reciprocal())*.5).clamp(-.985,.985)
    qc = ((3.-direct.reciprocal())*.5).clamp(-.985,.985)
    common = qc[...,None]*qr[:,None,:]
    residual_scale = ((1.-qc.square())[...,None]*(1.-qr.square())[:,None,:]).clamp_min(.01).sqrt()
    residual = (observed_pair-common)/residual_scale

    reference_cosine = (gallery_r@gallery_r.transpose(1,2)).clamp(-1.,1.)
    residual_reference = (reference_cosine-qr[...,None]*qr[:,None,:])
    scale = ((1.-qr.square())[...,None]*(1.-qr.square())[:,None,:]).clamp_min(.01).sqrt()
    residual_reference = residual_reference/scale
    different = ~torch.eye(REFERENCES,dtype=torch.bool,device=direct.device)
    camera = context.get('gallery_cameras')
    if camera is not None:
        camera = camera[refs]
        different = different & camera[...,None].ne(camera[:,None,:])
    independent = different & residual_reference.abs().le(.86) & reference_cosine.lt(.96)
    return observed_pair,common,residual,independent


def _feature_residual(direct,votes,candidates,refs,context):
    pair,common,residual,independent = _projection_inputs(direct,refs,candidates,context)
    feasible = residual.abs().le(1.08) & votes.gt(0.)
    valid_tail = feasible[:,REFERENCES:]
    tail = residual[:,REFERENCES:].masked_fill(~valid_tail,torch.inf).sort(dim=1).values
    count = valid_tail.sum(1)
    median = tail.gather(1,((count-1)//2).clamp_min(0)[:,None])[:,0]
    floor = (median+.12).clamp_min(.23)
    floor = torch.where(count.ge(4),floor,torch.ones_like(floor))
    novel = ((residual-floor[:,None,:])/.60).clamp(0.,1.)*feasible
    witness = (novel[:,:,None,:]*independent[:,None,:,:]).amax(-1)
    corroborated = (novel*witness).sqrt()

    share = (common.clamp_min(0.)/pair.clamp_min(.15)).clamp(0.,1.)
    common_only = ((share-.48)/.52).clamp(0.,1.)*(1.-novel)
    can_compare = independent.any(-1)[:,None,:] & feasible
    boost = .24*corroborated
    discount = .16*common_only*can_compare
    revised = votes*(1.+boost-discount)
    return revised,dict(q16_independent_residual_edges=int(boost.gt(0.).sum()),
                        q16_common_component_discounted=int(discount.gt(0.).sum()),
                        q16_queries_with_residual_support=int(boost.gt(0.).any(dim=(1,2)).sum()),
                        q16_incompatible_projection_edges=int((~feasible & votes.gt(0.)).sum()))


@torch.inference_mode()
def apply_votes(method,graph,context):
    """Return real B×50×8 nonself weights for Q06 or Q16."""
    direct,candidates,refs,_,votes,affinity,_ = _inputs(graph,context)
    method = method.lower()
    if method=='q06':
        return _conditional_triads(direct,direct[:,:REFERENCES],votes,affinity)
    if method=='q16':
        return _feature_residual(direct,votes,candidates,refs,context)
    raise ValueError(f'Unknown QUP triad or residual method: {method}')
