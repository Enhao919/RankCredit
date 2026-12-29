"""Protect visual leaders through an upstream QUP vote reserve."""

import torch

from qup_innovations import _independent_witness
from vote_norm import legal_reference_mask


def availability(value, rows, device):
    return torch.as_tensor(value,device=device,dtype=torch.bool).expand(rows)


def project(graph, leader, protected, votes, legal):
    from b5 import B5_SETTINGS

    c50 = graph['candidate_indices']
    direct, full = graph['global_scores'], graph['full_global']
    width = graph['reference_indices'].shape[1]
    minimum = 1.-B5_SETTINGS['negative_scale']
    maximum = 1.+B5_SETTINGS['positive_scale']
    in_head = c50.eq(leader[:,None])
    vote_mean = votes.sum(-1)/width
    worst_winner = full.gather(1,leader[:,None]).squeeze(1)+(minimum*vote_mean*in_head).sum(1)
    competitor = (direct+maximum*vote_mean).masked_fill(in_head,-torch.inf).amax(1)
    head_mask = torch.zeros_like(full,dtype=torch.bool).scatter_(1,c50,True)
    head_mask.scatter_(1,leader[:,None],True)
    unvoted = full.masked_fill(head_mask,-torch.inf).amax(1)
    highest = torch.maximum(competitor,unvoted)
    # Reserve the smallest additional QUP evidence that covers the frozen score range.
    epsilon = torch.finfo(full.dtype).eps * 8
    reserve = (highest-worst_winner+epsilon).clamp_min(0.) * protected
    winner_legal = legal & in_head[...,None]
    count = winner_legal.sum((1,2))
    distributed = reserve*width/(minimum*count.clamp_min(1))
    modified = votes + winner_legal*distributed[:,None,None]
    direct_row = full.clone()
    fallback = reserve * count.eq(0)
    direct_row.scatter_add_(1,leader[:,None],fallback[:,None])
    head_direct = direct_row.gather(1,c50)
    return {**graph,'full_global':direct_row,'global_scores':head_direct,'reference_weights':modified,
            'base_scores':head_direct+modified.sum(-1)/width}, {
                'protected_queries':int(protected.sum()),'reserve_activated':int(reserve.gt(0).sum()),
                'winner_off_c50_or_without_refs':int((protected & count.eq(0)).sum()),
                'mean_required_reserve':float(reserve.mean())}


@torch.inference_mode()
def apply(graph,method,*,gallery,neighbors,direct=None,raw=None,has_time=False,has_camera=False,**kwargs):
    if method not in ('Q07','Q15'):
        raise ValueError(f'Unsupported QUP guard {method}')
    c50 = graph['candidate_indices']
    missing = ~(availability(has_time,len(c50),c50.device) | availability(has_camera,len(c50),c50.device))
    if not bool(missing.any()):
        return graph,{'protected_queries':0,'corroborated_leader_changes':0}
    raw = raw if raw is not None else direct
    if isinstance(raw,dict):
        raw = raw['full_global']
    if raw is None or raw.shape!=graph['full_global'].shape:
        raise ValueError('The prior must use the same raw CLS roster as the A4 graph')
    nearest = raw.argsort(dim=1,descending=True,stable=True)[:,:8]
    affinities = raw.gather(1,nearest)
    ordinary_gap = (affinities[:,1:-1]-affinities[:,2:]).median(1).values
    leading_gap = affinities[:,0]-affinities[:,1]
    anchor = nearest[:,0]
    direct_leader = c50.gather(1,graph['global_scores'].argmax(1,keepdim=True)).squeeze(1)
    legal = legal_reference_mask(graph)
    width = graph['reference_indices'].shape[1]
    native = graph['reference_weights'].masked_fill(~legal,0.)
    normalized = native * (width/legal.sum(-1,keepdim=True).clamp_min(1))
    votes = torch.where(missing[:,None,None],normalized,graph['reference_weights'])
    if method=='Q07':
        protected = missing & (leading_gap.ge(ordinary_gap) | direct_leader.eq(anchor))
        leader = anchor
    else:
        propagated = graph['global_scores'] + normalized.sum(-1)/width
        contender = c50.gather(1,propagated.argmax(1,keepdim=True)).squeeze(1)
        corroboration,_ = _independent_witness(raw,neighbors,anchor,contender[:,None])
        margin = affinities[:,0]-raw.gather(1,contender[:,None]).squeeze(1)
        selective = (missing & contender.ne(anchor) & contender.eq(direct_leader) & corroboration[:,0]
                     & margin.le(ordinary_gap))
        leader = torch.where(selective,contender,anchor)
        protected = missing
    revised,stats = project(graph,leader,protected,votes,legal)
    for key in ('full_global','global_scores','reference_weights','base_scores'):
        mask = missing.reshape((-1,) + (1,)*(graph[key].ndim-1))
        revised[key] = torch.where(mask,revised[key],graph[key])
    stats['corroborated_leader_changes'] = int((leader!=anchor).sum())
    return revised,stats
