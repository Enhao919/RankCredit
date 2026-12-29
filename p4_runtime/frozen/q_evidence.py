"""Candidate evidence operators around the native Q49 QUP vote interface."""

import torch

from vote_norm import legal_reference_mask


METHODS = ('Q02','Q04','Q09','Q10','Q13','Q14','Q16')


def _mean(values, valid, dim):
    return values.masked_fill(~valid, 0.).sum(dim, keepdim=True)/valid.sum(dim,keepdim=True).clamp_min(1)


def _median(values, valid):
    size = valid.sum(-1,keepdim=True)
    ordered = values.masked_fill(~valid,torch.inf).sort(-1).values
    left = ordered.gather(-1, ((size-1)//2).clamp_min(0))
    right = ordered.gather(-1,(size//2).clamp_min(0))
    return ((left+right)*.5).masked_fill(size.eq(0),0.)


def _rescale(votes, valid):
    return votes.masked_fill(~valid,0.) * (votes.shape[-1]/valid.sum(-1,keepdim=True).clamp_min(1))


def _endpoints(gallery,candidates,refs):
    cosine = gallery[candidates] @ gallery[refs].transpose(1,2)
    return (3.-2.*cosine.clamp(-1.,1.)).reciprocal()


def _neighborhoods(neighbors,candidates,refs,k):
    table = neighbors[:,:k]
    cn,rn = table[candidates],table[refs]
    common = cn[:,:,None,:,None].eq(rn[:,None,:,None,:]).any(-1).sum(-1)
    forward = cn[...,None].eq(refs[:,None,None]).any(-2)
    backward = rn[:,None].eq(candidates[...,None,None]).any(-1)
    return common/(2*k-common).clamp_min(1), forward & backward


def proxy_compensation(votes, valid, candidates, refs, qaff, gallery, neighbors):
    """Replace the missing sample budget with geometric evidence from real proxies."""
    n = votes.shape[-1]
    pair = _endpoints(gallery,candidates,refs)
    overlap, mutual = _neighborhoods(neighbors,candidates,refs,n)
    responsibility = pair * (1.+overlap+mutual.to(pair.dtype)) * valid
    norm = responsibility.sum(-1,keepdim=True).clamp_min(1.e-9)
    expected = (pair*responsibility).sum(-1,keepdim=True)/norm
    own = candidates[...,None].eq(refs[:,None,:]).to(votes.dtype)
    # Query amplitude at the missing reference informs its expected budget, but
    # every delivered vote is attached to one distinct genuine proxy reference.
    unavailable = (own*qaff[:,None]).sum(-1,keepdim=True) * expected
    return votes + unavailable * responsibility/norm


def balance_reference_evidence(votes,valid):
    """Give low-degree references higher weight without inflating sparse rows."""
    degree = _mean(votes,valid,1)
    reference_live = valid.any(1,keepdim=True)
    center = _mean(degree,reference_live,-1)
    influence = (center / degree.clamp_min(center*1.e-3+1.e-9)).sqrt()
    influence = torch.where(reference_live,influence,0.)
    mass = (influence * valid).sum(-1,keepdim=True)
    square_mass = (influence.square() * valid).sum(-1,keepdim=True)
    effective = mass.square()/square_mass.clamp_min(1.e-12)
    observed = valid.sum(-1,keepdim=True).clamp_min(1)
    confidence = (effective/observed).clamp(0.,1.).sqrt()
    return votes * influence * votes.shape[-1] * confidence / mass.clamp_min(1.e-12)


def choose_personal_references(votes,valid,gallery,neighbors,candidates,refs):
    """Choose a fixed-size personal panel ranked by local pair lift and reciprocity."""
    n = refs.shape[-1]
    pair = _endpoints(gallery,candidates,refs)
    baseline = _mean(pair,valid,1)
    overlap, mutual = _neighborhoods(neighbors,candidates,refs,n)
    lift = (pair/baseline.clamp_min(1.e-7)) * (1.+overlap+mutual.to(pair.dtype))
    selected = lift.masked_fill(~valid,-torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:max(1,n//2)]
    personal = torch.zeros_like(valid).scatter_(-1,selected,True) & valid
    return _rescale(votes,personal)


def suppress_reference_conflict(votes,valid):
    """Discount a reference when its centered sign conflicts with the others."""
    reference_center = _mean(votes,valid,1)
    signed = (votes-reference_center).masked_fill(~valid,0.)
    polarity = signed.sign()
    remaining = polarity.sum(-1,keepdim=True)-polarity
    opposes = signed*remaining<0.
    residual_weight = 1./(1.+remaining.abs())
    return _rescale(votes*torch.where(opposes,residual_weight,1.),valid)


def propagate_informative_votes(votes,valid,qaff):
    """Use each reference's log density ratio against other references as information."""
    affinity = votes / qaff[:,None].clamp_min(1.e-8)
    posterior = (affinity+1.e-8)*valid
    posterior = posterior/posterior.sum(1,keepdim=True).clamp_min(1.e-8)
    other = posterior.sum(-1,keepdim=True)-posterior
    peers = (valid.sum(-1,keepdim=True)-valid.to(torch.int64)).clamp_min(1)
    background = other/peers
    information = (posterior+1.e-8).log() - (background+1.e-8).log()
    centered = (posterior*information).sum(1,keepdim=True)
    gain = (information-centered).clamp_min(0.) * valid
    specific = votes*gain
    fraction = specific/(specific.sum(-1,keepdim=True)+votes.sum(-1,keepdim=True)).clamp_min(1.e-9)
    # Preserve ordinary evidence and selectively reinvest its budget in edges
    # whose reference-derived posterior distinguishes this candidate.
    return _rescale(votes + fraction*votes.sum(-1,keepdim=True),valid)


def paired_median_of_means(votes,valid):
    """Balance strong/weak ranked reference pairs before robustly aggregating."""
    length = votes.shape[-1]
    if length%2:
        votes = torch.nn.functional.pad(votes,(0,1))
        active = torch.nn.functional.pad(valid,(0,1))
    else:
        active = valid
    middle = votes.shape[-1]//2
    paired = active[...,:middle].to(votes.dtype)+active[...,middle:].flip(-1)
    values = (votes[...,:middle]+votes[...,middle:].flip(-1))/paired.clamp_min(1.)
    robust = _median(values,paired.gt(0.))
    native = _mean(votes,active,-1)
    adjusted = votes[...,:length] * robust / native.clamp_min(1.e-12)
    return _rescale(adjusted,valid)


def multiscale_support(votes,valid,neighbors,candidates,refs):
    """Integrate short and broad reciprocal gallery connections on each edge."""
    widths = (2,4,min(8,neighbors.shape[1]))
    evidence=[]
    for size in widths:
        common,mutual = _neighborhoods(neighbors,candidates,refs,size)
        evidence.append(common+mutual.to(common.dtype))
    scales = torch.stack(evidence,dim=-1)
    persistence = scales.gt(0.).to(votes.dtype).mean(-1)
    value = 1.+(scales.amin(-1)+scales.mean(-1))/2.*persistence
    value = (value/_mean(value,valid,-1).clamp_min(1.e-9)) * valid
    return _rescale(votes*value,valid)


def _availability(value, weights):
    value = torch.as_tensor(value,dtype=torch.bool,device=weights.device)
    return value.expand(len(weights))


@torch.inference_mode()
def apply(graph,method,*,gallery,neighbors,direct=None,query=None,has_time=False,has_camera=False,**_):
    """Keep Q49 timing for backed rows and change only QUP evidence otherwise."""
    if method not in METHODS:
        raise ValueError(f'Unknown evidence intervention {method}')
    weights = graph['reference_weights']
    trusted = _availability(has_time,weights) | _availability(has_camera,weights)
    stats = dict(trusted_metadata_queries=int(trusted.sum()), visual_queries=int((~trusted).sum()),
                 nonself_votes_changed=0)
    if bool(trusted.all()):
        return graph,stats
    if 'stage6_legal_vote_count' in graph:
        raise ValueError('QUP evidence transforms must run on original nonself votes')
    valid = legal_reference_mask(graph)
    votes = weights.masked_fill(~valid,0.)
    candidates,refs = graph['candidate_indices'],graph['reference_indices']
    safe_candidates = candidates.clamp(0,len(gallery)-1)
    safe_refs = refs.clamp(0,len(gallery)-1)
    if method == 'Q02':
        qaff = graph['full_global'].gather(1,safe_refs)
        usable = refs.ge(0) & refs.lt(len(gallery))
        if 'reference_valid_mask' in graph:
            usable &= graph['reference_valid_mask'].bool()
        if 'reference_padding_mask' in graph:
            usable &= ~graph['reference_padding_mask'].bool()
        qaff = qaff.masked_fill(~usable,0.)
        revised = proxy_compensation(votes,valid,safe_candidates,safe_refs,qaff,gallery,neighbors)
    elif method == 'Q04':
        revised = balance_reference_evidence(votes,valid)
    elif method == 'Q09':
        revised = choose_personal_references(votes,valid,gallery,neighbors,safe_candidates,safe_refs)
    elif method == 'Q10':
        revised = suppress_reference_conflict(votes,valid)
    elif method == 'Q13':
        qaff = graph['full_global'].gather(1,safe_refs)
        revised = propagate_informative_votes(votes,valid,qaff)
    elif method == 'Q14':
        revised = paired_median_of_means(votes,valid)
    else:
        revised = multiscale_support(votes,valid,neighbors,safe_candidates,safe_refs)
    revised = revised.masked_fill(~valid,0.)
    revised = torch.where(trusted[:,None,None],weights,revised)
    if not bool(torch.isfinite(revised).all() & revised.ge(0.).all()):
        raise ValueError(f'{method} produced invalid real vote values')
    stats['nonself_votes_changed'] = int((valid & revised.ne(weights)).sum())
    base = graph['global_scores']+revised.masked_fill(~valid,0.).sum(-1)/weights.shape[-1]
    if 'base_scores' in graph:
        base = torch.where(trusted[:,None],graph['base_scores'],base)
    return {**graph,'reference_weights':revised,'base_scores':base},stats
