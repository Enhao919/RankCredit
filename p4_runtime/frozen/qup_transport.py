"""Information, transport, robust pooling and sparse-code QUP alternatives."""

import math

import torch

from qup import REFERENCES, _inputs


def _relative(direct):
    width = (direct[:,:1]-direct[:,-1:]).clamp_min(.025)
    return ((direct-direct[:,-1:])/width).clamp(0.,1.)


def _information_gain(direct,affinity,votes):
    """Measure conditional reference information over observed candidate states."""
    witness = affinity[:,REFERENCES:]
    center = witness.median(dim=1).values
    spread = witness.std(dim=1,unbiased=False)
    positive = (witness > center[:,None]+.08*spread[:,None]) & spread[:,None].ge(.012)
    belief = (2.8*_relative(direct)[:,REFERENCES:]).softmax(1)
    # Integer histograms keep the probability sums independent of CUDA atomic
    # addition order. The candidate beliefs still resolve to about 0.24 ppm.
    counts = (belief*(1<<22)).round().to(torch.long)
    total = counts.sum(1,keepdim=True)
    partition = torch.zeros_like(counts)
    gains = []
    for position in range(REFERENCES):
        states = 1<<position
        histogram = counts.new_zeros((len(counts),states))
        mass = histogram.scatter_add(1,partition,counts).to(belief.dtype)
        present = histogram.scatter_add(1,partition,counts*positive[...,position]).to(belief.dtype)
        chance = (present/mass.clamp_min(1.e-10)).clamp(0.,1.)
        binary_entropy = -torch.xlogy(chance,chance)-torch.xlogy(1.-chance,1.-chance)
        gains.append(((mass/total)*binary_entropy).sum(1)/math.log(2.))
        partition = partition+positive[...,position].to(torch.long)*states
    information = torch.stack(gains,dim=1)
    reliability = .55+.45*_relative(direct)[:,:REFERENCES]
    value = information*reliability
    supply = votes.sum(1)
    mean = (supply*value).sum(1,keepdim=True)/supply.sum(1,keepdim=True).clamp_min(1.e-10)
    revised = votes*(1.+.34*(value-mean)[:,None,:])
    return revised,dict(q13_informative_reference_slots=int(information.gt(.08).sum()),
                        q13_redundant_reference_slots=int((information.lt(.025) & spread.ge(.012)).sum()),
                        q13_expected_information_bits=float(information.sum(dtype=torch.float64)),
                        q13_queries_with_measured_information=int(information.gt(.08).any(1).sum()))


def _transport(kernel,rows,columns,steps=32):
    """Solve the entropy-regularized coupling with a masked dustbin corner."""
    eps = 1.e-10
    dual_columns = torch.ones_like(columns)
    for _ in range(steps):
        dual_rows = rows/(kernel@dual_columns[...,None]).squeeze(-1).clamp_min(eps)
        dual_columns = columns/(kernel.transpose(1,2)@dual_rows[...,None]).squeeze(-1).clamp_min(eps)
    return dual_rows[...,None]*kernel*dual_columns[:,None,:]


def _partial_transport(direct,affinity,votes):
    """Let references leave mass unmatched and candidates decline excess evidence."""
    available = votes.gt(0.)
    row_mass = votes.sum(-1)
    col_mass = votes.sum(1)
    scale = col_mass.sum(1,keepdim=True)
    total = scale.clamp_min(1.e-10)
    source = col_mass/total
    preference = (2.4*_relative(direct)).masked_fill(row_mass.eq(0.),-40.).softmax(1)
    capacity = 1.16*(.55*row_mass/total + .45*preference)
    tail = affinity[:,REFERENCES:]
    background = tail.median(dim=1).values
    spread = tail.std(dim=1,unbiased=False).clamp_min(.050)
    quality = (affinity-background[:,None])/spread[:,None]
    supported = (votes*quality.ge(.5)).sum(dim=(1,2),keepdim=False)[:,None]/total
    matched = (.86+.10*supported).clamp(.86,.96)

    # Dummy row absorbs unspent reference capacity. Dummy column accounts
    # for candidates that receive less than capacity. They cannot match each other.
    kernel = (1.40*quality).clamp(-6.,6.).exp()*available
    candidate_gap = kernel.new_ones((*kernel.shape[:2],1))
    reference_gap = (1.2*(.6-_relative(direct)[:,:REFERENCES])).exp()
    dustbin = torch.cat((reference_gap,reference_gap.new_zeros((len(votes),1))),dim=1)
    kernel = torch.cat((torch.cat((kernel,candidate_gap),dim=-1),dustbin[:,None,:]),dim=1)
    rows = torch.cat((capacity,1.-matched),dim=1)
    columns = torch.cat((source,(capacity.sum(1,keepdim=True)-matched).clamp_min(.01)),dim=1)
    plan = _transport(kernel,rows,columns)
    residual = (plan.sum(-1)-rows).abs().sum(1)
    valid = scale[:,0].gt(0.) & residual.lt(.025)
    real = plan[:,:-1,:-1]*total[...,None]
    revised = torch.where(valid[:,None,None],votes.lerp(real,.48),votes)
    return revised,dict(q14_transport_queries=int(valid.sum()),
                        q14_transport_fallback_queries=int((~valid).sum()),
                        q14_unmatched_native_vote_mass=float((plan[:,-1,:-1]*total*valid[:,None]).sum(dtype=torch.float64)),
                        q14_row_marginal_error_sum=float(residual[valid].sum(dtype=torch.float64)),
                        q14_real_transported_mass=float((real*valid[:,None,None]).sum(dtype=torch.float64)))


def _weighted_median(values,weights):
    values,order = values.sort(dim=-1,stable=True)
    weights = weights.gather(-1,order)
    middle = .5*weights.sum(dim=-1,keepdim=True)
    position = weights.cumsum(dim=-1).lt(middle).sum(-1,keepdim=True)
    return values.gather(-1,position.clamp_max(values.shape[-1]-1))


def _robust_pool(direct,affinity,votes,refs,context):
    """Winsorize isolated high votes on a candidate's robust affinity scale."""
    valid = votes.gt(0.)
    reliability = (.55+.45*_relative(direct)[:,:REFERENCES])[:,None,:]*valid
    center = _weighted_median(affinity,reliability)
    mad = _weighted_median((affinity-center).abs(),reliability)
    scale = (1.4826*mad).clamp_min(.036)
    fence = center+1.50*scale
    outlier = (affinity-fence).clamp_min(0.)
    dictionary = context['gallery'][refs]
    similar = dictionary@dictionary.transpose(1,2)
    duplicate = similar.ge(.94)
    different = ~torch.eye(REFERENCES,dtype=torch.bool,device=direct.device)&~duplicate
    camera = context.get('gallery_cameras')
    if camera is not None:
        labels = camera[refs]
        different &= labels[...,None].ne(labels[:,None,:])
    near = affinity[:,:,:,None].sub(affinity[:,:,None,:]).abs() <= scale[...,None]*.70
    contributes = near & affinity[:,:,None,:].ge(fence[...,None]) & valid[:,:,None,:]
    corroborated = (contributes & different[:,None]).any(-1)
    damped = outlier.gt(0.) & ~corroborated & valid & valid.sum(-1,keepdim=True).ge(4)
    discount = .58*outlier*damped*direct[:,None,:REFERENCES]
    revised = (votes-discount).clamp_min(0.)
    return revised,dict(q15_isolated_outlier_edges=int(damped.sum()),
                        q15_corroborated_outlier_edges=int((corroborated & valid & outlier.gt(0.)).sum()),
                        q15_queries_with_robust_change=int(damped.any(dim=(1,2)).sum()),
                        q15_removed_outlier_mass=float(discount.sum(dtype=torch.float64)))


def _sparse_codes(observed,gram,valid,steps=20):
    """Solve nonnegative L1-regularized coding in the fixed R8 Gram matrix."""
    bound = gram.abs().sum(-1).amax(1,keepdim=True).clamp_min(1.)
    delta = .95/bound[...,None]
    code = torch.zeros_like(observed)
    for _ in range(steps):
        gradient = code@gram-observed+.095
        code = (code-delta*gradient).clamp_min(0.)*valid
        code = code/(code.sum(-1,keepdim=True)/1.65).clamp_min(1.)
    captured = (2.*(observed*code).sum(-1,keepdim=True)-((code@gram)*code).sum(-1,keepdim=True)).clamp(0.,1.)
    return code,captured


def _reconstruction(direct,candidates,refs,votes,context):
    """Replace native path products with query–candidate sparse-code agreement."""
    normal = context['gallery']
    dictionary = normal[refs]
    gram = dictionary@dictionary.transpose(1,2)
    q_reference = direct[:,:REFERENCES]
    observed_query = ((3.-q_reference.reciprocal())*.5).clamp(-1.,1.)[:,None,:]
    observed_candidate = normal[candidates]@dictionary.transpose(1,2)
    query_code,query_quality = _sparse_codes(observed_query,gram,votes.gt(0.).any(1,keepdim=True))
    candidate_code,candidate_quality = _sparse_codes(observed_candidate,gram,votes.gt(0.))
    query_dist = query_code/query_code.sum(-1,keepdim=True).clamp_min(1.e-10)
    cand_dist = candidate_code/candidate_code.sum(-1,keepdim=True).clamp_min(1.e-10)
    shared_code = (query_dist*cand_dist*query_quality*candidate_quality).clamp_min(0.).sqrt()
    support = shared_code.sum(dim=(1,2),keepdim=True)
    average = votes.sum(dim=(1,2),keepdim=True)/support.clamp_min(1.e-10)
    reassembled = (shared_code*average.clamp(.15,18.)).minimum(q_reference[:,None,:])
    ready = (query_code.gt(.015).sum(-1,keepdim=True).ge(2) & query_quality.ge(.1)
             & candidate_quality.ge(.06).sum(1,keepdim=True).ge(6) & support.gt(1.))
    revised = torch.where(ready,reassembled,votes)
    return revised,dict(q20_queries_with_sparse_reconstruction=int(ready.sum()),
                        q20_supported_sparse_rows=int((candidate_code.gt(.015).any(-1) & ready[:,0,:]).sum()),
                        q20_retained_sparse_reference_slots=int((query_code.gt(.015) & ready).sum()),
                        q20_nonzero_sparse_vote_edges=int((reassembled.gt(0.) & ready).sum()),
                        q20_query_explained_energy=float((query_quality*ready).sum(dtype=torch.float64)))


@torch.inference_mode()
def apply_votes(method,graph,context):
    """Return real B×50×8 nonself weights for Q13, Q14, Q15 or Q20."""
    direct,candidates,refs,_,votes,affinity,_ = _inputs(graph,context)
    method = method.lower()
    if method=='q13':
        return _information_gain(direct,affinity,votes)
    if method=='q14':
        return _partial_transport(direct,affinity,votes)
    if method=='q15':
        return _robust_pool(direct,affinity,votes,refs,context)
    if method=='q20':
        return _reconstruction(direct,candidates,refs,votes,context)
    raise ValueError(f'Unknown transport QUP method: {method}')
