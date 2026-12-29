"""Label-free NPSS graphs, per-query Market metrics and paired uncertainty."""
import hashlib
from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F


def _positive_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _values(value):
    return value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else list(value)


@torch.no_grad()
def retrieval_graphs(query_features, gallery_features, query_sources, gallery_sources,
                     candidates=50, references=8, control_strategy='near', seed=1234,
                     return_full=False):
    """Build fixed global retrieval/bridge graphs without consulting identities.

    Source identifiers identify physical images only. Matching source IDs are
    excluded from all ranked sets and have zero full_global score. Candidate,
    reference and control indices always address the supplied gallery locally.
    Controls affect no NPSS weights. For small galleries, references and their
    disjoint controls receive half the smallest available gallery budget; the
    bridge bonus still divides by the originally requested reference count.
    """
    if not _positive_integer(candidates) or not _positive_integer(references):
        raise ValueError('Candidate and reference budgets must be positive integers')
    if control_strategy not in ('near', 'tail', 'random'):
        raise ValueError('control_strategy must be near, tail or random')
    q = torch.as_tensor(query_features).detach().float()
    g = torch.as_tensor(gallery_features, device=q.device).detach().float()
    if (q.ndim != 2 or g.ndim != 2 or not len(q) or not len(g) or
            not q.shape[1] or q.shape[1] != g.shape[1] or
            not torch.isfinite(q).all() or not torch.isfinite(g).all() or
            (q.norm(dim=-1) <= 1e-12).any() or (g.norm(dim=-1) <= 1e-12).any()):
        raise ValueError('Expected finite nonzero query/gallery vectors of equal dimension')
    query_sources, gallery_sources = _values(query_sources), _values(gallery_sources)
    if len(query_sources) != len(q) or len(gallery_sources) != len(g):
        raise ValueError('Expected one source identifier per feature vector')
    # Encode physical-source equality once, keeping the BxG comparison on the
    # feature device. Filenames work too; no identity labels enter this map.
    source_codes = {}
    def encode(values):
        try:
            return [source_codes.setdefault(value, len(source_codes)) for value in values]
        except TypeError as error:
            raise ValueError('Source identifiers must be scalar, hashable values') from error
    query_codes = torch.tensor(encode(query_sources), device=q.device)
    gallery_codes = torch.tensor(encode(gallery_sources), device=q.device)
    excluded = query_codes[:, None] == gallery_codes[None, :]
    available = int((~excluded).sum(1).min().item())
    if available < 2:
        raise ValueError('Every query needs at least two distinct-source gallery images')
    count, bridges = min(int(candidates), available), min(int(references), available // 2)
    q, g = F.normalize(q, dim=-1), F.normalize(g, dim=-1)
    full = (1 + (2 - 2 * q @ g.T).clamp_min(0)).reciprocal()
    full.masked_fill_(excluded, 0.)
    ranked = full.masked_fill(excluded, -torch.inf).argsort(dim=1, descending=True, stable=True)
    selected = ranked[:, :count]
    reference = ranked[:, :bridges]
    if control_strategy == 'near':
        control = ranked[:, bridges:2 * bridges]
    elif control_strategy == 'tail':
        # Start at candidate rank C; wrap to the next nonreference ranks when
        # a small gallery has no tail. This preserves distinct controls.
        rows = []
        for row in range(len(q)):
            allowed = int((~excluded[row]).sum().item())
            start = max(count, bridges)
            rows.append(torch.cat([ranked[row, start:allowed], ranked[row, bridges:start]])[:bridges])
        control = torch.stack(rows)
    else:
        rows = []
        for row, source in enumerate(query_sources):
            allowed = int((~excluded[row]).sum().item())
            pool = ranked[row, bridges:allowed]
            digest = hashlib.sha256(f'{seed}:{type(source).__name__}:{source}'.encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'little') % (2**63-1))
            positions = torch.randperm(len(pool), generator=generator)[:bridges].to(q.device)
            rows.append(pool[positions])
        control = torch.stack(rows)
    scores = full.gather(1, selected)
    qr = full.gather(1, reference)
    rg = (1 + (2 - 2 * torch.einsum('brd,bcd->bcr', g[reference], g[selected])).clamp_min(0)).reciprocal()
    weights = qr[:, None, :] * rg
    result = dict(candidate_indices=selected, reference_indices=reference,
                  control_indices=control, global_scores=scores,
                  base_scores=scores + weights.sum(-1) / int(references),
                  reference_weights=weights)
    if return_full:
        result['full_global'] = full
    return result


def metrics_with_queries(scores, qlabels, glabels, qcameras, gcameras):
    """Stable descending-score Market-1501 evaluation, excluding junk and self-camera positives."""
    scores = torch.as_tensor(scores).detach().double().cpu()
    qlabels, glabels, qcameras, gcameras = map(_values, (qlabels, glabels, qcameras, gcameras))
    if (scores.ndim != 2 or scores.shape != (len(qlabels), len(glabels)) or
            len(qcameras) != len(qlabels) or len(gcameras) != len(glabels) or
            not len(qlabels) or not len(glabels) or not torch.isfinite(scores).all()):
        raise ValueError('Scores and query/gallery metadata must have matching finite shapes')
    order = scores.argsort(dim=1, descending=True, stable=True).tolist()
    aps, rank1s, hits = [], [], []
    for query, ranked in enumerate(order):
        retained = [index for index in ranked if glabels[index] != -1 and not
                    (glabels[index] == qlabels[query] and gcameras[index] == qcameras[query])]
        correct = np.asarray([glabels[index] == qlabels[query] for index in retained], dtype=np.float64)
        positives = correct.sum()
        if not positives:
            aps.append(None)
            rank1s.append(None)
            continue
        precision = correct.cumsum() / np.arange(1, len(correct) + 1)
        aps.append(float((precision * correct).sum() / positives))
        rank1s.append(float(correct[0]))
        hits.append([float(correct[:rank].any()) for rank in (1, 5, 10)])
    if not hits:
        raise ValueError('All query identities have no valid cross-camera gallery match')
    cmc = np.asarray(hits).mean(0)
    return dict(mAP=float(np.mean([value for value in aps if value is not None])),
                rank1=float(cmc[0]), rank5=float(cmc[1]), rank10=float(cmc[2]),
                per_query_ap=aps, per_query_rank1=rank1s)


def paired_interval(base_ap, new_ap, query_ids, seed=1234, draws=1000):
    """Paired identity-cluster bootstrap of the query-weighted mean AP difference.

    Resample identities with replacement, preserving all their query differences.
    Divide the summed sampled differences by the sampled query count, rather
    than averaging identity means. Missing AP on either arm excludes the pair.
    """
    if not _positive_integer(draws):
        raise ValueError('draws must be a positive integer')
    base_ap, new_ap, query_ids = map(_values, (base_ap, new_ap, query_ids))
    if len(base_ap) != len(new_ap) or len(query_ids) != len(base_ap):
        raise ValueError('Paired AP arrays and query identities must have equal lengths')
    groups = {}
    for base, new, identity in zip(base_ap, new_ap, query_ids):
        if base is None or new is None:
            continue
        base, new = float(base), float(new)
        if not np.isfinite(base) or not np.isfinite(new):
            raise ValueError('AP pairs must be finite or None')
        groups.setdefault(identity, []).append(new - base)
    if not groups:
        raise ValueError('No valid paired queries for bootstrap')
    grouped = list(groups.values())
    sums = np.asarray([sum(group) for group in grouped], dtype=np.float64)
    counts = np.asarray([len(group) for group in grouped], dtype=np.int64)
    generator = np.random.default_rng(seed)
    selections = generator.integers(0, len(grouped), size=(int(draws), len(grouped)))
    samples = sums[selections].sum(1) / counts[selections].sum(1)
    return dict(difference=float(sums.sum() / counts.sum()),
                ci95=np.quantile(samples, [.025, .975]).tolist(),
                clusters=len(grouped), queries=int(counts.sum()))
