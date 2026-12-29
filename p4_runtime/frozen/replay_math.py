"""Independent CPU evaluation: full gallery and deterministic tie handling."""
import numpy as np


def apply_candidates(global_scores, indices, candidate_scores):
    result = np.array(global_scores, copy=True)
    if indices.shape != candidate_scores.shape or len(indices) != len(result):
        raise ValueError('Candidate dimensions do not match')
    result[np.arange(len(result))[:, None], indices] = candidate_scores
    return result


def metrics(scores, query_labels, gallery_labels, query_cameras, gallery_cameras):
    scores = np.asarray(scores)
    if scores.shape != (len(query_labels), len(gallery_labels)):
        raise ValueError('Full query/gallery dimensions do not match')
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite retrieval scores')
    ap, rank1, first = [], [], []
    gallery_order = np.arange(len(gallery_labels))
    for row, pid, camera in zip(scores, query_labels, query_cameras):
        order = np.lexsort((gallery_order, -row))
        valid = (gallery_labels != -1) & ~((gallery_labels == pid) & (gallery_cameras == camera))
        order = order[valid[order]]
        hits = gallery_labels[order] == pid
        if not hits.any():
            raise ValueError('Query has no cross-camera positive; do not silently drop it')
        hit_ranks = np.flatnonzero(hits) + 1
        ap.append(float(np.mean(np.arange(1, len(hit_ranks) + 1) / hit_ranks)))
        rank1.append(int(hits[0]))
        first.append(int(order[0]))
    return np.asarray(ap, np.float64), np.asarray(rank1, np.int8), np.asarray(first, np.int64)
