"""Use the fit-only ordered-camera frame likelihood in real QUP votes."""

import torch


DIRECT_LOG_RATIO_SCALE = .015
BRIDGE_LOG_RATIO_SCALE = .00375


@torch.inference_mode()
def apply_votes(graph, context):
    candidates, references, original = (graph[key] for key in ('candidate_indices', 'reference_indices', 'reference_weights'))
    prior = context['frame_prior']
    cameras, frames = context['gallery_cameras'], context['gallery_frames']
    query_camera = context['query_cameras'][:, None]
    query_frame = context['query_frames'][:, None]
    target_camera, target_frame = cameras[candidates], frames[candidates]
    anchor_camera, anchor_frame = cameras[references], frames[references]
    direct = prior.likelihood(query_camera, query_frame, target_camera, target_frame)
    query_anchor = prior.likelihood(query_camera, query_frame, anchor_camera, anchor_frame)
    bridge = prior.likelihood(anchor_camera[:, None, :], anchor_frame[:, None, :],
                              target_camera[..., None], target_frame[..., None])
    trust = query_anchor.sigmoid()
    delta = DIRECT_LOG_RATIO_SCALE * direct[..., None] + BRIDGE_LOG_RATIO_SCALE * bridge * trust[:, None, :]
    valid = candidates[..., None].ne(references[:, None, :]) & original.gt(0.)
    revised = (original + delta).clamp_min(0.).masked_fill(~valid, 0.)
    return revised, {
        'q48_query_candidate_evidence': int(direct.ne(0.).sum()),
        'q48_reference_candidate_evidence': int((bridge.ne(0.) & valid).sum()),
        'q48_distinct_evidence_queries': int(direct.ne(0.).any(dim=1).sum()),
        'q48_max_affinity_change': float((revised - original.masked_fill(~valid, 0.)).abs().max()),
    }
