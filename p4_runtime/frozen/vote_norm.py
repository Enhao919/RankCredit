"""Normalize each candidate's legal C50/R8 reference votes."""

def legal_reference_mask(graph):
    """An indexed legal zero vote counts toward the structural denominator."""
    candidates = graph['candidate_indices']
    references = graph['reference_indices']
    gallery_size = graph['full_global'].shape[1]
    valid_candidates = candidates.ge(0) & candidates.lt(gallery_size)
    valid_references = references.ge(0) & references.lt(gallery_size)
    if 'candidate_valid_mask' in graph:
        valid_candidates &= graph['candidate_valid_mask'].bool()
    if 'reference_valid_mask' in graph:
        valid_references &= graph['reference_valid_mask'].bool()
    if 'reference_padding_mask' in graph:
        valid_references &= ~graph['reference_padding_mask'].bool()
    legal = (valid_candidates[..., None] & valid_references[:, None, :]
             & candidates[..., None].ne(references[:, None, :]))
    if 'vote_valid_mask' in graph:
        legal &= graph['vote_valid_mask'].bool()
    return legal


def normalize_reference_votes(graph):
    """Convert a sum divided by the fixed number of slots into a legal-vote mean."""
    if 'stage6_legal_vote_count' in graph:
        raise ValueError('Reference votes already carry stage-six normalization')
    legal = legal_reference_mask(graph)
    raw = graph['reference_weights']
    width = raw.shape[-1]
    if raw.shape != legal.shape or width < 1:
        raise ValueError('Reference vote weights and topology do not align')
    count = legal.sum(dim=-1)
    factor = width / count.clamp_min(1).to(raw)
    corrected = raw.masked_fill(~legal, 0.) * factor[..., None]
    base_scores = graph['global_scores'] + corrected.sum(dim=-1) / width
    return {
        **graph, 'reference_weights': corrected, 'base_scores': base_scores,
        'stage6_legal_vote_count': count,
    }, {
        'vote_normalization_queries': len(raw),
        'vote_normalization_adjusted_candidates': int(((count > 0) & (count < width)).sum()),
        'vote_normalization_empty_candidates': int((count == 0).sum()),
        'vote_normalization_legal_slots': int(count.sum()),
    }
