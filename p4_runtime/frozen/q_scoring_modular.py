"""Apply one QUP intervention before the original frozen scoring chain."""

import torch

def upstream_graph(final, method, registry, evidence):
    graph, audit = registry.apply(final,method,registry.module,**evidence)
    for key in ('candidate_indices','reference_indices','reference_weights','full_global','global_scores','base_scores'):
        if graph[key].shape != final[key].shape:
            raise ValueError(f'{method} changed QUP output shape for {key}')
    if not torch.equal(graph['reference_indices'],final['reference_indices']):
        raise ValueError(f'{method} changed the fixed R8 roster')
    if evidence['has_time'] and not torch.equal(graph['candidate_indices'],final['candidate_indices']):
        raise ValueError(f'{method} overwrote Q49 admissions where time is available')
    if not bool(torch.isfinite(graph['reference_weights']).all()):
        raise ValueError(f'{method} produced nonfinite QUP votes')
    return graph,audit
