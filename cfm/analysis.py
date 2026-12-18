"""Teacher-path diagnostics, independent of Stage-2 model weights."""
import torch

from cfm.geometry import lookup_geometry
from cfm.metrics import geometry_distance


@torch.no_grad()
def intermediate_available(source, target, retrieval, tol=1e-6):
    """Strict midpoint test for an interior code that beats both endpoints."""
    a = lookup_geometry(source, retrieval.geometry)
    b = lookup_geometry(target, retrieval.geometry)
    m = (a + b) / 2
    idx, score = retrieval.search(m, return_scores=True)
    # Nearest endpoint score at the midpoint; use the larger score to avoid
    # declaring a third code just because of FP32 normalization error.
    endpoint_score = torch.maximum((m*a).sum(-1), (m*b).sum(-1))
    different = source.flatten(1) != target.flatten(1)
    third = (idx != source.flatten(1)) & (idx != target.flatten(1))
    return (different & third & (score > endpoint_score + tol)).reshape_as(source)


class PathDiagnostics:
    def __init__(self, steps):
        self.steps = steps
        self.total = 0
        self.different = 0
        self.intermediate = 0
        self.unique_sum = 0
        self.jumps = 0
        self.first_jump_hist = [0] * steps
        self.distance_sums = [0.] * (steps + 1)
        self.groups = {
            'same': {'count': 0, 'unique': 0, 'jumps': 0, 'distances': [0.] * (steps + 1)},
            'intermediate': {'count': 0, 'unique': 0, 'jumps': 0, 'distances': [0.] * (steps + 1)},
            'no_intermediate': {'count': 0, 'unique': 0, 'jumps': 0, 'distances': [0.] * (steps + 1)},
        }
        for name in ('cos_lt_0.90', 'cos_0.90_to_0.95', 'cos_0.95_to_0.99', 'cos_ge_0.99'):
            self.groups[name] = {'count': 0, 'unique': 0, 'jumps': 0, 'distances': [0.] * (steps + 1)}

    @torch.no_grad()
    def update(self, path, source, target, valid, intermediate=None):
        mask = valid.expand_as(source)
        geometry = path.retrieval.geometry
        if intermediate is None:
            intermediate = intermediate_available(source, target, path.retrieval)
        a, b = source[mask], target[mask]
        diff = a != b
        has = intermediate[mask]
        self.total += a.numel()
        self.different += int(diff.sum())
        self.intermediate += int(has.sum())
        indices = [a]
        for j in range(1, self.steps):
            t = torch.full((source.shape[0],), j / self.steps, device=source.device)
            indices.append(path.sample(source, target, t).current_indices[mask])
        indices.append(b)
        stack = torch.stack(indices)
        changed = stack[1:] != stack[:-1]
        jumps = changed.sum(dim=0)
        # Exact unique counts also work for ties and duplicate code directions.
        ordered = stack.sort(dim=0).values
        unique = 1 + (ordered[1:] != ordered[:-1]).sum(dim=0)
        self.unique_sum += int(unique.sum())
        self.jumps += int(jumps.sum())
        first = changed.int().argmax(dim=0)
        for j in range(self.steps):
            self.first_jump_hist[j] += int(((first == j) & changed.any(dim=0)).sum())
        distances = torch.stack([geometry_distance(x, b, geometry) for x in indices])
        for j, value in enumerate(distances):
            self.distance_sums[j] += float(value.sum())
        cos = 1 - distances[0]
        groups = {
            'same': ~diff, 'intermediate': diff & has, 'no_intermediate': diff & ~has,
            'cos_lt_0.90': cos < .9, 'cos_0.90_to_0.95': (cos >= .9) & (cos < .95),
            'cos_0.95_to_0.99': (cos >= .95) & (cos < .99), 'cos_ge_0.99': cos >= .99,
        }
        for name, selected in groups.items():
            stats = self.groups[name]
            stats['count'] += int(selected.sum())
            stats['unique'] += int(unique[selected].sum())
            stats['jumps'] += int(jumps[selected].sum())
            for j in range(self.steps+1):
                stats['distances'][j] += float(distances[j, selected].sum())

    def result(self):
        if not self.total:
            raise ValueError('No valid latent cells in diagnostic dataset')
        groups = {}
        for name, g in self.groups.items():
            n = g['count']
            groups[name] = {'count': n}
            if n:
                groups[name].update(mean_unique_codes=g['unique']/n, mean_jump_count=g['jumps']/n,
                                    distance_curve=[x/n for x in g['distances']])
        return {
            'valid_tokens': self.total,
            'same_code_ratio': 1 - self.different / self.total,
            'intermediate_available_ratio': self.intermediate / self.different if self.different else None,
            'mean_unique_codes': self.unique_sum / self.total,
            'mean_jump_count': self.jumps / self.total,
            'stay_ratio': 1 - self.jumps / (self.steps * self.total),
            'first_jump_hist': self.first_jump_hist,
            'first_jump_times': [(j+1)/self.steps for j in range(self.steps)],
            'oracle_distance_curve': [x / self.total for x in self.distance_sums],
            'groups': groups,
        }
