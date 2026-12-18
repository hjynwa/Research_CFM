"""Exact, bounded-memory maximum inner product search."""
import torch

from cfm.vq_adapter import _stage1_fp32


class FullCodebookRetrieval:
    def __init__(self, geometry, token_chunk_size=1024, code_chunk_size=8192):
        if geometry.ndim != 2 or geometry.dtype != torch.float32 or min(geometry.shape) < 1:
            raise ValueError('geometry must be FP32 [K,D]')
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 1
               for x in (token_chunk_size, code_chunk_size)):
            raise ValueError('chunk sizes must be positive integers')
        self.geometry = geometry.detach().contiguous()
        self.token_chunk_size = token_chunk_size
        self.code_chunk_size = code_chunk_size

    @torch.no_grad()
    def search(self, queries, prefer=None, return_scores=False):
        """Search [...,D], optionally preferring the given index on exact ties.

        Chunks are visited in increasing code order. Preferred scores are
        gathered from the same matrix product, avoiding a second dot product.
        """
        if (queries.ndim < 2 or queries.shape[-1] != self.geometry.shape[-1]
                or queries.device != self.geometry.device or not queries.is_floating_point()
                or not torch.isfinite(queries).all()):
            raise ValueError('queries must be finite floating tensors [...,D] on the geometry device')
        shape = queries.shape[:-1]
        flat = queries.float().reshape(-1, queries.shape[-1])
        if prefer is not None:
            if (prefer.shape != shape or prefer.dtype != torch.long or prefer.device != flat.device
                    or (prefer < 0).any() or (prefer >= len(self.geometry)).any()):
                raise ValueError('prefer must contain valid code indices matching the query shape')
            prefer = prefer.reshape(-1)
        output = torch.empty(flat.shape[0], dtype=torch.long, device=flat.device)
        values = torch.empty(flat.shape[0], dtype=torch.float32, device=flat.device)
        with _stage1_fp32(flat.device):
            for start in range(0, len(flat), self.token_chunk_size):
                end = min(start + self.token_chunk_size, len(flat))
                q = flat[start:end]
                best = q.new_full((len(q),), -torch.inf)
                index = torch.zeros(len(q), dtype=torch.long, device=q.device)
                preferred_score = best.clone()
                preferred = prefer[start:end] if prefer is not None else None
                for offset in range(0, len(self.geometry), self.code_chunk_size):
                    bank = self.geometry[offset:offset + self.code_chunk_size]
                    scores = q @ bank.T
                    local_score, local_index = scores.max(dim=-1)
                    improve = local_score > best
                    best = torch.where(improve, local_score, best)
                    index = torch.where(improve, local_index + offset, index)
                    if preferred is not None:
                        local = preferred - offset
                        inside = (local >= 0) & (local < len(bank))
                        score = scores.gather(1, local.clamp(0, len(bank) - 1)[:, None]).squeeze(1)
                        preferred_score = torch.where(inside, score, preferred_score)
                if preferred is not None:
                    index = torch.where(preferred_score == best, preferred, index)
                output[start:end] = index
                values[start:end] = best
        result = output.reshape(shape)
        return (result, values.reshape(shape)) if return_scores else result
