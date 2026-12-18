"""Stage-1 data contracts."""
from dataclasses import dataclass
from typing import Tuple
from torch import Tensor

@dataclass(frozen=True)
class VQMetadata:
    """Identity and topology of the frozen Stage-1 VQVAE."""

    vocab_size: int  # K
    embed_dim: int  # D
    downsample_factor: int
    input_range: str
    checkpoint_sha256: str
    config_sha256: str


@dataclass(frozen=True)
class PadInfo:
    """Padding applied before encoding / after decoding."""

    original_hw: Tuple[int, int]
    padded_hw: Tuple[int, int]
    pad_bottom: int
    pad_right: int


@dataclass
class VQEncoding:
    """Result of HQ tokenization (or of encoding an arbitrary RGB image)."""

    indices: Tensor  # [B, h, w] long
    quantized: Tensor  # [B, D, h, w]
