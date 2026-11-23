"""Block diffusion decode schedule (ECE201C Project 3).

A block diffusion LLM writes its output in blocks of ``b`` tokens. Each block
starts as ``b`` unknown positions and is refined over ``R`` model calls. Every
call processes all ``b`` positions at once and reads the KV cache of all earlier
text. After the last refinement round one more call saves the K/V of the final
tokens, and the block joins the prefix.

Inputs live in the model YAML under ``project_param`` (course helper H1):

    project_param:
      decode_schedule: "block_diffusion"   # "normal" (default) or "block_diffusion"
      block_size: 8                        # b, tokens per block
      refine_rounds: 4                     # R, refinement calls per block
      kv_commit_pass: true                 # one extra call per block that saves its K/V

The same settings are also read from ``inference_param``, as kickoff slide 35
writes them:

    inference_param:
      decode_schedule: "block_diffusion"
      block_diffusion:
        block_size: 8
        refine_rounds: 4

``project_param`` wins when it sets ``decode_schedule``. With neither set, or
``decode_schedule: "normal"``, the simulator runs its original autoregressive
decode path untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

NORMAL = "normal"
BLOCK_DIFFUSION = "block_diffusion"

# GEMMs that run once per transformer layer in a decode call (dense model).
_PER_LAYER_GEMMS = ("qkv_proj", "attention_score", "attention_output", "output_proj", "ffn1", "ffn2")
# GEMMs that run once per call (the output head).
_PER_CALL_GEMMS = ("linear",)


def _as_bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"project_param.{name} must be true or false (got {value!r})")


def _as_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"project_param.{name} must be an integer (got {value!r})")
    if value < minimum:
        raise ValueError(f"project_param.{name} must be >= {minimum} (got {value})")
    return value


@dataclass(frozen=True)
class BlockDiffusionSchedule:
    """Fixed block schedule: b tokens per block, R rounds, optional K/V commit call."""

    enabled: bool = False
    block_size: int = 1
    refine_rounds: int = 1
    kv_commit_pass: bool = True

    @classmethod
    def from_project_param(cls, project_param: Optional[Mapping[str, object]]) -> "BlockDiffusionSchedule":
        params = dict(project_param or {})
        schedule = str(params.get("decode_schedule", NORMAL)).strip().lower()
        if schedule == NORMAL:
            return cls(enabled=False)
        if schedule != BLOCK_DIFFUSION:
            raise ValueError(
                f"project_param.decode_schedule must be '{NORMAL}' or '{BLOCK_DIFFUSION}' (got {schedule!r})"
            )
        block_size = _as_int(params.get("block_size", 1), "block_size", 1)
        refine_rounds = _as_int(params.get("refine_rounds", 1), "refine_rounds", 0)
        kv_commit_pass = _as_bool(params.get("kv_commit_pass", True), "kv_commit_pass")
        if refine_rounds == 0 and not kv_commit_pass:
            raise ValueError(
                "project_param: refine_rounds is 0 and kv_commit_pass is false, so a block would make no model call"
            )
        return cls(
            enabled=True,
            block_size=block_size,
            refine_rounds=refine_rounds,
            kv_commit_pass=kv_commit_pass,
        )

    @classmethod
    def from_model_config(cls, project_param: Optional[Mapping[str, object]], model_config=None) -> "BlockDiffusionSchedule":
        """Read the schedule from project_param, else from inference_param (slide 35 layout)."""
        params = dict(project_param or {})
        if "decode_schedule" in params:
            return cls.from_project_param(params)
        inference_config = getattr(model_config, "inference_config", None)
        schedule = str(getattr(inference_config, "decode_schedule", NORMAL) or NORMAL)
        settings = dict(getattr(inference_config, "block_diffusion", None) or {})
        return cls.from_project_param({"decode_schedule": schedule, **settings})

    @property
    def query_tokens(self) -> int:
        """Tokens handled by one decode call (q)."""
        return self.block_size if self.enabled else 1

    @property
    def calls_per_block(self) -> int:
        """Model calls per block: R refinement rounds, plus the K/V commit call."""
        if not self.enabled:
            return 1
        return self.refine_rounds + (1 if self.kv_commit_pass else 0)

    @property
    def calls_to_first_tokens(self) -> int:
        """Calls before the first block's tokens are known (the refinement rounds)."""
        if not self.enabled:
            return 1
        return self.refine_rounds if self.refine_rounds > 0 else 1

    def num_blocks(self, output_len: int) -> int:
        return int(math.ceil(float(output_len) / float(self.block_size))) if output_len > 0 else 0

    def block_layout(self, output_len: int) -> Tuple[int, int]:
        """Return (number of full blocks, size of the short last block or 0)."""
        return output_len // self.block_size, output_len % self.block_size

    def total_calls(self, output_len: int) -> int:
        return self.num_blocks(output_len) * self.calls_per_block

    def position_passes(self, output_len: int) -> int:
        """One position in one call is one position-pass."""
        return output_len * self.calls_per_block


def _gemm_flops(shape) -> float:
    """FLOPs of one GEMM descriptor, (M, K, N) or (batch, M, K, N): 2 * M * K * N."""
    flops = 2.0
    for dim in shape:
        flops *= float(dim)
    return flops


def decode_call_flops(gemm_shapes: Mapping[str, Tuple[int, ...]], num_layers: int) -> float:
    """GEMM FLOPs of one decode call for a dense model.

    Per layer: QKV projection, attention score, attention output, output
    projection and the two feed-forward GEMMs. Once per call: the output head.
    """
    per_layer = sum(_gemm_flops(gemm_shapes[key]) for key in _PER_LAYER_GEMMS if key in gemm_shapes)
    per_call = sum(_gemm_flops(gemm_shapes[key]) for key in _PER_CALL_GEMMS if key in gemm_shapes)
    return per_layer * float(num_layers) + per_call


def sample_points(count: int, every: int) -> list:
    """Indices to simulate out of ``count``: the first, every ``every``-th, and the last."""
    if count <= 0:
        return []
    points = {0, count - 1}
    if every and every > 0:
        points.update(range(every - 1, count, every))
    return sorted(points)


def integrate_samples(samples: Dict[int, float], count: int) -> float:
    """Sum a quantity over indices 0..count-1 from sparse samples (trapezoid rule).

    Step cost grows in a straight line with the KV length, so straight lines
    between sampled indices give the total. ``samples`` must include index 0.
    """
    if count <= 0 or not samples:
        return 0.0
    ordered = sorted(samples.items())
    total = ordered[0][1]
    for (prev_idx, prev_val), (idx, val) in zip(ordered, ordered[1:]):
        total += 0.5 * (prev_val + val) * (idx - prev_idx)
    last_idx, last_val = ordered[-1]
    total += last_val * (count - 1 - last_idx)
    return total


__all__ = [
    "BlockDiffusionSchedule",
    "decode_call_flops",
    "integrate_samples",
    "sample_points",
    "NORMAL",
    "BLOCK_DIFFUSION",
]
