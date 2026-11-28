"""Block diffusion decode schedule.

Settings come from the model YAML, either

    project_param:
      decode_schedule: "block_diffusion"   # or "normal" (default)
      block_size: 8                        # b
      refine_rounds: 4                     # R
      kv_commit_pass: true                 # extra K/V call per block, no output head

or the slide 35 layout

    inference_param:
      decode_schedule: "block_diffusion"
      block_diffusion:
        block_size: 8
        refine_rounds: 4

project_param wins if it sets decode_schedule. Anything else runs normal decode.
"""

from dataclasses import dataclass

NORMAL = "normal"
BLOCK_DIFFUSION = "block_diffusion"

# per-layer GEMMs of a decode call (dense model)
_PER_LAYER_GEMMS = ("qkv_proj", "attention_score", "attention_output", "output_proj", "ffn1", "ffn2")
# once per call: the output head
_PER_CALL_GEMMS = ("linear",)


def _as_bool(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"block diffusion setting {name} must be true or false (got {value!r})")


def _as_int(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"block diffusion setting {name} must be an integer (got {value!r})")
    if value < minimum:
        raise ValueError(f"block diffusion setting {name} must be >= {minimum} (got {value})")
    return value


@dataclass(frozen=True)
class BlockDiffusionSchedule:
    """b tokens per block, R refinement calls, optional K/V call."""

    enabled: bool = False
    block_size: int = 1
    refine_rounds: int = 1
    kv_commit_pass: bool = True

    @classmethod
    def from_project_param(cls, project_param):
        params = dict(project_param or {})
        schedule = str(params.get("decode_schedule", NORMAL)).strip().lower()
        if schedule == NORMAL:
            return cls(enabled=False)
        if schedule != BLOCK_DIFFUSION:
            raise ValueError(f"decode_schedule must be '{NORMAL}' or '{BLOCK_DIFFUSION}' (got {schedule!r})")
        block_size = _as_int(params.get("block_size", 1), "block_size", 1)
        # R >= 1: the K/V call has no head so it can't make tokens by itself
        refine_rounds = _as_int(params.get("refine_rounds", 1), "refine_rounds", 1)
        kv_commit_pass = _as_bool(params.get("kv_commit_pass", True), "kv_commit_pass")
        return cls(enabled=True, block_size=block_size, refine_rounds=refine_rounds, kv_commit_pass=kv_commit_pass)

    @classmethod
    def from_model_config(cls, project_param, model_config=None):
        # project_param first, then inference_param
        params = dict(project_param or {})
        if "decode_schedule" in params:
            return cls.from_project_param(params)
        inference_config = getattr(model_config, "inference_config", None)
        schedule = str(getattr(inference_config, "decode_schedule", NORMAL) or NORMAL)
        settings = dict(getattr(inference_config, "block_diffusion", None) or {})
        return cls.from_project_param({"decode_schedule": schedule, **settings})

    @property
    def query_tokens(self):
        # q: tokens per decode call
        return self.block_size if self.enabled else 1

    @property
    def calls_per_block(self):
        if not self.enabled:
            return 1
        return self.refine_rounds + (1 if self.kv_commit_pass else 0)

    @property
    def calls_to_first_tokens(self):
        # the refinement calls of the first block
        if not self.enabled:
            return 1
        return self.refine_rounds


def _gemm_flops(shape):
    # 2*M*K*N, shape is (M, K, N) or (batch, M, K, N)
    flops = 2.0
    for dim in shape:
        flops *= float(dim)
    return flops


def decode_call_flops(gemm_shapes, num_layers, include_head=True):
    """GEMM FLOPs of one decode call. include_head=False for the K/V call."""
    per_layer = sum(_gemm_flops(gemm_shapes[key]) for key in _PER_LAYER_GEMMS if key in gemm_shapes)
    per_call = 0.0
    if include_head:
        per_call = sum(_gemm_flops(gemm_shapes[key]) for key in _PER_CALL_GEMMS if key in gemm_shapes)
    return per_layer * float(num_layers) + per_call
