# Project 3: block diffusion LLM decoding in RAPID-LLM

This adds a block diffusion decode schedule to RAPID-LLM. It is a timing and memory
model only: no mask-filling kernel and no text-quality evaluation.

## What is modeled

- Output is written in blocks of `b` tokens.
- Every call of a block handles `q = b` tokens at once and attends over the prompt plus
  all tokens up to the end of the current block. Weights and cached K/V are read once
  per call. Compute grows with `q`.
- A block takes `R` refinement calls, then one more call that saves the K/V of its final
  tokens (`kv_commit_pass`). That call makes no logits, so it has no output head. The
  block then joins the prefix.
- Model calls = blocks x (R + 1). Position-passes = output tokens x (R + 1).

## Inputs

All inputs are in the model YAML, under `project_param` (course helper H1):

```yaml
project_param:
  decode_schedule: "block_diffusion"  # "normal" or "block_diffusion"
  block_size: 8                       # b
  refine_rounds: 4                    # R
  kv_commit_pass: true                # the extra K/V call per block
```

The same settings are also read from `inference_param`, in the layout kickoff slide 35
shows and the sweep configs under `configs/model-config/course_project/sweeps/` use:

```yaml
inference_param:
  decode_schedule: "block_diffusion"
  block_diffusion:
    block_size: 8
    refine_rounds: 4
```

`project_param` wins when it sets `decode_schedule`. With neither set, or with
`decode_schedule: "normal"`, the original decode path runs and every output number is
unchanged.

## Files changed

| File | Change |
|---|---|
| `block_diffusion.py` (new) | Schedule inputs and checks, call counts, GEMM FLOPs per call |
| `config.py` | `LLMInferenceConfig` keeps `decode_schedule` and `block_diffusion` from `inference_param` |
| `llm_util.py` | `autoregressive_decoder_gemm`: the literal 1 becomes `q` in every decode GEMM shape |
| `inference_timing.py` | Per-call timing for `q` tokens, output head over batch x `q` rows and left out of the K/V call, decode memory peak for `q` tokens, schedule hand-off, time to first token, tokens per second, report values |
| `simulate_inference_graph.py` | `_build_block_diffusion_decode_graph`: the decode loop walks blocks instead of tokens and prices every block |
| `run_perf.py` | Prints and writes model calls, position-passes, decode GEMM FLOPs and peak memory when the schedule is on |
| `configs/model-config/course_project/Llama3.1-8B_inf.yaml` | Set to the first evaluation point (batch 1, prompt 512, output 128, b = 8, R = 4) |

## Running it

```bash
python -m pip install -r requirements.txt pytest matplotlib

# one run
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml

# the evaluation in PROJECTS.md and the case studies, written to p3_results/*.csv
python p3_experiments.py required
python p3_experiments.py sweep
python p3_experiments.py hardware
python p3_experiments.py prompt
python p3_plots.py
```

## Required evaluation

Llama-3.1-8B, one A100 80 GB, prompt 512, b = 8, R = 4 with the K/V call. Total time is
prefill plus decode. Peak memory is the larger of the prefill and decode peaks.

| Batch | Output | Normal decode: total time, calls, peak | Block diffusion: total time, calls, peak | Decode speedup |
|---|---|---|---|---|
| 1 | 128 | 1.586 s, 128, 15.14 GiB | 1.001 s, 80, 15.14 GiB | 1.61x |
| 1 | 256 | 3.137 s, 256, 15.14 GiB | 1.966 s, 160, 15.14 GiB | 1.61x |
| 16 | 128 | 2.191 s, 128, 17.91 GiB | 1.755 s, 80, 17.91 GiB | 1.34x |
| 16 | 256 | 3.939 s, 256, 17.91 GiB | 3.066 s, 160, 17.91 GiB | 1.34x |
| 64 | 128 | 4.131 s, 128, 26.79 GiB | 5.163 s, 80, 26.79 GiB | 0.69x |
| 64 | 256 | 6.510 s, 256, 26.79 GiB | 8.570 s, 160, 26.79 GiB | 0.69x |

`p3_results/required.csv` also has the same runs without the K/V call (R calls per block).

## Assumptions

- R is fixed. Samplers that stop on a confidence threshold are represented by their average.
- The K/V call has the same shapes as a refinement call but no output head.
- The output head of a block call is priced over all batch x `b` rows.
- Every block is priced. Nothing in the block path is interpolated.
- `refine_rounds` is at least 1. The K/V call alone makes no tokens.
- The unmasking step and the embedding lookup cost nothing. RAPID-LLM already prices embedding at zero.
- The K/V cache is exact, with causal attention across blocks, as in Block Diffusion (Arriola et al.).
- Only GQA and MHA attention are modeled for `q > 1`. MLA raises `NotImplementedError`.
- An output length that `b` does not divide ends with one shorter block.
- Time to first token is prefill plus the R refinement calls of the first block.

## Checks

- Feature off: output is byte-identical to the course branch for the Llama-3.1-8B,
  Qwen3-30B-A3B and MiMo-7B course configs.
- `block_size: 1`, `refine_rounds: 1`, `kv_commit_pass: false` (one call per token) gives the
  same decode time as normal decode at batch 1, and within 0.06% at batch 16 and 64.
- The six sweep configs give the same decode time, total time, time to first token, tokens
  per second and memory as the `bd_output/` results on `dev/bpape`.
- `pytest -q`: 36 passed, 2 skipped, as on the course branch.
