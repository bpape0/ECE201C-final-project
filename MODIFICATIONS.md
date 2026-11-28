# Block diffusion changes on dev/gregev

Guy Regev, November 28, 2026. This branch is built on `master` at `cc5e32c`.

This file explains what I changed, why, and how I checked it. `Rapid-LLM_diffusion/PROJECT3.md`
is the shorter reference for the inputs and the run commands.

## Summary

I added a block diffusion decode schedule to RAPID-LLM. The output is written in blocks of
`b` tokens. Each block takes `R` refinement calls plus one call that saves the block's K/V,
and every call handles all `b` positions at once. The K/V call has no output head. It is a
timing and memory model only.

Everything is off by default. With no block diffusion settings in the model YAML, the
simulator runs the original decode path and every number is unchanged.

## Design decisions

1. **R + 1 calls per block.** This is what Brian and I agreed on, and it matches the Project 3
   slides and Algorithm 2 of the Block Diffusion paper. Because `PROJECTS.md` says only
   "R model calls", I made the K/V call a switch (`kv_commit_pass`) and I report both counts.
   The course staff has not ruled between the two readings.
2. **Settings are accepted in two places.** Brian's sweep YAMLs put them under
   `inference_param`, as kickoff slide 35 shows. The course README says project inputs go
   under `project_param`. I read both. `project_param` wins when it sets `decode_schedule`.
3. **The normal decode path is not touched.** `build_decode_graph` branches at the top into a
   separate block diffusion method. I did this so the feature-off numbers cannot move.
4. **The q tokens of a call are extra rows of each GEMM.** The weights and the cached K/V stay
   one operand that is read once per call, and the FLOPs scale with q. That gives the
   "read once, compute q times" behavior without any special case in the timing model.
5. **Context length.** Every call of block k attends over the prompt plus all tokens through
   the end of block k, because positions inside a block attend both ways.
6. **Every block is priced.** I do not interpolate in the block path. Normal decode still
   uses the original sampling over tokens.
7. **Short last block.** If `b` does not divide the output length, the last block is shorter
   and is priced on its own.
8. **Time to first token** is prefill plus the R refinement calls of the first block.
9. **FLOPs** are GEMM FLOPs for a dense model: 2 x M x K x N per GEMM, summed over the layers
   and the output head, for every call. The K/V call has no head FLOPs.
10. **The K/V call has no output head.** It saves the block's K/V and makes no logits, so I
    price it as a refinement call without the head. Brian's branch does the same.
11. **The output head of a block call covers batch x b rows.** The original code describes the
    head as (batch, 1, hidden, vocab) and the GEMM timer drops the leading batch number. That
    is harmless in normal decode, where the head is limited by reading its weights. With `b`
    tokens per call and a large batch it is not, so with the block schedule on I pass the
    head as one GEMM over batch x b rows, like the other decode GEMMs.

## File by file

| File | What I changed |
|---|---|
| `block_diffusion.py` (new) | The schedule: reading and checking the settings, calls per block, FLOPs per call |
| `llm_util.py` | `autoregressive_decoder_gemm`: replaced the `NotImplementedError` guard. The literal 1 is now `q` in the QKV projection, attention score, attention output, output projection, feed-forward and output head shapes. MLA with `q > 1` still raises. |
| `inference_timing.py` | `output_seq_len` follows `query_tokens`. The decode memory peak is sized for `q` tokens. With the schedule on, the output head is priced over batch x `q` rows and is left out of the K/V call. `calc_decode_time` passes the schedule to the decode loop. `calc_total_inference_time` reports calls, position-passes, FLOPs, time to first token and tokens per second for the block schedule. |
| `simulate_inference_graph.py` | New `_build_block_diffusion_decode_graph`, which walks blocks instead of tokens and prices every block as R refinement calls plus the K/V call. `InferenceConfig` gained `block_diffusion`, `block_size`, `calls_per_block`, `refine_rounds` and `kv_commit_pass`, all defaulting to normal decode. |
| `config.py` | `LLMInferenceConfig` now always keeps `decode_schedule` and `block_diffusion` from `inference_param`. Brian's `parse_diffusion_model_config` still works. |
| `run_perf.py` | Prints and writes the schedule, model calls, position-passes, FLOPs and peak memory when the schedule is on. Brian's `OUTPUT_DIR` change is kept. |
| `configs/model-config/course_project/Llama3.1-8B_inf.yaml` | Set to the first evaluation point (batch 1, prompt 512, output 128, b = 8, R = 4). I replaced the placeholder `project_param` and `inference_param` blocks in this one file. The `_ORIGINAL` backup and the six sweep YAMLs are unchanged. |
| `p3_experiments.py` (new) | Runs the required evaluation and the case studies, one `run_perf.py` call per point, and writes a CSV per experiment |
| `p3_plots.py` (new) | Draws the two plots from the CSVs |
| `p3_results/` (new) | Results: `required.csv`, `sweep.csv`, `hardware.csv`, `prompt.csv` and two plots |
| `PROJECT3.md` (new) | Inputs, run commands, required-evaluation table, assumptions |

## How I checked it

- **Feature off.** Output is byte-identical to `master` for the Llama-3.1-8B original config,
  Qwen3-30B-A3B and MiMo-7B.
- **Against Brian's baseline.** With his six sweep YAMLs forced to normal decode, the results
  are identical to the files he committed under `output/`.
- **Brian's six sweep YAMLs as written** now turn block diffusion on:

  | Batch | Output | Model calls | Decode | Total | Peak memory | Decode speedup |
  |---|---|---|---|---|---|---|
  | 1 | 128 | 80 | 0.9642 s | 1.0008 s | 15.14 GiB | 1.61x |
  | 1 | 256 | 160 | 1.9294 s | 1.9660 s | 15.14 GiB | 1.61x |
  | 16 | 128 | 80 | 1.2943 s | 1.7550 s | 17.91 GiB | 1.34x |
  | 16 | 256 | 160 | 2.6051 s | 3.0657 s | 17.91 GiB | 1.34x |
  | 64 | 128 | 80 | 3.3419 s | 5.1628 s | 26.79 GiB | 0.69x |
  | 64 | 256 | 160 | 6.7493 s | 8.5702 s | 26.79 GiB | 0.69x |

- **Against Brian's block diffusion results.** At these six points the decode time, total
  time, time to first token, tokens per second and memory are the same as the `bd_output/`
  results on `dev/bpape`.
- **Call price.** Block size 1 with one refinement call per token and no K/V call gives the
  same decode time as normal decode at batch 1, and within 0.06% at batch 16 and 64.
- **FLOPs.** At b = 8 and R = 4 the decode FLOPs are 4.93x normal decode. That is R + 1 = 5
  calls per token, less the output head on the K/V call.
- **Unit tests.** `pytest -q` gives 36 passed and 2 skipped, the same as `master`.

## Things to know

- **`output/` still holds the baseline under block diffusion names.** The six folders Brian
  committed contain normal decode numbers, because nothing read the settings when they were
  generated. Re-running the README loop on this branch overwrites them with block diffusion
  results. `p3_results/required.csv` has both schedules side by side.
- **Run leftovers show up as untracked.** `output/LLM/` and `p3_results/configs/` appear
  after any run, since `.gitignore` no longer ignores them.
- **Block diffusion runs take longer than normal decode runs,** because every block is priced.
- **The R versus R + 1 question is still open with the staff.** `required.csv` has both.
- **Validation against published results is in the slides,** not in this repo.

## How to run

From `Rapid-LLM_diffusion/`:

```bash
python -m pip install -r requirements.txt pytest matplotlib

python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml

python p3_experiments.py required
python p3_experiments.py sweep
python p3_experiments.py hardware
python p3_experiments.py prompt
python p3_plots.py
```
