# Notes on the block diffusion changes (dev/gregev)

Guy Regev. This branch sits on top of `master` at `cc5e32c`.

`Rapid-LLM_diffusion/PROJECT3.md` has the inputs and the run commands. This file is about
what I changed, why, and how to re-run my checks.

## What it does

RAPID-LLM can now decode in blocks. A block is `b` tokens. It takes `R` refinement calls and
then one more call that only saves the block's K/V, so R + 1 calls per block, and every call
works on all `b` positions together. It's a timing and memory model. It says nothing about
text quality.

It's off unless the model YAML turns it on. When it's off the simulator takes the original
decode path and none of the numbers change.

## Choices I made

R + 1 calls or R calls. Brian and I went with R + 1. That's what the Project 3 slides show
and what Algorithm 2 in the Block Diffusion paper does. `PROJECTS.md` only says "R model
calls" and the staff hasn't told us which one they want, so the K/V call can be turned off
with `kv_commit_pass: false`, and `required.csv` has both versions.

Where the settings live. They're read from `project_param`, which is where the course README
says project inputs go, and also from `inference_param`, which is how slide 35 and Brian's
sweep YAMLs write them. If both are present, `project_param` wins.

Normal decode is not touched. `build_decode_graph` jumps to a separate method when the block
schedule is on. I didn't want any chance of the baseline numbers moving.

How a call is priced. The `q` tokens of a call are just more rows in each GEMM. The weights
and the cached K/V are still read once per call, and the FLOPs go up with `q`. That is the
whole "read once, compute q times" effect and it needs no special case in the timing model.

Context length. A call in block k sees the prompt plus everything through the end of block
k, because positions inside a block attend in both directions.

The K/V call has no output head. It has the same shapes as a refinement call but it doesn't
produce logits, so the head is left out of its time and its FLOPs.

The output head covers batch x b rows. The original code hands the head to the GEMM timer
as (batch, 1, hidden, vocab), and the timer ignores the batch number. In normal decode that
doesn't matter, because the head is limited by reading its weights. With `b` tokens per call
and a large batch it does, so in block mode I pass the head as one GEMM with batch x b rows,
same as the other decode GEMMs.

Smaller things:

- Every block is run. Nothing is interpolated in the block path. Normal decode still samples
  tokens the way it did before.
- If `b` doesn't divide the output length, the last block is shorter and gets its own price.
- Time to first token is prefill plus the R refinement calls of the first block.
- FLOPs are GEMM FLOPs for a dense model: 2 x M x K x N per GEMM, over the layers plus the head.
- `refine_rounds` has to be at least 1.

## Files

| File | What changed |
|---|---|
| `block_diffusion.py` (new) | Reads and checks the settings, calls per block, FLOPs per call |
| `llm_util.py` | In `autoregressive_decoder_gemm` the literal 1 is now `q` in every decode GEMM shape. MLA with `q > 1` raises. |
| `inference_timing.py` | Per-call timing and the decode memory peak use `q`. In block mode the head covers batch x `q` rows and is skipped on the K/V call. Reports calls, position-passes, FLOPs, time to first token and tokens per second. |
| `simulate_inference_graph.py` | New `_build_block_diffusion_decode_graph`. It walks blocks, R refinement calls plus the K/V call each. |
| `config.py` | `LLMInferenceConfig` keeps `decode_schedule` and `block_diffusion` from `inference_param` |
| `run_perf.py` | Writes the schedule, model calls, position-passes, FLOPs and peak memory when the schedule is on |
| `configs/model-config/course_project/Llama3.1-8B_inf.yaml` | Set to the first evaluation point (batch 1, prompt 512, output 128, b = 8, R = 4). The `_ORIGINAL` copy and the six sweep YAMLs are as they were. |
| `p3_experiments.py`, `p3_plots.py` (new) | Run the required evaluation and the case studies, write the CSVs and the two plots |
| `p3_results/` (new) | `required.csv`, `sweep.csv`, `hardware.csv`, `prompt.csv`, two plots |
| `PROJECT3.md` (new) | Inputs, run commands, required table, assumptions |

## Checks

The six required points, from Brian's sweep YAMLs as they are:

| Batch | Output | Model calls | Decode | Total | Peak memory | Decode speedup |
|---|---|---|---|---|---|---|
| 1 | 128 | 80 | 0.9642 s | 1.0008 s | 15.14 GiB | 1.61x |
| 1 | 256 | 160 | 1.9294 s | 1.9660 s | 15.14 GiB | 1.61x |
| 16 | 128 | 80 | 1.2943 s | 1.7550 s | 17.91 GiB | 1.34x |
| 16 | 256 | 160 | 2.6051 s | 3.0657 s | 17.91 GiB | 1.34x |
| 64 | 128 | 80 | 3.3419 s | 5.1628 s | 26.79 GiB | 0.69x |
| 64 | 256 | 160 | 6.7493 s | 8.5702 s | 26.79 GiB | 0.69x |

To re-run the checks, go to `Rapid-LLM_diffusion/` and point `MASTER` and `BPAPE` at the same
folder in a checkout of `master` (at `cc5e32c`) and of `dev/bpape`:

```bash
MASTER=/path/to/master/Rapid-LLM_diffusion
BPAPE=/path/to/dev-bpape/Rapid-LLM_diffusion
HW=configs/hardware-config/course_project/a100_80GB_1gpu.yaml
S=configs/model-config/course_project/sweeps/course
MINE=$PWD
OUT=/tmp/p3chk
mkdir -p $OUT

# 1. schedule off gives the same files as master (three models)
for m in Llama3.1-8B_inf_ORIGINAL qwen3_30b_a3b_inf mimo_7b_inf; do
  (cd $MASTER && OUTPUT_DIR=$OUT/master/$m python run_perf.py --hardware_config $HW --model_config configs/model-config/course_project/$m.yaml > /dev/null)
  (cd $MINE && OUTPUT_DIR=$OUT/mine/$m python run_perf.py --hardware_config $HW --model_config configs/model-config/course_project/$m.yaml > /dev/null)
done
diff -r $OUT/master $OUT/mine && echo "check 1 OK"

# 2. the six sweep YAMLs forced to normal decode give the baseline files in output/
for d in $S/*; do n=$(basename $d)
  sed 's/decode_schedule: "block_diffusion"/decode_schedule: "normal"/' $d/model.yaml > $OUT/$n.yaml
  OUTPUT_DIR=$OUT/normal/$n python run_perf.py --hardware_config $HW --model_config $OUT/$n.yaml > /dev/null
  diff -r $OUT/normal/$n output/$n && echo "check 2 OK $n"
done

# 3. the six sweep YAMLs as written give the same time, tokens/s and memory as bd_output/ on dev/bpape
pick() { grep -E "^Inference Time|^Prefill Time|^Decode Time|^Time to First|^Decode Generations|^Aggregate Decode" $1/LLM/LLM_inference_results.txt; cat $1/LLM/memory-summary/memory_capacity_comparison.txt; }
for d in $S/*; do n=$(basename $d)
  OUTPUT_DIR=$OUT/block/$n python run_perf.py --hardware_config $HW --model_config $d/model.yaml > /dev/null
  diff <(pick $OUT/block/$n) <(pick $BPAPE/bd_output/$n) && echo "check 3 OK $n"
done

# 4. unit tests: 36 passed, 2 skipped, same as master
python -m pytest -q
```

Two more numbers that come out of `required.csv`:

- FLOPs at b = 8, R = 4 are 4.93x normal decode. That's 5 calls per token, minus the head on
  the K/V call.
- Block size 1 with R = 1 and no K/V call is one call per token. It gives the normal decode
  time at batch 1 and is within 0.06% of it at batch 16 and 64.

## Things to watch

- `output/` still holds the baseline under block diffusion folder names. Brian generated
  those before anything read the settings. Re-running the README loop on this branch
  overwrites them with block diffusion results. `p3_results/required.csv` has both schedules
  side by side.
- `output/LLM/` and `p3_results/configs/` show up as untracked after any run, because
  `.gitignore` no longer ignores them.
- Block diffusion runs are slower than normal decode runs since every block is run.
  `python p3_experiments.py all` takes about half an hour on my Mac.
- R versus R + 1 is still open with the staff.
- The validation against published numbers is in the slides, not in this repo.

## Running it

From `Rapid-LLM_diffusion/`:

```bash
python -m pip install -r requirements.txt pytest matplotlib

python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml

python p3_experiments.py all
python p3_plots.py
```
