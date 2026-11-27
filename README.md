# ECE201C-final-project

# Overview

All slides must be uploaded and code submitted by 11/30 11.59pm.

No more than 10 content slides. 12+3 minutes talk. 2-3 slides to explain the concept + 3-4 slides to explain your modeling changes to RapidLLM and assumptions +3-4 slides of results including some ablations/comparisons

# Available topics

* Disagg. Prefill/Decode
* Sparse Attn
* Diffusion LLMs
* Speculative decode

# Sign-up sheet

[Final Projects Tab on Google Sheet](https://docs.google.com/spreadsheets/d/1wG_WbBTEJxfD_7qE0ObQVelORKuatkF79mFFlniXT8Y/edit?gid=676675714#gid=676675714)


# RapidLLM 

* paper
    * https://arxiv.org/abs/2512.19606

* code
    * https://github.com/nanocad-lab/Rapid-LLM (`course` branch!)
    * `git clone https://github.com/gkarfakis19/Rapid-LLM.git`
    * don't forget to `git co course` to use the course branch.

# Selected Project

Project #3: Diffusion LLMs

## Suggested papers to review

* [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)
* [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573)


# Project Notes

## README files to read in the `Rapid-LLM_diffusion/` directory, `course` branch...

* `COURSE_README.md`
* `PROJECTS.md`
* `README.md`


## Validation

_With added feature(s) off, every number must stay exactly the same_

([Piazza post](https://piazza.com/class/mucbnekjhs71nn/post/49)) - the use of regress.py has been canceled.  It's
unclear how this standard will be enforced.

For the diffusion project #3:

Neutral setting to reproduce baseline:

* block size=1, one round


## Required run parameters for submission

_From `PROJECTS.md` (also in `ECE201C_RAPID_LLM_Projects.pdf`)_

**Project 3: Block diﬀusion LLM**

A block diﬀusion LLM writes its output in blocks of b tokens. Each block starts as b unknown positions and is refined over R model calls; every call processes all b positions at once and reads the KV cache of all earlier text.  When the block is done it joins the context, and the next block starts. So a decode call handles b tokens instead of one: the weights and KV cache are read once per call, but the compute grows with b. Model this and compare with normal decode (one token per call). Report total time, number of model calls and peak memory.

Evaluate: `configs/model-config/course_project/Llama3.1-8B_inf.yaml` , batch 1, 16 and 64, prompt 512, output 128 and 256, b = 8, R = 4. 

### params to set in `Llama3.1-8B_info.yaml`
#### batch
`global_batch_size`

### prompt
`seq_len=$PROMPT_LENGTH + decode_len`

Example: for `output=128`, `seq_len=640`

### output
`model_param.decode_len`

### b
`inference_param.block_size`

### R
`inference_param.refine_rounds`


## YAML Configuration Files

Use `configs/model-config/course_project/Llama3.1-8B_inf.yaml`

This file has been backed up to `Llama3.1-8B_inf_ORIGINAL.yaml`

### pre-modification sweep
`configs/model-config/course_project/sweeps/course/$CONFIG_DIR/model.yaml`

Run a sweep over all of these yaml files:

### Running the hyperparam sweep:

```bash
for m in configs/model-config/course_project/sweeps/course/*; do OUTPUT_DIR="output/`echo $m | awk -F/ '{print $NF}'`" python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config ${m}/model.yaml;done
```

### small change to run_perf.py to support variable output directories

```diff
(.venv) user@host Rapid-LLM_diffusion % git diff run_perf.py 
diff --git a/Rapid-LLM_diffusion/run_perf.py b/Rapid-LLM_diffusion/run_perf.py
index e70888e..7af8b6d 100755
--- a/Rapid-LLM_diffusion/run_perf.py
+++ b/Rapid-LLM_diffusion/run_perf.py
@@ -341,7 +341,8 @@ if __name__ == "__main__":
     # Load configurations
     config_hardware_path = args.hardware_config
     config_model_path = args.model_config
-    output_dir = DEFAULT_OUTPUT_DIR
+
+    output_dir = DEFAULT_OUTPUT_DIR if not 'OUTPUT_DIR' in os.environ else os.environ['OUTPUT_DIR']
 
     # Read mode from the model configuration file
     mode = get_mode_from_config(config_model_path)
```


## Files to edit


### From slide deck:
| Edit in<br>Proj. | Part | Files |
|---|---|---|
| | Inputs | config.py (parse and check), configs/model-config/, configs/hardware-config/ |
| X | Operator shapes | llm_util.py (every GEMM shape, prefill and decode) |
| X | Operator timing | inference_timing.py, train_timing.py (per-op tables); base_timing.py, extended_timing.py, tile.py (GEMMs) |
| | Graph builder | program/build.py, program/ir.py; simulate_inference_graph.py (the decode loop) |
| X | Memory | memory_estimation.py, ~~program/memory_sim.py~~ (this file doesn't exist) |
| | Backend | llm_execution.py (dispatch), program/analytic_sim.py (analytical) |

### From `COURSE_README.md`:

A block-diffusion model produces its output in blocks of b tokens, refining each block over R
rounds, and every call works on all b positions of the block at once. Model this and compare with
normal decode: total time, number of model calls and peak memory.

- H2 `query_tokens`, from `build_decode_graph` down to `autoregressive_decoder_gemm` (llm_util.py),
  and `output_seq_len` in `_build_decode_transformer_results`.
- The decode loop: `build_decode_graph`, `_generate_sample_points` and `_integrate_decode_samples`
  (simulate_inference_graph.py).
- `project_param` (H1) may be useful.

## Hooks

Configured in the model YAML file `configs/model-config/course_project/Llama3.1-8B_inf.yaml`
Documented in `COURSE_README.md`

```
H2 query_tokens (Projects 3 and 4): new tokens per decode call. It is passed from build_decode_graph down the decode path to autoregressive_decoder_gemm, and appears at the decode-memory call in calc_time. The shapes still use a literal 1, so any other value raises NotImplementedError. Deciding what changes when it is not 1 is your job.
```



# Modification documentation

(make notes here about what's been modified as recall when we record the presentation and create slides)

...

# Pre-modification baseline

From the `Rapid-LLM_diffusion` directory:
 
```
for m in configs/model-config/course_project/sweeps/course/*; do OUTPUT_DIR="output/`echo $m | awk -F/ '{print $NF}'`" python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config ${m}/model.yaml;done
```

```
for m in configs/model-config/course_project/sweeps/course/*; do OUTPUT_DIR="bd_output/`echo $m | awk -F/ '{print $NF}'`" python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config ${m}/model.yaml;done
```

