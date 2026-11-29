# Evaluation Runs

The project says to evaluate `configs/model-config/course_project/Llama3.1-8B_inf.yaml` with parameters:
batch 1, 16 and 64, prompt 512, output 128 and 256, b = 8, R = 4.

A baseline run for AR was performed with the non-diffusion params (batch and prompt size) prior to 
commencing work on the block diffusion implementation.

# Code modifications

## config.py

`config.py` mwas modified to read the `inference_param` block in the YAML configuration file.

Discrete configuration files were built to accommodate the cartesian product of the required sweep options (six configurations).

The provided base config file is in `configs/model-config/course_project/Llama3.1-8B_inf.yaml`

The sweep configuration files are in `model.yaml` files in the following directories under `configs/model-config/course_project/sweeps/course`:
```
B1_P512_O128_b8_R4_block_diffusion
B1_P512_O256_b8_R4_block_diffusion
B16_P512_O128_b8_R4_block_diffusion
B16_P512_O256_b8_R4_block_diffusion
B64_P512_O128_b8_R4_block_diffusion
B64_P512_O256_b8_R4_block_diffusion
```


## inference_timing.py

* pull block diffusion configuration settings
* update all of the tokens per decode call to use the number of configured query tokens
* do not run the output head calculating softmax for the final K/V calculation run for diffusion


## llm_util.py


## memory_estimate.py

## train_timing.py

## run_perf.py




# Case Studies

run BD with increasingly high block sizes and evaluate perplexity as the number of refinement rounds are varied.  Consider using 