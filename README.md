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

_note: this information from Lecture 14@23:22, Slide 28_

## With added feature(s) off, every number must stay exactly the same

1. Before starting, run `python course/regress.py record`
2. After every edit, `python course/regress.py check` - fails on any changed byte
3. If the feature is on, in a 'neutral' setting, must match the baseline exactly

For the diffusion project #3:

Neutral setting to reproduce baseline:

* block size=1, one round
