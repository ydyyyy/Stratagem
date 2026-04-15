# Stratagem

Stratagem is our research codebase for learning stronger and more transferable reasoning through self-play on zero-sum text games. The repository is built on top of the SPIRAL training framework, but its main focus is **our own method**: **Trajectory Advantage Modulation (TAM)** and the training workflow developed around it.

This release is intentionally kept compact. It preserves the training and evaluation code that is directly useful for reproduction, while removing private notes, intermediate analysis scripts, temporary debugging utilities, and cluster-specific job wrappers.

## Overview

Stratagem keeps the SPIRAL-style actor-learner self-play pipeline, then adds trajectory-level signals that can modulate learning according to the quality of the reasoning trajectory. In practical terms, the codebase supports two modes under a unified training pipeline:

- **SPIRAL reproduction mode**
  Run the original self-play training logic without TAM.
- **Stratagem mode**
  Enable TAM and optionally add a trajectory bonus term during training.

This means the same repository can be used both to reproduce the SPIRAL-style baseline and to run our extended method.

## What This Release Contains

- `train_spiral.py`
  Main self-play training entrypoint.
- `spiral/`
  Game environments, agents, templates, utilities, metrics, and TAM implementation.
- `oat/`
  Full vendored Oat framework used by this project.
- `evals/`
  Game and benchmark evaluation code.
- `run.sh`
  Main training recipe used in this project.

## What This Release Excludes

- Private notes and idea documents.
- Internal debug scripts and paper-writing utilities.
- Temporary sample extraction scripts and coverage statistics.
- Cluster-specific Slurm directives and hard-coded machine paths.


## Installation

```bash
conda create -y -n stratagem python=3.10
conda activate stratagem

# 1. First, install PyTorch matching your CUDA version (e.g., CUDA 12.x)
# pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

# 2. Install all standard Python dependencies
pip install -r requirements.txt

# 3. Install the locally modified oat framework
pip install -e oat

# 4. Install the main Stratagem package in editable mode
pip install -e .

```

Optional runtime secrets can be managed with environment variables. A template is provided in [`.env.example`](.env.example).

### Important Note About `oat`

Do **not** install upstream `oat-llm` for this repository. Stratagem vendors a **locally modified** `oat/` tree, and the training code depends on those changes.

The current `oat/` changes relative to the original SPIRAL workspace are:

- `oat/oat/learners/base.py`
  Added `self.sync_params_to_actors()` immediately after resume loading so actors and vLLM use resumed weights before the first rollout.
- `oat/oat/types.py`
  Extended `TransitionData` with `tam_phi`, `tam_psi`, and `long_history`.
- `oat/oat/utils/data.py`
  Threaded `tam_phi` and `tam_psi` through `TransitionDataset` and its batch collation path.

## Training


### Main Stratagem Entry

```bash
export PRETRAIN=Qwen/Qwen3-4B-Base
export WANDB_API_KEY=...
export OPENROUTER_API_KEY=...

bash run.sh
```

This is the main training script we actually used in this project.

## How To Interpret The Key Training Switches

### 1. `--tam_enable`: baseline vs. our method

- If `--tam_enable` is present, the run is in **Stratagem mode** and TAM is enabled.
- If `--tam_enable` is removed, the same pipeline becomes a **SPIRAL reproduction run** without our method.

This is the most important switch for separating baseline reproduction from our method.

### 2. `--env_ids`: single-game vs. multi-game training

`--env_ids` determines whether the model is trained on a single game or on multiple games jointly.

Examples:

- `--env_ids SimpleNegotiation-v1`
  Single-game training.
- `--env_ids TicTacToe-v0 KuhnPoker-v1 SimpleNegotiation-v1`
  Three-game joint training.

So in our setup, changing `--env_ids` is the direct way to switch between **single-game** and **multi-game** training regimes.

### 3. `--tam_beta`: whether bonus is active

`--tam_beta` controls whether the additional TAM bonus term is added.

- `--tam_beta 0`
  TAM may still be enabled, but **no bonus term is added**.
- `--tam_beta > 0`
  The **bonus term is active**.

This makes it possible to distinguish:

- TAM as a structural training mechanism
- TAM with an explicit bonus term

### 4. `--tam_scoring_backend`

This selects the backend used for TAM scoring.

In the current public training script, the default is:

```bash
TAM_SCORING_BACKEND=openai
```

### 5. `TAM_SAMPLE_RATE`

This controls how many eligible trajectories are scored by TAM.

In the current public training script, the default is:

```bash
TAM_SAMPLE_RATE=1
```

which means TAM scoring is applied to all eligible trajectories.

## Practical Mode Summary

You can think about the training settings in the following way:

- **No `--tam_enable`**
  Reproduce the original SPIRAL-style training flow.
- **`--tam_enable` + `--tam_beta 0`**
  Enable our TAM framework without adding the bonus term.
- **`--tam_enable` + `--tam_beta > 0`**
  Enable the full Stratagem setting with bonus.

## Current Public Script Configuration

The current public `run.sh` is configured as a **single-game SimpleNegotiation recipe**:

```bash
--env_ids SimpleNegotiation-v1
--tam_enable
--tam_scoring_backend openai
--tam_sample_rate 1
--tam_beta 0
```

This means that the public script, as currently written, enables TAM but does **not** add the bonus term.

If you want to switch to a three-game joint-training setup, replace the environment section with:

```bash
--env_ids TicTacToe-v0 KuhnPoker-v1 SimpleNegotiation-v1
--use_llm_obs_wrappers False True True
```

## Runtime Notes

- `WANDB_API_KEY` is optional. If it is unset, the script simply skips `wandb login`.
- `OPENROUTER_API_KEY` is needed when TAM scoring uses the OpenRouter-backed scorer.
- `PRETRAIN` can be either a local model path or a Hugging Face model ID.

## Evaluation

### Game evaluation

```bash
bash evals/game/eval_sbatch.sh /path/to/model
```

### Benchmark evaluation

```bash
bash evals/benchmarks/eval_sbatch.sh /path/to/model
```

The filenames keep the old `eval_sbatch.sh` naming for continuity, but the Slurm-specific content has been removed from this public release.

## Relation To SPIRAL

This project is based on the public [SPIRAL](https://github.com/spiral-rl/spiral) repository, but this repository is organized to foreground the Stratagem work rather than the upstream history.

The public history is intentionally reset so that readers can identify our contribution more directly. In this release, the emphasis is on:

- our TAM-based training changes,
- our modified Qwen3 training workflow,
- and the exact code path used for Stratagem experiments.

A file-level summary is provided in [CHANGES_FROM_SPIRAL.md](CHANGES_FROM_SPIRAL.md).

## License

See [LICENSE](LICENSE). Upstream code retained in this repository also keeps its original license files and source headers where applicable.
