# Changes From SPIRAL

This repository is derived from the public [SPIRAL](https://github.com/spiral-rl/spiral) codebase, but it is published as a fresh repository so that the Stratagem-specific work is easier to identify.

## Main Stratagem-Specific Code

- [`train_spiral.py`](train_spiral.py)
  Learner-side TAM arguments, TAM data flow, and TAM-modulated return computation.

- [`spiral/tam/`](spiral/tam)
  TAM manager, scorers, and trajectory reconstruction helpers.

- [`run.sh`](run.sh)
  The main Qwen3-4B training recipe used in this project.

## Upstream Components Retained

- [`spiral/`](spiral)
  Core self-play framework and environment wrappers, with local TAM-related modifications layered on top.

- [`oat/`](oat)
  Full vendored Oat framework used by this project.

- [`evals/`](evals)
  Evaluation code retained for public reproducibility, with Slurm-specific wrappers simplified for release.
