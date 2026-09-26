# Meta-TTL

Meta-TTL is a meta-learning framework learning self-improvement policies for effective test-time learning.

We instantiate test-time learning as a process in which a meta-agent reads an
actor's previous attempt and writes guidance for the next attempt. The actor is
reset between episodes and the guidance is the information carried across the
session.

The repository includes a reflective meta-training outer loop that learns a meta-prompt across tasks. 
In each meta-iteration, the framework:

1. samples a proposal task and runs a complete TTL session;
2. separates task-specific facts from general adaptation failures;
3. proposes an updated meta-strategy;
4. evaluates the current and proposed strategies on the same validation tasks;
5. compares them using Balanced-Improvement Score (BIS) and retains the winning candidate.

## Repository layout

```text
meta_learner/     outer-loop optimizer, reflection, sampling, adapter contract
metattl_core/     shared agents, environments, and multiprocessing runners
jericho_agent/    Jericho evaluation and prompt scaffolding
jericho_meta/     Jericho outer-loop adapter, dataset, and training entry point
tau2_agent/       tau2 evaluation and environment integration
tau2_meta/        tau2 outer-loop adapter, dataset, and training entry point
webarena/         WebArena-Lite runner, evaluator, configs, and prompt scaffolding
webarena_meta/    WebArena outer-loop adapter, dataset, and training entry point
```

Generated trajectories, checkpoints, logs, model outputs, and experiment
results are written under `outputs/` and are intentionally excluded from Git.

## Installation

Python 3.10 or newer is required. Install Meta-TTL and all benchmark dependencies with:

```bash
pip install -e .
```

Copy `.env.example` to `.env` or export the same variables in your shell. API
keys are never stored in source files.

## Train a meta-prompt

Jericho:

```bash
python -m jericho_meta.train \
  --meta_model openai/gpt-5 \
  --actor_model google/gemini-3-flash-preview \
  --games detective zork1 temple \
  --n_train 1 --n_val 1 --val_repeat 3 \
  --iterations 10
```

tau2:

```bash
python -m tau2_meta.train \
  --meta_model openai/gpt-5 \
  --actor_model google/gemini-3-flash-preview \
  --iterations 10
```

WebArena-Lite:

```bash
python -m webarena_meta.train \
  --meta_model google/gemini-3-flash-preview \
  --actor_model google/gemini-3-flash-preview \
  --iterations 10
```

Every run is resumable. Its main artifacts are:

```text
meta_state.json       optimizer state and score history
best_prompt.txt       current best strategy section
iterations.jsonl      iteration summaries
val_scores.csv        paired validation scores
prompts/              proposed and accepted strategies
reflection/           two-stage reflection records
```

Create a file named `stop` in a run directory to stop cleanly after the current
iteration.

## Evaluate a learned strategy

The `best_prompt.txt` file contains only the learned strategy section. Each
evaluation entry point wraps it with the benchmark's fixed input/output
contract.

```bash
python -m jericho_agent.evaluate \
  --meta_model openai/gpt-5 \
  --actor_model google/gemini-3-flash-preview \
  --strategy_file outputs/train/jericho/best_prompt.txt

python -m tau2_agent.evaluate \
  --meta_model openai/gpt-5 \
  --actor_model google/gemini-3-flash-preview \
  --strategy_file outputs/train/tau2/best_prompt.txt

python -m webarena.evaluate_webarena \
  --meta_model google/gemini-3-flash-preview \
  --actor_model google/gemini-3-flash-preview \
  --strategy_file outputs/train/webarena/best_prompt.txt \
  --split id
```

Omit `--strategy_file` to evaluate the empty seed strategy.

## Benchmark setup

### Jericho

Game files are not distributed with this repository. Place legally obtained
files such as `detective.z5`, `zork1.z5`, and `temple.z5` in one directory and
set `JERICHO_ROM_DIR` to that directory.

### tau2

Ensure the benchmark's datasets and tool backends are available in the
environment. The repository uses tau2's official split metadata and keeps
telecom held out as the default OOD domain.

### WebArena-Lite

WebArena requires separately hosted benchmark websites and Playwright browser
binaries. Set `SHOPPING`, `SHOPPING_ADMIN`, `REDDIT`, `GITLAB`, and `MAP` to the
corresponding site URLs. Set `WA_FULL_RESET` if training should reset the sites
between validation sweeps.

The checked-in `webarena/config_files_lite/` directory contains task configs,
not website data or credentials.

## License

Meta-TTL is released under the MIT License. See `LICENSE`.
