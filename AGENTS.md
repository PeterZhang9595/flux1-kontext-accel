# AGENTS.md — Guidelines for AI Coding Agents & Contributors

This repository (`flux1-kontext-accel`) is a 4-member collaborative framework (`zyy`, `lzx`, `slh`, `ljw`) for accelerating `black-forest-labs/FLUX.1-Kontext-dev` (12B) image editing inference based on `diffusers.FluxKontextPipeline`.

Follow the rules below strictly whenever assisting with algorithm development in this repository.

> **Mandatory First Step — Read `docs/` Before Writing Any Code**:
> Before designing, modifying, or running anything in this repository, read the relevant documentation under `docs/`:
> - [`docs/COLLABORATION.md`](docs/COLLABORATION.md): Git branch rules, file isolation boundaries, and merge workflow.
> - [`docs/DESIGN.md`](docs/DESIGN.md): `KontextEngine` 4-stage pipeline architecture and `BaseAdapter` hook contracts.
> - [`docs/PROFILING_AND_CONSTRAINTS.md`](docs/PROFILING_AND_CONSTRAINTS.md): L1/L2/L3 profiling rules, fair benchmarking red lines, and custom timing hooks.
> - [`docs/EVAL_METRICS.md`](docs/EVAL_METRICS.md): Locked evaluation backbones (`CLIP ViT-L/14`, `DINOv2 ViT-B/14`, `LPIPS-alex`) and metrics definitions.
> - [`docs/EXPERIMENT_LOGGING.md`](docs/EXPERIMENT_LOGGING.md): Shared 4090 host one-page experiment logging workflow and `--tag` naming convention.
> - [`docs/SETUP_AND_DOWNLOAD.md`](docs/SETUP_AND_DOWNLOAD.md): Environment setup (`requirements.txt`), HF mirror download for models & benchmarks, local path env vars (`FLUX_KONTEXT_MODEL_PATH`, `CLIP_MODEL_PATH`, `DINOV2_MODEL_PATH`), and end-to-end smoketest verification.

---

## 1. Current Project Status (Shared Benchmarks & Evaluation Implemented)

- **Shared Infrastructure Ready**: `benchmarks/`, `src/eval/`, and `scripts/` are **implemented and ready to use** (including three-tier `smoketest` / `subset` / `full` manifests, L1/L2/L3 profiling, offline evaluation, and summary/grid scripts; see `README.md`).
- **Do NOT modify shared evaluation or benchmark pipelines**: Unless the repository maintainer explicitly asks to update the shared benchmark/evaluation modules, **do not** modify files under `benchmarks/`, `src/eval/`, or `scripts/`. Focus strictly on implementing and verifying the member's acceleration algorithm.

---

## 2. Branch Rule & Strict File Modification Boundaries

To guarantee **Baseline stability**, **evaluation fairness**, and **zero Git merge conflicts** across all 4 members:

1. **Work on a personal Git branch**: Never develop directly on `main`. Confirm you are on the member's branch (e.g., `feat/zyy`, `feat/lzx`, `feat/slh`, `feat/ljw`). If the current member ID (`zyy` | `lzx` | `slh` | `ljw`) is unclear, ask the user first.
2. **ONLY modify the current member's isolated workspace**:
   - **Algorithm code**: `src/methods/<member_id>/` (`adapter.py`, `core.py`, plus any additional `.py` modules inside `src/methods/<member_id>/`).
   - **Configuration**: `configs/methods/<member_id>.yaml` (inherits from `../baseline.yaml` via `_base_`).
3. **DO NOT modify any shared or peer files** (treat all of the following as **READ-ONLY**):
   - `configs/baseline.yaml` and `configs/baseline_config_panel.html` (locked team-wide baseline benchmark standard).
   - `src/config.py`, `src/engine/*`, `src/methods/base.py`, `src/methods/baseline/*` (shared inference engine, profiler, and baseline implementation).
   - `benchmarks/*`, `src/eval/*`, `scripts/*` (reserved for unified benchmark & evaluation scripts).
   - Other members' directories (`src/methods/<other_id>/` and `configs/methods/<other_id>.yaml`).

> If a proposed algorithm genuinely cannot be expressed through `BaseAdapter` hooks without a change to `src/engine/`, **do not edit `src/engine/` silently**—explain the exact limitation to the user so the team can coordinate a unified update on `main`.

---

## 3. How to Integrate an Acceleration Method

Read [`docs/DESIGN.md`](docs/DESIGN.md) and [`src/methods/base.py`](src/methods/base.py) before writing code. Key conventions:

- **Dynamic Discovery (No Registry Edits)**: Setting `method.name: "<member_id>"` in `configs/methods/<member_id>.yaml` automatically loads `Adapter` from `src/methods/<member_id>/adapter.py` via `importlib`. Never add central imports to `src/methods/__init__.py` or `src/__init__.py`.
- **Choose the Minimal `BaseAdapter` Hook(s) Needed**:
  - `setup(self, pipe, cfg)`: One-time component replacement or patching right after `FluxKontextPipeline` loads (e.g., `pipe.transformer.set_attn_processor(...)`, block forward hooks/wrappers, `pipe.scheduler = ...`, custom quantization).
  - `before_sample(self, pipe, sample_meta)`: **Mandatory for stateful methods.** Reset all per-image caches, step counters, and token masks here (and keep `super().before_sample(...)`) so consecutive `engine.generate(...)` calls never leak state across images.
  - `prepare_timesteps(self, pipe, image_seq_len, num_inference_steps, device)`: Optional custom timestep/sigma schedule override.
  - `denoise_step(self, step_idx, timestep, ctx)`: Optional single-step (`x_t -> x_{t-1}`) override using `DenoiseContext`.
  - `denoise_loop(self, ctx)`: Optional full denoising loop override (e.g., dynamic token pruning/slicing per step) while keeping standard prompt encoding, condition VAE encoding, VAE decoding, deterministic seeding, and `StageProfiler` timing intact.
  - `after_sample(self, pipe, sample_meta) -> dict`: Return custom per-sample telemetry (e.g., `{"skipped_steps": 12, "token_keep_ratio": 0.58}`).
  - `teardown(self, pipe)`: Restore patched modules/processors cleanly.
- **Custom Hyperparameters**: Place algorithm-specific knobs under `method.params` in `configs/methods/<member_id>.yaml` and read them via `self.params` inside `Adapter`.
- **Keep `torch.compile` Disabled**: Do **not** enable `transformer.compile.enabled: true` in `configs/methods/<member_id>.yaml`. `kontext_bench` uses multiple aspect-ratio resolution buckets (which trigger repeated recompilations after `1024×1024` warmup), and `torch.compile` is an orthogonal compiler optimization that would confound fair algorithm-to-algorithm speedup comparisons.

---

## 4. Local Verification During Algorithm Development

Verify changes with the smoketest scripts (e.g., `python scripts/run_smoketest_infer.py --config configs/methods/<member_id>.yaml --tag dev` and `python scripts/run_smoketest_eval.py --method <member_id> --dataset all`), or run a quick two-sample check with `KontextEngine` directly (do **not** commit temporary test scripts, input images, or `outputs/` artifacts):

```python
from src.engine import KontextEngine

engine = KontextEngine.from_config("configs/methods/<member_id>.yaml")
engine.warmup(num_runs=2)

# Run at least two consecutive samples to verify `before_sample` state reset
res_0 = engine.generate(image="test_a.jpg", prompt="Add snow on the roof", sample_idx=0)
res_1 = engine.generate(image="test_b.jpg", prompt="Change the shirt to blue", sample_idx=1)
print(res_0.timings_ms, res_0.peak_vram_gb, res_0.method_metrics)
```

Before finishing or committing, run `git status` to verify that **only** `src/methods/<member_id>/` and `configs/methods/<member_id>.yaml` were modified.
