# Evaluating Distillation-Oriented Training for Contrastive Representation Distillation on CIFAR-100

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CRD%20%2B%20DOT-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--100-blue?style=for-the-badge)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

> **Machine Learning Research Project**  
> A controlled study of the accuracy and resource trade-offs of reducing the number of contrastive negatives in a modified **CRD + DOT reproduction**. Two independent training configurations, **K=16384** and **K=4096**, are evaluated over **three paired seeds**, using **ResNet32×4 → ResNet8×4** on CIFAR-100. Includes Colab notebooks, epoch-level checkpoint recovery, verified durable backups, and evaluation utilities.

**Question:** Can fewer negatives preserve student accuracy while reducing GPU memory?  
**Execution:** Six completed 240-epoch runs on recorded Tesla T4 environments.  
**Status:** Accuracy screening passed in all three pairs; the ≥50% allocated-memory reduction target passed in two of three pairs. Resource-measurement consistency remains under investigation.

## Contents

- [Features](#features)
- [Dataset and models](#dataset-and-models)
- [Architecture and design choices](#architecture-and-design-choices)
- [Experimental configuration](#experimental-configuration)
- [Quality evaluation](#quality-evaluation)
- [Resource measurements](#resource-measurements)
- [Quick start](#quick-start)
- [Checkpoint and backup behavior](#checkpoint-and-backup-behavior)
- [Reproducing evaluation](#reproducing-evaluation)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Limitations and next steps](#limitations-and-next-steps)
- [Sources and acknowledgements](#sources-and-acknowledgements)

## Features

- Separate notebooks for K16384 and K4096; change the seed before creating a new run.
- Frozen training source and protocol identities checked before execution.
- Matched initialization and positive-example orders within each seed pair.
- Final-epoch evaluation separated from training; no best-test-checkpoint selection.
- Local epoch checkpoints with hash-verified durable backup generations.
- Explicit start, resume, preflight, evaluation, export, and stale-lock recovery actions.
- No application-imposed 90-minute training cap in the T4 launcher. Colab runtime limits still apply.
- Utilities for verifying locally exported evaluation metadata without loading model weights.

This study changes the contrastive sample count. It does not introduce a new distillation algorithm or claim superiority over the original CRD or DOT papers.

## Dataset and models

| Component | Configuration |
|---|---|
| Dataset | CIFAR-100, 100 classes, RGB images of 32×32 pixels |
| Training set | All 50,000 training images |
| Test set | 10,000 official test images |
| Teacher | ResNet32×4, official pretrained teacher checkpoint |
| Student | ResNet8×4 |
| Evaluation | Explicit test evaluation at epoch 240 |

No student validation split is used in these final full-training experiments. Earlier exploratory pilots are excluded from the published result table. Data and teacher weights are downloaded during setup, rather than committed to this repository.

## Architecture and design choices

```mermaid
flowchart LR
    X[CIFAR-100 training batch] --> T[Frozen teacher]
    X --> S[Trainable student]
    S --> CE[Cross-entropy loss]
    T --> CRD[Contrastive representation loss]
    S --> CRD
    K[K negatives: 16384 or 4096] --> CRD
    CE --> DOT[DOT updates]
    CRD --> DOT
    DOT --> S
    DOT --> CK[Local epoch checkpoint]
    CK --> BK[Verified durable backup]
```

K counts negative samples used by the contrastive objective. Reducing K decreases associated intermediate tensors and work; it does **not** reduce the full memory bank or total GPU memory by a guaranteed factor of four.

The teacher, loss formulation, optimizer recipe, and schedule are held fixed. Checkpoint and notebook utilities support execution; they are not algorithmic contributions.

## Experimental configuration

| Setting | Value |
|---|---|
| Compared K | 16384 and 4096 |
| Seeds | 42, 43, 44 |
| Training | 240 epochs; batch size 64; FP32 |
| Loss | CE + 0.8 × CRD |
| DOT momentum | CE: 0.85; CRD: 0.95 |
| Weight decay | 0.0005 |
| Learning rate | 0.05; multiplied by 0.1 after epochs 150, 180, 210 |
| Recorded GPU | Tesla T4 |
| Upstream commit | `a08d46f10d6102bd6e3f258ca5ac880b020ea259` |
| Protocol | `crd_dot_staticK_full50k_final240_independent_t4_v2` |

Recorded result environments report Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and NumPy 2.4.6. These are historical metadata, not an installation guarantee for another runtime. Setup preserves Colab's installed torch/torchvision pair. A changed environment creates a different experimental cohort and may prevent resuming an old run.

The screening thresholds were a Top-1 loss no larger than **0.5 percentage points** and at least **50% allocated-memory reduction**, applied to each paired seed. This is a descriptive quality screen, not a statistical non-inferiority test.

## Quality evaluation

Final test Top-1 on 10,000 images:

| Seed | K16384 | K4096 | K4096 − K16384, pp |
|---|---:|---:|---:|
| 42 | 75.25% | 75.65% | +0.40 |
| 43 | 75.40% | 75.58% | +0.18 |
| 44 | 75.57% | 75.54% | −0.03 |
| **Mean ± sample SD** | **75.41 ± 0.16%** | **75.59 ± 0.06%** | **Mean +0.18** |

All three pairs pass the predefined quality screen. K4096 does not outperform the baseline in every seed, and this small experiment does not establish statistically significant accuracy superiority.

### Evidence and verification

The tables summarize six locally reviewed result exports. Raw exports, scalar histories, manifests and checkpoint tensors are not included in this source-only release.

The metadata review checked exported config/log hashes, configuration digests, complete epoch sequences, LR schedules, sample counts, paired initialization hashes, and positive-example order hashes. Recorded source identities and software environments match across the six runs. Exported archives do not contain checkpoint tensors, so this review does not independently rerun inference or verify the actual weight files. Use your durable checkpoints for that step.

## Resource measurements

| Seed | Allocated-memory reduction | K4096 training time relative to K16384 |
|---|---:|---|
| 42 | 69.85% | 16.23% slower |
| 43 | 60.01% | 13.66% faster |
| 44 | 34.07% | 15.40% faster |

Allocated memory is the mean of per-epoch peak allocated bytes over the last five epochs. It is not total device memory shown by `nvidia-smi`. Training time sums logged training intervals, rather than setup, download, backup, or complete end-to-end wall time.

The ≥50% memory target passes in **2/3 pairs**. Abrupt allocation changes occur at epoch 193 for K4096-seed42 and around epoch 62 for K16384-seed44. The cause has not been established; fresh-process versus resumed-process measurements should be controlled before generalizing memory savings. Some exported invocation wall-time totals are shorter than recorded training time and cannot represent complete end-to-end cost. Same GPU model does not establish identical physical devices or background load. L4 runs are not pooled with this T4 cohort.

## Quick start

### 1. Choose a notebook

| Notebook | Purpose |
|---|---|
| [RUN_D_K16384_T4.ipynb](RUN_D_K16384_T4.ipynb) | Baseline K16384 |
| [RUN_D_K4096_T4.ipynb](RUN_D_K4096_T4.ipynb) | Reduced negatives K4096 |

Open the selected notebook in Google Colab and request a T4 GPU. Inspect the **actual assigned GPU**; a selected runtime label does not guarantee allocation. Use separate runtimes for parallel runs. Never use two writers for the same K/seed/output directory.

The notebooks contain a compact source bundle and can perform setup without uploading a ZIP. Outputs are cleared and all action switches default to False in this public copy.

### 2. Configure and set up

1. Run **0 — Cấu hình**. Set `SEED` to 42, 43, or 44 before starting a new run. Keep K fixed for that notebook.
2. Set `DO_SETUP=True` in **1 — Mount Drive và setup**, then run it and authorize Drive yourself.
3. Set `DO_CHECK=True` in **2 — Kiểm tra trước khi train**, then run it. Wait for tests and preflight to pass.
4. Set `DO_TRAIN=True` in **3 — Train hoặc resume tới epoch240** and run it.
5. After epoch240, set `DO_FINISH=True` in **4 — Test cuối240 và xuất ZIP**, then run it.

`TRUST_OWN_CHECKPOINTS` defaults to False. Enable it only when resuming or evaluating checkpoints you created and trust, because loading training/RNG state uses pickle. Do not enable the stale-lock section during normal execution.

For independent repeat experiments, change `RUN_NAME` to a new name and verify both output paths before starting. The default `run1` paths intentionally resume existing work instead of silently restarting it.

### 3. Optional local setup

```bash
git clone https://github.com/JustKha05/Evaluating-Distillation-Oriented-Training-for-Contrastive-Representation-Distillation-on-CIFAR-100.git
cd Evaluating-Distillation-Oriented-Training-for-Contrastive-Representation-Distillation-on-CIFAR-100
python -m venv .venv
# Activate the environment, then install a compatible torch/torchvision pair for your hardware.
python -m pip install -r requirements-extra.txt
python -m research.assets setup-upstream
python -m research.assets teacher
```

The T4 production runner expects CUDA and its locked GPU/protocol namespace. CPU synthetic tests validate execution mechanics, not real accuracy. Other hardware requires a separately identified cohort rather than editing a running experiment's locked configuration.

## Checkpoint and backup behavior

Default notebook paths:

```text
Local cache: /content/crd_full240/staticK_t4_v2/D_K{K}_s{SEED}_run1
Drive: /content/drive/MyDrive/crd_full240/staticK_t4_v2/D_K{K}_s{SEED}_run1
```

At an epoch boundary, the runner writes the local checkpoint and copies config, history, and checkpoint files into a verified durable generation. `current.json` points to the current and previous complete generations. Older generations are removed according to this retention policy; it does not retain 240 full weight files.

Training state includes model, optimizer, RNG and loader state. A disconnect can lose work after the last successfully backed-up epoch. `/content` is temporary; successfully persisted Drive backups survive runtime loss. Keep the same K, seed, source identity and compatible environment when resuming.

The `.quality.lock` prevents concurrent writers. Only unlock after confirming the old writer has stopped. If local and durable checkpoints differ, preserve both and choose a new local cache directory; do not delete potentially unsynced state.

## Reproducing evaluation

To recheck your own metadata exports with the Python standard library, first place the six exported folders under the ignored local directory `results/t4_three_seed/D_K{K}_s{seed}/`. Each folder must contain its original `run.json`, `split.json` and nested `D_K{K}/` config, manifest, epochs and test metrics. These files are not distributed in this source-only repository.

```bash
python tools/verify_published_results.py
```

This checks exported hashes, configurations, schedules, split, paired initialization and data-order references. It does not load weights or independently attest to how the original training was executed.

Run CPU execution tests after upstream setup:

```bash
python -m unittest discover -s tests -p test_full_independent_t4.py -v
python -m unittest discover -s tests -p test_t4_unlimited.py -v
```

With complete durable run folders, including checkpoint generations, compare a matched pair:

```bash
python tools/compare_full_independent.py /path/to/D_K16384_s42_run1 /path/to/D_K4096_s42_run1
```

The strict comparison verifies checkpoint files and therefore cannot run against metadata-only exports. Do not substitute dummy checkpoints or bypass integrity checks.

## Project layout

| Path | Responsibility |
|---|---|
| `RUN_D_K*_T4.ipynb` | Two independent Colab entry points |
| `configs/full_independent_*_v2.json` | Frozen shared/T4 protocol settings |
| `experiments.json` | Frozen objective configuration referenced by model construction |
| `research/` | Frozen model/runtime/config helpers; all modules retained to preserve research code hash |
| `tools/full_independent*.py` | Training, verified generations, final evaluation, reporting |
| `tools/run_full_t4_unlimited.py` | Operational wall-budget override, preserving cohort identity |
| `tools/full240_core.py`, `tools/check_quality_core.py` | Full training pool and contrastive sampling |
| `tools/check_crd_budget.py`, `tools/cloud_resume.py`, `tools/diagnose_buffer_utility_v2.py` | Shared construction, copying and budget helpers retained for compatibility |
| `tests/` | T4 and unlimited-launcher execution tests |
| `docs/FULL_INDEPENDENT_PROTOCOL.md` | Frozen protocol document included in source identity |
| `THIRD_PARTY_LICENSES/` | Upstream license notice |

The L4 configuration remains because shared code and identity checks reference it; this release's notebooks and reported six-run cohort use T4. Raw result exports, historical exploration scripts, datasets, checkpoints, old notebooks and standalone ZIP bundles are excluded. Some compatibility modules expose older functionality; the supported entry points here are the two T4 notebooks and launcher above.

## Troubleshooting

| Symptom | Action |
|---|---|
| GPU mismatch: Tesla T4 expected | Verify actual GPU allocation; reconnect to the appropriate runtime. Do not relabel another GPU as T4. |
| Run already exists | Resume it or choose a new run name for an independent experiment. |
| `.quality.lock` exists | Confirm no old writer remains before explicit unlock. |
| Local checkpoint differs from Drive | Preserve local state and use a new local cache root. |
| Missing `/content` project after reconnect | Rerun configuration and setup, then resume from Drive. |
| Frozen source/environment mismatch | Restore the matching source/runtime or create a separate cohort; do not bypass checks. |
| Evaluation blocked before epoch240 | Complete training before running final test. |
| Checkpoint trust required | Enable trust only for your own verified checkpoints. |

## Limitations and next steps

- One dataset, one teacher–student pair and three seeds limit generalization.
- This is an independent modified reproduction, not a claim of exact paper-result reproduction.
- Reducing negatives is an existing experimental direction, not a novel algorithm by itself.
- Memory reductions and speedups are not uniform across runs.
- Checkpoint tensor files are intentionally not published here.

Next priority: a short controlled resource measurement comparing fresh and resumed execution. Preserve these six completed results and resolve the measurement discrepancy before claiming a universal memory saving or launching a broader training matrix.

## Sources and acknowledgements

- [CRD official repository](https://github.com/HobbitLong/RepDistiller): Contrastive Representation Distillation.
- [DOT paper, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhao_DOT_A_Distillation-Oriented_Trainer_ICCV_2023_paper.html).
- [mdistiller upstream](https://github.com/megvii-research/mdistiller), pinned to the commit listed above. Setup downloads this checkout; it is not vendored in the public repository.
- [CIFAR-100 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).

Upstream code retains its MIT license; see [the included notice](THIRD_PARTY_LICENSES/mdistiller-MIT.txt). Third-party data and weights retain their respective terms. No new license for original project additions is assigned by this README.

**Author:** Nguyen Hoang Kha · [GitHub](https://github.com/JustKha05)
