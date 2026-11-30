# Evaluating CRD + DOT on CIFAR-100

A three-seed study of accuracy and resource trade-offs when reducing contrastive negatives from **K=16384** to **K=4096** in an independent modified CRD + DOT reproduction.

This repository presents selected core source for inspection, rather than a standalone runnable distribution. Notebooks, tests, setup utilities, protocol documents, datasets and checkpoints are omitted. Retained source references the original research environment; historical identity checks cannot run against this reduced snapshot.

### Features

- Paired comparison with matched initialization and positive-example orders per seed.
- CRD objective with DOT optimization and K-dependent contrastive sampling.
- Core training, final evaluation, checkpoint and verified-backup implementations.
- Source inspection only; no new algorithm or paper-superiority claim.

### Dataset and models

| Component | Configuration |
|---|---|
| Dataset | CIFAR-100: 100 classes, 32 x 32 RGB images |
| Train / test | 50,000 / 10,000 images |
| Teacher | ResNet32x4, official pretrained checkpoint |
| Student | ResNet8x4 |
| Evaluation | Final epoch 240; no best-test-checkpoint selection |

## Experimental configuration

| Setting | Value |
|---|---|
| Negatives K | 16384 vs. 4096 |
| Seeds | 42, 43, 44; six completed runs |
| GPU | Recorded Tesla T4 environments |
| Training | 240 epochs; batch size 64; FP32 |
| Loss | CE + 0.8 x CRD |
| DOT momentum | CE: 0.85; CRD: 0.95 |
| Weight decay | 0.0005 |
| Learning rate | 0.05; multiplied by 0.1 after epochs 150, 180 and 210 |

Teacher, student, objective and schedule are held fixed. K counts negative samples, not dataset images or memory-bank entries. Reducing K fourfold does not imply fourfold total GPU-memory savings.

## Quality evaluation

Final test Top-1 accuracy on 10,000 images:

| Seed | K16384 | K4096 | Difference, pp |
|---|---:|---:|---:|
| 42 | 75.25% | 75.65% | +0.40 |
| 43 | 75.40% | 75.58% | +0.18 |
| 44 | 75.57% | 75.54% | -0.03 |
| **Mean +/- sample SD** | **75.41 +/- 0.16%** | **75.59 +/- 0.06%** | **Mean +0.18** |

All three pairs meet the predefined quality screen: no more than 0.5 percentage-point Top-1 loss. This is descriptive evidence of quality preservation, not statistical non-inferiority or significant accuracy superiority. Results summarize locally reviewed exports; raw logs and weight tensors are not published here.

## Resource measurements

| Seed | Allocated-memory reduction | K4096 training time vs. K16384 |
|---|---:|---|
| 42 | 69.85% | 16.23% slower |
| 43 | 60.01% | 13.66% faster |
| 44 | 34.07% | 15.40% faster |

Memory is the mean per-epoch peak allocated memory over the last five epochs, not total device memory. Time sums logged training intervals, excluding complete setup and backup costs.

The target of at least 50% memory reduction passes in **2/3 pairs**. Abrupt allocation changes in two runs require controlled fresh-process versus resume measurements; their cause is unresolved. Speedups are not uniform, and a shared GPU model does not establish identical physical devices or background load. These results do not demonstrate superiority over the original papers.

Based on [CRD](https://github.com/HobbitLong/RepDistiller) and [DOT / mdistiller](https://github.com/megvii-research/mdistiller), upstream commit `a08d46f10d6102bd6e3f258ca5ac880b020ea259`. The upstream [MIT notice](THIRD_PARTY_LICENSES/mdistiller-MIT.txt) is retained.
