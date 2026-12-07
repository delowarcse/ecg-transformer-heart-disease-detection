# ECG Transformer for Heart Disease Detection

[![ci](https://github.com/delowarcse/ecg-transformer-heart-disease-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/delowarcse/ecg-transformer-heart-disease-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A deep-learning model that reads a 10-second, 12-lead ECG and detects five groups of heart
conditions: **normal**, **myocardial infarction (MI)**, **ST/T changes**, **conduction
disturbances** and **hypertrophy**. It is trained and tested on **PTB-XL**, the largest public
clinical 12-lead ECG dataset (21,799 ECGs from 18,869 patients, labelled by cardiologists).

The project compares three models, each trained with **1%, 10% and 100%** of the labels:

1. a **1D ResNet**, the standard convolutional baseline for ECGs;
2. an **ECG Transformer** trained from scratch;
3. the same Transformer **pre-trained self-supervised** as a masked autoencoder on unlabelled
   ECGs, then fine-tuned.

Labelled medical data is expensive because a cardiologist has to read every ECG. The question is
how much self-supervised pre-training on *unlabelled* ECGs reduces the need for labels.

## Results

_The full study (`scripts/run_experiments.sh`) is running on CPU; measured results, the
label-efficiency chart and confidence intervals will be added here when it completes. No numbers
are shown until they have been measured._

## How it works

```mermaid
flowchart LR
    A[12-lead ECG<br/>10 s, 100 Hz] --> B[40 patches<br/>0.25 s x 12 leads]
    B --> C[Linear patch embedding<br/>+ position]
    C --> D[Transformer encoder<br/>6 layers, 128-d]
    D --> E[CLS + mean pool]
    E --> F[5 sigmoid outputs<br/>NORM MI STTC CD HYP]

    subgraph PT["Pre-training, no labels"]
      P1[Hide 60% of patches] --> P2[Encoder sees the rest]
      P2 --> P3[Small decoder rebuilds<br/>the hidden waveform]
    end
    P3 -. initialises .-> D
```

**ECG Transformer.** The signal is cut into 0.25 s patches. Each patch covers all 12 leads and
becomes one token, so a recording is 40 tokens: short enough for a CPU, long enough to resolve
individual beats. A learned [CLS] token and positional embeddings feed a 6-layer pre-norm
Transformer encoder (1.2M parameters).

**Masked-autoencoder pre-training** (adapted from He et al., 2022). A random 60% of patches is
hidden. The encoder sees only the visible 40%, and a small decoder must reconstruct the hidden
waveforms, each patch normalised so the model learns shape rather than amplitude. Filling in a
missing piece of an ECG requires knowing what ECGs look like: rhythm, the P-QRS-T sequence and how
the leads relate. No diagnosis label is used. The decoder is then discarded and the encoder
starts supervised fine-tuning.

**1D ResNet baseline.** Four stages of residual convolution blocks (kernel 7) with global average
and max pooling, 2.7M parameters: the model family that leads the published PTB-XL benchmark.

**Training.** Multi-label binary cross-entropy, AdamW, warmup + cosine schedule, light
augmentation (per-lead amplitude scaling, Gaussian noise), the same step budget for every
model at a given label fraction, early stopping and checkpoint selection on **validation** macro
AUROC. The test fold is used once, at the end.

## Evaluation

- **Splits:** PTB-XL's recommended folds, 1-8 train (17,084 ECGs), 9 validation (2,146),
  10 test (2,158). Folds are **patient-disjoint**: no patient appears in both training and test
  (checked in code). Folds 9 and 10 contain only ECGs validated by a cardiologist.
- **Labels:** the standard "superdiagnostic" benchmark task: each diagnostic SCP statement is
  mapped to its class, as in Strodthoff et al. (2021), so numbers are comparable with the
  literature.
- **Metrics:** macro AUROC (the benchmark metric), per-class AUROC and AUPRC, F1 at
  thresholds tuned on validation, and **expected calibration error**: whether a predicted 80%
  really means about 80%.
- **Uncertainty:** 95% bootstrap confidence intervals over test ECGs, and a paired bootstrap test
  for the pre-training gain at each label budget.
- **Label-efficient subsets** are stratified so that every class keeps at least five positive
  examples even at 1%.

## Explainability

`ecgdx explain` computes **integrated gradients** for one ECG and shades, on every lead, the
moments that pushed the prediction towards a class. The attributions sum to the change in the
model's output (checked: completeness error under 1%), so the picture is a faithful account of
the model, not a heat-map heuristic. This is how a cardiologist can check whether the model looks
at the ST segment in leads II, III and aVF for an inferior MI or at something irrelevant.

## Quick start

```bash
git clone https://github.com/delowarcse/ecg-transformer-heart-disease-detection
cd ecg-transformer-heart-disease-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ecgdx prepare                                          # download PTB-XL (1.8 GB), cache 100 Hz signals
ecgdx -v pretrain --config configs/pretrain-mae.yaml   # self-supervised, no labels
ecgdx -v train --config configs/transformer.yaml --name tf-mae-100 --init-from runs/mae/encoder.pt
ecgdx -v train --config configs/transformer.yaml --name tf-scratch-10 --label-fraction 0.1
ecgdx -v train --config configs/resnet.yaml --name resnet-100
ecgdx report                                           # -> results/results.md, label_efficiency.png
ecgdx explain --run runs/tf-mae-100 --ecg-id 9 --out explain.png
```

`scripts/run_experiments.sh` runs the whole study. Finished runs are skipped, so it can be
restarted.

| Module | Responsibility |
|---|---|
| [`data.py`](src/ecgdx/data.py) | Download, WFDB reader (checked against `wfdb`), superdiagnostic labels, patient-disjoint splits, stratified label subsets |
| [`models.py`](src/ecgdx/models.py) | 1D ResNet, ECG Transformer, masked autoencoder |
| [`train.py`](src/ecgdx/train.py) | Pre-training and supervised loops, augmentation, early stopping, checkpoints |
| [`metrics.py`](src/ecgdx/metrics.py) | AUROC, AUPRC, tuned-threshold F1, calibration error, bootstrap CIs, paired tests |
| [`evaluate.py`](src/ecgdx/evaluate.py) | Test-fold scoring, report tables, label-efficiency plot |
| [`explain.py`](src/ecgdx/explain.py) | Integrated gradients, 12-lead attribution plots, per-lead importance |

## Development

```bash
pip install -e ".[dev]"
pytest          # 20 tests on a synthetic dataset, no download, under a minute on CPU
ruff check src tests && ruff format --check src tests
```

## Data and attribution

PTB-XL is published on PhysioNet under the Creative Commons Attribution 4.0 license.
Wagner P, Strodthoff N, Bousseljot R-D, et al. *PTB-XL, a large publicly available
electrocardiography dataset.* Scientific Data 7, 154 (2020). doi:10.1038/s41597-020-0495-6.
Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.

Benchmark task definition: Strodthoff N, Wagner P, Schaeffter T, Samek W. *Deep Learning for ECG
Analysis: Benchmarks and Insights from PTB-XL.* IEEE JBHI 25(5), 2021.

**Not a medical device.** This is a research and engineering demonstration. It has not been
validated for clinical use.

## License

MIT (code). PTB-XL data: CC BY 4.0.
