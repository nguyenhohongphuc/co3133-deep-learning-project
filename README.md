# CO3133 — Deep Learning and Its Applications — Course Project (Semester 261)

Group **NNs** · Faculty of Computer Science and Engineering · Ho Chi Minh City University of Technology (HCMUT), VNU-HCM
Instructor: Lê Thành Sách · LMS: <https://lms.hcmut.edu.vn/course/view.php?id=142848>

Course website (GitHub Pages): **<https://nguyenhohongphuc.github.io/co3133-deep-learning-project/>**
Repository: **<https://github.com/nguyenhohongphuc/co3133-deep-learning-project>**

| Assignment | Topic | Weight | Page | Report / slides / video |
|---|---|---|---|---|
| 1 | Foundations of Deep Learning Pipelines and Architectures | 40% | [assignment-1.html](https://nguyenhohongphuc.github.io/co3133-deep-learning-project/assignments/assignment-1.html) | [report](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a1/NNs_A1_Report.pdf) · [slides](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a1/NNs_A1_Slides.pdf) · [video](https://youtu.be/Ep1gjvs-NK0) |
| 2 | Deep Learning on Large-Scale Data and Specialized Tasks | 30% | [assignment-2.html](https://nguyenhohongphuc.github.io/co3133-deep-learning-project/assignments/assignment-2.html) | [report](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a2/NNs_A2_Report.pdf) · [slides](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a2/NNs_A2_Slides.pdf) · [video](https://youtu.be/4ccXmZz7Z1g) |
| 3 | Multimodal Deep Learning | 30% | [assignment-3.html](https://nguyenhohongphuc.github.io/co3133-deep-learning-project/assignments/assignment-3.html) | [report](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a3/NNs_A3_Report.pdf) · [slides](https://github.com/nguyenhohongphuc/co3133-deep-learning-project/blob/main/reports/a3/NNs_A3_Slides.pdf) · [video](https://youtu.be/8RsSaYniSqo) |

## Group members

| Full name | Student ID | Main role | GitHub |
|---|---|---|---|
| Nguyễn Nhật Nam | 2352778 | A1: EDA and data pipeline; Linear and MLP models; A1 report. A2: *Evaluation and report.* Implemented the checkpoint evaluator, ran the cleaned test comparison, and prepared the qualitative examples and error analysis. Led the section-by-section development of the LaTeX report and assembled its tables and figures. A3: ABO dataset preparation, EDA and proposal; initial simple-fusion pipeline; A3 report | <https://github.com/nnam128> |
| Hồ Hồng Phúc Nguyên | 2352824 | A1: training and evaluation framework; CNN; final runs; repository, README and GitHub Pages. A2: *Data and training.* Prepared the dataset proposal, conducted EDA, and built the cleaned split. Implemented the data and training pipeline, trained the scratch CNN, and ran the paired frozen and full ResNet-50 experiments. A3: text-only baseline; shared code refactor; gated fusion and fixed-gate control; final multi-seed runs, ablations and analyses | <https://github.com/nguyenhohongphuc> |
| Phan Quốc Đại Sơn | 2353053 | A1: LSTM over rows/columns/patches and the patch Transformer. A2: *Presentation.* Led preparation of the final presentation deck, organizing the dataset, methodology, experiment results, and error analysis for the oral presentation. A3: original image-only ResNet-50 baseline, image data loader and notebooks | <https://github.com/sonphan-02> |

> Do not invent GitHub profile links. Leave the cell blank if a member has no profile.

---

## Quick start (A1, from a fresh clone)

If you only want the commands, this is the whole pipeline. Every step is explained in the sections below.

```powershell
# 1. Environment (once)
conda create -n co3133 python=3.10 -y
conda activate co3133
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU build; see "Installation"
pip install -r requirements.txt

# 2. Data (once)
python scripts/prepare_data.py --dataset fashion-mnist --out data/

# 3. Train one model  ->  results/a1/runs/<run_id>/
python -m src.train --model linear

# 4. Evaluate that run on the test set  ->  test_metrics.json + figures/
python -m src.evaluate --run_dir results/a1/runs/<run_id>
```

All commands are run from the **repository root** (the folder that contains `src/`), with the
`co3133` environment activated.

---

## Assignment 3 (Amazon Berkeley Objects, image and title classification)

The A3 preparation pipeline downloads the complete official listing metadata and image index,
then downloads native 256px main images for 12 product types. It keeps English titles and predicts
the original `product_type`. The selected classes are SHOES, CHAIR, BOOT, SOFA, SANDAL,
FINENECKLACEBRACELETANKLET, FINERING, RUG, TABLE, FINEEARRING, HANDBAG, and WALL_ART.
Data are credited to Amazon.com and released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [official ABO source](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html) provides
the dataset documentation and license, also saved locally in `data/raw/abo/`.

Run from the repository root in the `co3133` environment (Python 3.10) with the A3 dependencies pinned in
`a3_requirements.txt` (see the comments there for the CUDA build of torch/torchvision).

```bash
python -m pip install -r a3_requirements.txt
python scripts/a3_download_abo.py
python scripts/a3_prepare_abo.py --download-images --workers 16
python scripts/a3_eda.py
```

The M1 proposal PDF is already exported to `reports/a3/a3_proposal.pdf`; the script that produced it is not
part of the repository.

Downloads can resume. After the images are available, reproduce cleaning offline with
`python scripts/a3_prepare_abo.py`. The default seed is 42 and the subset cap is 1,250 pairs per class.
Use `--classes` and `--max-per-class` to prepare a different subset. The optional downloader flag
`--full-image-archive` fetches the complete 3 GB small-image archive.

Outputs under `data/processed/abo/` include all English metadata candidates, the complete cleaned
catalog for the selected class scope, `selected_pairs.csv`, `train.csv`, `validation.csv`, `test.csv`,
`labels.json`, and `excluded.csv` with exclusion reasons. Image paths are relative to the repository.
Training inputs are `image_path` and `title`. Targets are `label`, mapped from `product_type`.
Other metadata columns are retained for provenance and grouping.

The seven CSV tables in `data/processed/abo/`, together with `labels.json` and
`metadata_summary.json`, are versioned in Git. CSV bytes are preserved by `.gitattributes`
so the recorded SHA-256 values remain valid after cloning.

Cleaning validates image decoding and dimensions, normalizes Unicode/HTML/whitespace in titles,
removes duplicate image/title/label pairs and identical images with conflicting labels, and groups
shared image IDs, decoded pixels, identical titles, brand/model identifiers, and perceptual hashes
within Hamming distance 4. Connected groups stay together across an approximate 80/10/10 split.
The scripts save exact source hashes, per-class counts, exclusion counts, overlap checks, and an
image/title preview in `results/a3/data/`. Grouping is conservative and may place distinct but
visually similar products together. Review the preview and grouping report when interpreting results.
Visual inspection found chair cushions under CHAIR and boots under SHOES. Native labels are retained.
Dataset approval is still pending and must be recorded before the main training experiments.

The M1 package is `reports/a3/a3_proposal.pdf`, with editable source `reports/a3/a3_proposal.md`
and decision record `reports/a3/a3_approval.md`. The proposal contains completed data EDA and a
planned four-model comparison, ablation and compute budget. The EDA checks every selected pair
against its raw source record and saves a 36-pair visual review with notes. Reproduce the plots
with `scripts/a3_eda.py`. The local A3 page and landing page link a static copy of the M1 PDF.
The executed `notebooks/a3_eda.ipynb` reproduces the audit, shows the figures and verifies the manifests.
The compute figures in the proposal are assumptions for resource planning, to be replaced by
measured pilot results after approval.

The draft concatenation fusion model combines ResNet50 (2048 dimensions) with the team's
mean-pooled DistilBERT (768), then uses a 2816→256→12 classification head.
Configuration lives in `configs/a3_fusion.yaml`; reference dependencies are in
`a3_requirements.txt`. All fusion checks run with one command:

```bash
python -m unittest discover -s tests -p test_a3_fusion.py -v
```

The tests include two real image/title pairs, a miniature head-only/fine-tuning run,
gradient checks, exact checkpoint reconstruction and offline evaluation. They require
local ABO images, use random weights and a reduced text encoder, and do not measure
fusion accuracy. After review, train and evaluate with:

```bash
python -m scripts.a3_train_fusion configs/a3_fusion.yaml
python -m scripts.a3_evaluate_fusion outputs/a3_fusion/concat_seed42/best.pt --split validation
```

Use `--split test` explicitly only after finalizing the configuration.

### A3 reproduction guide

All A3 numbers are summarised in `results/a3/FINAL_SUMMARY.md` (generated by `scripts/a3_final_summary.py` from the saved
run outputs). The commands below regenerate every run and table in it. Run them from the repository root.

#### Installation

```bash
conda create -n co3133 python=3.10 -y && conda activate co3133
# CUDA 12.6 build of PyTorch first (CPU-only or other CUDA builds also work, but results will not be bit-identical):
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r a3_requirements.txt      # pinned: transformers 5.20.2, numpy 2.2.6, pandas 2.3.3, pillow 12.3.0, ...
```

`a3_requirements.txt` pins every direct A3 dependency to the exact version of the `co3133` environment used for the runs
(`requirements.txt` and `requirements.lock.txt` describe the A1 environment). The first run downloads the DistilBERT and
ResNet-50 weights; later runs work offline with `HF_HUB_OFFLINE=1`.

#### Data preparation

```bash
python scripts/a3_download_abo.py                                 # official ABO metadata + image index
python scripts/a3_prepare_abo.py --download-images --workers 16   # 12 classes, grouped 80/10/10 split, seed 42
python -m scripts.a3_data_checks                                  # leakage, pHash gray zone, missing modalities
```

The split CSVs in `data/processed/abo/` are versioned; only the images (`data/raw/abo/images/small/`) must be downloaded.
`scripts/a3_data_checks.py` writes `results/a3/leakage/` and `results/a3/data_checks/`.

#### Hardware used

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (driver 566.26, CUDA 12.6 build of torch) |
| CPU / RAM | AMD Ryzen 7 7735HS, 15 GB |
| OS | Windows 11, Python 3.10.21, `DataLoader` workers 0 |
| Time per run | image-only matched about 8 min; text-only 2–3 min; simple / gated fusion 9–13 min |
| Disk per run | image-only 410 MB, text-only 254 MB, fusion 693 MB (`best.pt` + `last.pt`) |

The original simple-fusion checkpoint `outputs/a3_fusion/concat_seed42` was trained on Apple MPS (no AMP) and is kept
only as a reference; every model in the main table was trained on the GPU above.

#### Train and evaluate each model

Each training script selects `best.pt` by validation macro-F1. Run the test split only after the configuration is final.
Replace 42 with 43 or 44 for the other seeds.

```bash
# Image-only "matched": same recipe as the image branch of fusion (head 2 epochs, then layer4; 2 learning rates)
python -m scripts.a3_train_image configs/a3_image_only_matched.yaml --workers 0 --seed 42 --output-dir outputs/a3_image_matched_seed42
python -m scripts.a3_evaluate_image configs/a3_image_only_matched.yaml --seed 42 --output-dir outputs/a3_image_matched_seed42

# Image-only, full fine-tuning (reference; original run results/a3_image_only/resnet50)
python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 0 --output-dir outputs/a3_image_full_seed42
python -m scripts.a3_evaluate_image configs/a3_image_only.yaml --output-dir outputs/a3_image_full_seed42

# Text-only (seed 42 -> results/a3/text_only_seed42; seeds 43/44 use the configs in results/a3/final/configs/)
python -m scripts.a3_train_text configs/a3_text_only.yaml
python -m scripts.a3_train_text results/a3/final/configs/a3_text_only_seed43.yaml --output-dir outputs/a3_text_only_seed43
python -m scripts.a3_evaluate_text results/a3/text_only_seed42/best.pt --split test

# Simple (concat) fusion
python -m scripts.a3_train_fusion configs/a3_fusion.yaml --output-dir outputs/a3_fusion/concat_seed42_cuda --set seed=42
python -m scripts.a3_evaluate_fusion outputs/a3_fusion/concat_seed42_cuda/best.pt --split test

# Gated fusion (chosen on validation: vector gate, λ = 0.3) and the fixed-gate ablation (g = 0.5)
python -m scripts.a3_train_fusion configs/a3_fusion_gated.yaml --output-dir outputs/a3_fusion/gated_vector_lam0.3_seed42 --set model.gate=vector train.aux_weight=0.3 seed=42
python -m scripts.a3_train_fusion configs/a3_fusion_gated.yaml --output-dir outputs/a3_fusion/gated_fixed_lam0.3_seed42 --set model.gate=fixed train.aux_weight=0.3 seed=42
python -m scripts.a3_evaluate_fusion outputs/a3_fusion/gated_vector_lam0.3_seed42/best.pt --split test
```

`--output-dir` must be a new folder: the fusion and image scripts refuse to overwrite an existing run, but the text-only
script writes into an existing folder, so give it a fresh one.

#### Ablation and analyses

```bash
# Mask one modality on a trained simple-fusion checkpoint (no retraining); configuration (a) must reproduce the saved numbers
python -m scripts.a3_ablation_mask outputs/a3_fusion/concat_seed42_cuda/best.pt --out results/a3/ablation_cuda/seed42 \
    --image-ref outputs/a3_image_matched_seed42/test_metrics.json --text-ref results/a3/text_only_seed42/result.json
# Modality support/conflict and fusion error groups (seed-42 test predictions)
python -m scripts.a3_modality_analysis --image-pred outputs/a3_image_matched_seed42/test_predictions.csv \
    --fusion-pred outputs/a3_fusion/concat_seed42_cuda/evaluation_best_test/predictions.csv --out results/a3/analysis_matched_seed42
python -m scripts.a3_gate_analysis --pred outputs/a3_fusion/gated_vector_lam0.3_seed42/evaluation_best_test/predictions.csv \
    --items results/a3/gated/analysis_gated_seed42/items.csv     # gate distribution
python -m scripts.a3_inference_time      # same-protocol inference time  -> results/a3/inference_time/
python -m scripts.a3_plot_curves         # seed-42 loss / macro-F1 curves -> results/a3/curves/
python -m scripts.a3_final_summary       # -> results/a3/FINAL_SUMMARY.md
```

The two unattended queues that produced the runs are `scripts/a3_gated_queue.sh` (simple fusion on CUDA, gated grid,
validation-only selection, seeds) and `scripts/a3_final_queue.sh` (image-only matched, text-only and fixed-gate seeds,
analysis, summary). Start either with `PY=<python> nohup bash <script> > <log> 2>&1 &`; each run logs to its own file and a
failed run does not stop the queue.

#### Which checkpoint each A3 result uses

| Result | Script | Checkpoint / predictions |
|---|---|---|
| `results/a3/FINAL_SUMMARY.md` main table | `scripts/a3_final_summary.py` | `outputs/a3_image_matched_seed{42,43,44}`, `results/a3/text_only_seed42` + `outputs/a3_text_only_seed{43,44}`, `outputs/a3_fusion/{concat_seed*_cuda, gated_fixed_lam0.3_seed*, gated_vector_lam0.3_seed*}` |
| `results/a3/ablation_cuda/` | `scripts/a3_ablation_mask.py` | `outputs/a3_fusion/concat_seed{42,43,44}_cuda/best.pt` |
| `results/a3/analysis_matched_seed42/` | `scripts/a3_modality_analysis.py` | image-only matched, text-only and simple fusion CUDA, seed 42 |
| `results/a3/gated/` | `scripts/a3_gated_queue.sh` | `outputs/a3_fusion/*_cuda` and `gated_*` |
| `results/a3/analysis/`, `results/a3/ablation/` (kept for reference) | same scripts | old image-only `results/a3_image_only/resnet50` and the MPS fusion `outputs/a3_fusion/concat_seed42` |

Checkpoints (`*.pt`) are not in Git. All 15 final `best.pt` files (image-only matched, text-only, simple fusion CUDA,
fixed gate and gated, seeds 42/43/44) are in the [A3 checkpoint folder](https://drive.google.com/drive/folders/16KcjbOZnC0CrQDK0O2rGU2lZZsJmH2cx?usp=sharing) (anyone with the link can view).
The folder mirrors the repository paths above; copy its `outputs/` and `results/` folders into the repository root
before evaluating.

## Assignment 2 (30VNFoods, image classification)

A2 code lives in its own package `src/a2/` and config `configs/a2.yaml`, so the A1 files are never touched.
Its trainer uses separate head/backbone learning rates and reuses the shared A1 epoch functions
and `src/utils/` without changing the A1 files.

```powershell
# 1. Data (once): Kaggle quandang/vietnamese-foods, version 11 -> data/30VNFoods/{Images,Urls,LICENSE}
python -c "import kagglehub; print(kagglehub.dataset_download('quandang/vietnamese-foods/versions/11'))"
#    then copy the printed folder to data/30VNFoods

# 2. EDA + split (already committed; re-run only to reproduce): notebooks/a2_eda.ipynb
#    -> results/a2/splits/split_v2.json, results/a2/tables/a2_drop_list.csv, results/a2/figures/

# 3. Check one batch after preprocessing  ->  results/a2/figures/a2_example_batch.png
python -m src.a2.data

# 4. Train  ->  results/a2/runs/<run_id>/  (config.yaml, history.csv, metrics.json, figures/curves.png)
python -m src.a2.train --model cnn               # baseline
python -m src.a2.train --model resnet50_frozen   # pretrained, backbone frozen
python -m src.a2.train --model resnet50_full     # pretrained, full fine-tuning

# 5. Controlled experiment: frozen vs. full backbone adaptation, 3 seeds per arm
foreach ($s in 42, 43, 44) { foreach ($m in "resnet50_frozen", "resnet50_full") { python -m src.a2.train --model $m --seed $s } }

# 6. Download best.pt from the checkpoint folder (see Checkpoints) into the matching run folder:
#    Start error analysis on validation. Evaluate test after the protocol is final.
python -m src.a2.evaluate --run-dir results/a2/runs/<run_id> --split val
python -m src.a2.evaluate --run-dir results/a2/runs/<run_id> --split test
```

The A2 evaluator reads **that run's `config.yaml`**, including model, seed, normalisation and
resolved training settings. It requires a matching full model `state_dict` checkpoint saved by
`src.a2.train` (default: `<run_dir>/best.pt`). It never downloads ImageNet weights or trains the model.
Keep the saved run config alongside the checkpoint when transferring runs between machines.

Evaluation defaults to validation, device `auto` (CUDA, then MPS, then CPU), and zero data-loader
workers. The evaluation device is independent of the saved training device. Optional overrides:
`--checkpoint /path/to/best.pt`, `--data-dir /path/to/30VNFoods/Images`,
`--split-file /path/to/split_v2.json`, `--device cpu`, `--batch-size 32`, `--num-workers 4`,
and `--output-dir /path/to/evaluation`. Explicit path overrides are relative to the current working
directory; paths inside the saved config are relative to the repository root. Use the same dataset
version and split/class order used for training; the evaluator records file hashes for traceability.

Outputs go to `<run_dir>/evaluation/<val|test>/` (rerunning replaces these derived files):

| File | Content |
|---|---|
| `predictions.csv` | One row per image, in split-file order: relative path, original MD5 from the manifest, true/predicted label and class, correct flag, softmax confidence, true-class probability, top-2/top-3 predictions, top-1/top-2 probability margin, original width/height/aspect ratio, model/run/seed/split |
| `metrics.json` | Accuracy, macro-F1 over all listed classes (undefined F1 = 0), weighted-F1, top-3 accuracy, cross-entropy, confusion matrix, forward-only timing, effective evaluation settings and checkpoint/config/split SHA-256 hashes |
| `per_class_metrics.csv` | Precision, recall, F1, support, number predicted and number correct for every class |
| `confusion_matrix.csv` | Counts, with true classes in rows and predicted classes in columns |

Softmax confidence is a model score, not a calibrated guarantee of correctness. The CSV records the
manifest MD5; it does not recompute every image checksum. Inference streams batches instead of
loading the whole dataset onto the GPU. Forward timing uses one untimed warmup batch and one timed
pass, excluding data loading, device transfers and CSV export; it is an initial cost measurement,
not a repeated latency benchmark. No qualitative conclusions are generated automatically.

Offline checks use temporary synthetic images/checkpoints, with no real A2 data or pretrained download:

```bash
python -m unittest discover -s tests -p 'test_a2_evaluate.py' -v
```

### Final test evaluation and error analysis

The completed analysis is in [`reports/a2/test_evaluation_analysis.md`](reports/a2/test_evaluation_analysis.md).
All seven available checkpoints were evaluated on the cleaned 4,984-image test split. Main results use
all seeds; qualitative examples use the best **validation** run within each model family, fixed before test.

```bash
python scripts/a2_evaluate_all.py --split test --device auto --batch-size 32
python scripts/a2_error_analysis.py
python scripts/a2_gradcam.py
python scripts/a2_error_analysis.py
python -m unittest discover -s tests -p 'test_a2_*.py' -v
```

The batch runner reuses complete exports only when checkpoint/config/split hashes and evaluation
settings match. `--rerun` explicitly replaces exports. Analysis/Grad-CAM commands use matplotlib and
the existing PyTorch/Pillow stack; the second analysis pass incorporates Grad-CAM and the visual
review CSV without rerunning test inference. Grad-CAM uses CPU, eval mode and no optimizer.

- Per-run predictions and metrics: `results/a2/runs/<run_id>/evaluation/test/`.
- Seven-run results, mean/sample-SD summaries, paired seed gains, confusion/error-group tables,
  image features and compute costs: `results/a2/tables/a2_test_*`.
- Confusion heatmaps, per-class F1, correct/low-margin/failure cases, improvements/regressions,
  crop comparisons and Grad-CAM: `results/a2/figures/test/`.
- Example-selection manifests, hypothesis results and 23 inspected image observations:
  `results/a2/error_analysis/`.

Error groups overlap; visual explanations are hypotheses, not automatic label corrections or causal
claims. The original uncleaned test set is not included in these results. No model changes were
made after inspecting the final test results.

| Item | A2 |
|---|---|
| Split | `results/a2/splits/split_v2.json`: Train 17,164 / Validate 2,481 / Test 4,984; near-duplicate clusters (pHash) kept in one split; 507 removed images listed with reasons in `results/a2/tables/a2_drop_list.csv` |
| Models (`src/a2/models.py`) | `cnn`: A1 CNN widened to 4 blocks + global average pooling (397 k params); `resnet50_frozen` / `resnet50_full`: torchvision ResNet-50 `IMAGENET1K_V2`, new 30-way head (23.6 M params) |
| Preprocessing (`src/a2/data.py`) | train: `RandomResizedCrop(224)` + flip + `ColorJitter(0.1)`; eval: `Resize(256)` + `CenterCrop(224)`; CNN normalised with Train v2 stats, ResNet with ImageNet stats |
| Checkpoint selection | best validation macro-F1, early stopping patience 5 (same trainer as A1) |
| Controlled experiment | frozen vs. full backbone adaptation (including BatchNorm mode), head lr fixed at 1e-3 and backbone lr 0 vs. 1e-4; val macro-F1 0.763 ± 0.003 vs. 0.885 ± 0.002 over seeds 42/43/44 (commit `41cf5e3`) |
| Proposal | `reports/a2/proposal.md` (revision 2) |

---

## Repository layout

```
configs/
  a1.yaml                 ALL A1 settings: seed, data, training, and one block per model
  a2.yaml                 ALL A2 settings (30VNFoods)
src/
  a2/                     A2 only: data.py (dataset + loaders), models.py (CNN, ResNet-50), train.py
  data/                   split, transforms, Dataset, DataLoader            (TV 1)
  engine/
    trainer.py            training loop, validation, early stopping, checkpointing
    plots.py              curves, confusion matrix, correct/wrong example grids
  models/                 linear, mlp (TV 1) · cnn (TV 2) · rnn, transformer (TV 3)
    __init__.py           MODELS dict: maps a name ("cnn") to its class
  utils/
    seed.py               set_seed, worker_init_fn
    run_dir.py            creates results/a1/runs/<run_id>/
    git_commit.py         current commit hash (+ "-dirty" if src/ or configs/ have changes)
    env.py                Python / PyTorch / CUDA / CPU / GPU info for metrics.json
  train.py                Entry point: python -m src.train --model <name>
  evaluate.py             Entry point: python -m src.evaluate --run_dir <folder>
scripts/                  prepare_data.py, run scripts, make_tables.py, A2 helpers
notebooks/                EDA and error analysis only (never the pipeline)
results/a1|a2/            COMMITTED: splits/, runs/<run_id>/, figures/, tables/
reports/a1|a2/            Report sources, slides, A2 proposal + approval status
docs/                     GitHub Pages site (published from /docs on main)
planning/                 Team task sheet + task guidelines (not a deliverable)
data/                     Datasets - ignored by git, created by scripts/prepare_data.py
AI_USAGE.md               Detailed AI usage log (mandatory)
```

### Who owns what

| Area | Owner | Files |
|---|---|---|
| Data pipeline, Linear + MLP | TV 1 | `src/data/**`, `src/models/linear.py`, `src/models/mlp.py` |
| Training engine, evaluation, plots, CNN | TV 2 | `src/engine/**`, `src/utils/**`, `src/train.py`, `src/evaluate.py`, `src/models/cnn.py` |
| LSTM/GRU, Transformer | TV 3 | `src/models/rnn.py`, `src/models/transformer.py` |

### The two fixed interfaces

These two contracts let the three areas be developed independently. Do not change them without telling the
whole group.

1. **Data:** `build_loaders(config) -> (train_loader, val_loader, test_loader)`. Every batch is
   `(images, labels)` with `images` of shape `[B, 1, 28, 28]` (float, normalized) and `labels` of shape `[B]` (long).
2. **Models:** every model is an `nn.Module` whose `forward(x)` returns **logits** of shape `[B, 10]`.
   No softmax at the end — `nn.CrossEntropyLoss` applies it internally (handbook §11.1).

---

## Installation

### 1. Create the environment

We use conda with Python 3.10 (any Python 3.10 virtual environment also works).

```powershell
conda create -n co3133 python=3.10 -y
conda activate co3133
```

### 2. Install PyTorch

PyTorch must be installed **before** `requirements.txt`, because the right build depends on your machine.

**With an NVIDIA GPU (recommended).** Check your driver with `nvidia-smi`. The top-right corner shows the highest
CUDA version the driver supports. Driver 566.x supports CUDA 12.6:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

For other drivers, pick the matching command on <https://pytorch.org/get-started/locally/>.

**CPU only:**

```powershell
pip install torch torchvision
```

**Check that the GPU is visible:**

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`2.14.1+cu126 True` means the GPU build is installed. If you see `+cpu` or `False`, the code still runs but on
the CPU — see [Troubleshooting](#troubleshooting).

### 3. Install the rest

```powershell
pip install -r requirements.txt
```

The exact versions used for the reported results are frozen in `requirements.lock.txt`
(regenerate it with `pip freeze > requirements.lock.txt` after changing the environment).

---

## Dataset preparation

### 1. Download Fashion-MNIST

```powershell
python scripts/prepare_data.py --dataset fashion-mnist --out data/   # primary dataset
python scripts/prepare_data.py --dataset mnist --out data/           # debugging only (handbook §10)
```

This creates `data/FashionMNIST/raw/`. The `data/` folder is ignored by git, so every member downloads it once.

### 2. The fixed train / validation / test split

**You do not need to run this** — the split is already committed at `results/a1/splits/split_seed42.json`.

| Split | Images | Source |
|---|---|---|
| train | 54,000 | official training set, stratified by class |
| val | 6,000 | official training set, stratified by class |
| test | 10,000 | official test set, untouched |

All models use this same file, which is required for a fair comparison (handbook §12.2).
Rebuild it only if the group agrees to change the split:

```powershell
python -m src.data.split --config configs/a1.yaml
```

---

## Configuration: `configs/a1.yaml`

Every A1 setting lives in this one file. `train.py` reads it and saves a copy into the run folder, so each run
remembers exactly how it was trained.

| Block | Keys | Read by |
|---|---|---|
| top level | `seed`, `data_dir`, `split_file` | `train.py`, `loaders.py` |
| `data` | `val_size`, `stratified` (split) · `normalize`, `mean`, `std`, `augmentation` (transforms) | `split.py`, `transforms.py`, `evaluate.py` |
| `training` | `batch_size`, `num_workers`, `epochs`, `loss`, `optimizer`, `lr`, `weight_decay`, `device`, `monitor`, `patience` | `loaders.py`, `trainer.py` |
| `models.<name>` | constructor arguments of that model | `train.py`, `evaluate.py` |

Things that are easy to get wrong:

- **`models.<name>` keys must match the model's `__init__` arguments exactly.** They are passed as
  `MODELS[name](**config["models"][name])`, so an unknown key raises `TypeError: unexpected keyword argument`.
- **`device`**: `auto` (GPU if available, otherwise CPU), `cpu`, or `cuda`. Never leave it empty.
- **`monitor`** is the validation metric used to pick the best checkpoint (`val_macro_f1`). The trainer keeps
  the epoch with the **highest** value, so the metric must be "higher is better".
- **`patience`**: training stops early after this many epochs without improvement of `monitor`.
- **`num_workers`**: if loading hangs on Windows, set it to `0`.
- For a quick test, set `epochs: 1`, but delete those runs afterwards and set it back before an official run.

---

## Train

```powershell
python -m src.train --model linear
python -m src.train --model mlp
python -m src.train --model cnn
python -m src.train --model rnn
python -m src.train --model transformer
```

`--model` chooses which block of `models:` in `configs/a1.yaml` is used. Everything else comes from the config.

What happens:

1. Seeds are fixed (`seed` in the config).
2. A new folder `results/a1/runs/<run_id>/` is created, with `run_id = a1_<model>_s<seed>_<MMDD-HHMM>`
   (for example `a1_cnn_s42_1023-1430`), and the config is copied into it as `config.yaml`.
3. The model is trained on **train** and validated on **val** after every epoch. The test set is never read.
4. Whenever `monitor` improves, the weights are saved to `best.pt`.
5. At the end, `history.csv` and `metrics.json` are written.

The terminal prints one line per epoch:

```
Epoch 000: train_loss=0.5754, val_loss=0.4384, val_accuracy=0.8487, val_macro_f1=0.8468
```

Epochs are numbered from **0** in the log, in `history.csv`, and in `best_epoch`.

### Output of one training run

| File | Content | In git? |
|---|---|---|
| `config.yaml` | the exact config used for this run | yes |
| `best.pt` | model weights at the best validation epoch | **no** (`*.pt` is ignored, see [Checkpoints](#checkpoints)) |
| `history.csv` | one row per epoch: `train_loss`, `val_loss`, `val_accuracy`, `val_macro_f1` | yes |
| `metrics.json` | `run_id`, `model`, `seed`, `commit`, `device`, `env` (Python/PyTorch/CUDA/CPU/GPU), `param` (number of parameters), `epochs_run`, `train_time` (seconds), `best_epoch`, `best_value`, `monitor` | yes |

---

## Evaluate

```powershell
python -m src.evaluate --run_dir results/a1/runs/a1_cnn_s42_1023-1430
```

Tip: type the start of the folder name and press **Tab** to auto-complete it.

`--run_dir` is required on purpose: the command must name the exact run, so that every reported number can be
traced back to it (handbook §4.2). `evaluate.py` reads `config.yaml` **from the run folder**, not
`configs/a1.yaml`, because the shared config may have changed since that run was trained.

What happens:

1. The model is rebuilt with that run's config, and `best.pt` is loaded.
2. The model predicts the whole **test** set (10,000 images).
3. Metrics are written to `test_metrics.json`, and figures to `figures/`.

> **Run evaluation on the test set once per final model, at the end.** If you look at test results and then go
> back and change hyperparameters, the test set becomes a second validation set and the comparison is no longer fair.

### Output of one evaluation

Added to the same run folder:

| File | Content |
|---|---|
| `test_metrics.json` | `accuracy`, `macro_f1`, `confusion` (10×10, rows = true class, columns = predicted class), `inference_time` (seconds for the whole test set, data loading included), `device`, `model` |
| `figures/curves.png` | training/validation loss and validation accuracy / macro-F1 per epoch |
| `figures/confusion_test.png` | confusion matrix |
| `figures/correct_test.png` | 16 correctly classified test images with their labels |
| `figures/wrong_test.png` | 16 misclassified test images with true and predicted labels |

These cover the mandatory comparison outputs of handbook §12.1: accuracy, macro-F1, number of parameters
(`metrics.json`), training time (`metrics.json`), inference time, curves, confusion matrix, and correct/incorrect
examples.

---

## Recommended workflow for an official run

The `commit` field in `metrics.json` ends with `-dirty` if `src/` or `configs/` had uncommitted changes when the run
started. A dirty run cannot be traced back to a commit, so follow this order:

1. **Smoke test.** Set `epochs: 1`, then train and evaluate once to check that everything works.
   Delete that run folder and set `epochs` back.
2. **Commit the code and config first:**
   ```powershell
   git add -A src configs
   git commit -m "..."
   ```
3. **Train and evaluate:**
   ```powershell
   python -m src.train --model cnn
   python -m src.evaluate --run_dir results/a1/runs/<run_id>
   ```
4. **Check the run:** `commit` has no `-dirty`, and `figures/curves.png` looks sensible.
5. **Commit the results:**
   ```powershell
   git add results/a1/runs/<run_id>
   git commit -m "Add A1 run: cnn seed 42"
   ```

If you change code after step 2, go back to step 2 and train again.

---

## Adding or changing a model

1. Write the class in `src/models/<name>.py`: an `nn.Module` that takes `[B, 1, 28, 28]` and returns logits `[B, 10]`.
2. Register it in `src/models/__init__.py`:
   ```python
   from .rnn import SequenceRNN
   MODELS = {..., "rnn": SequenceRNN}
   ```
3. Put its constructor arguments under `models.<name>` in `configs/a1.yaml`.
4. Add the name to the `choices` list of `--model` in `src/train.py`.
5. Run `python -m src.train --model <name>` with `epochs: 1` to check it.

**GPU note.** Any tensor created inside the model (positional encoding, CLS token, masks…) must be an
`nn.Parameter`, a `register_buffer`, or created with `device=x.device`. Otherwise training on the GPU fails with
`Expected all tensors to be on the same device`.

---

## Checkpoints

`*.pt` is in `.gitignore`, so checkpoints are not committed by default.

- **A1 (included in the repository):** the `best.pt` of all seven reported A1 runs (4.3 MB in total) were
  force-added in commit `44d4fd2` and sit next to the files of their run, at
  `results/a1/runs/<run_id>/best.pt`. Each file is the model `state_dict` only (no optimizer state), selected
  by best validation macro-F1. Evaluate one directly after cloning:
  `python -m src.evaluate --run_dir results/a1/runs/a1_cnn_s42_1027-0157`.
  The runs were trained at commit `c1747a1` (recorded in each `metrics.json`); the A1 model, data and config
  code is unchanged between that commit and `44d4fd2`.
- **A2 (Google Drive):** the seven reported A2 checkpoints (1 CNN, 1.6 MB; 6 ResNet-50, 94.6 MB each) are in the
  [A2 checkpoint folder](https://drive.google.com/drive/folders/1tai-N28-ftkYfRAXHKoxyH1pl2SJbSNL) (anyone with the link can view). Each file is named
  `<run_id>.pt`; save it as `results/a2/runs/<run_id>/best.pt`, beside that run's `config.yaml`, then evaluate with
  `python -m src.a2.evaluate --run-dir results/a2/runs/<run_id> --split test`.
  Run IDs: `a2_cnn_s42_1028-1546`, `a2_resnet50_{frozen,full}_s{42,43,44}_1110-*` (see `results/a2/runs/`).
- **A3 (Google Drive):** the 15 reported A3 checkpoints (5 models × seeds 42–44, 205–347 MB each, 4.4 GB in total)
  are in the [A3 checkpoint folder](https://drive.google.com/drive/folders/16KcjbOZnC0CrQDK0O2rGU2lZZsJmH2cx?usp=sharing) (anyone with the link can view), with the
  repository paths kept (`outputs/...`, `results/a3/text_only_seed42/`). Copy them into the repository root and see
  [Which checkpoint each A3 result uses](#which-checkpoint-each-a3-result-uses).
- **Reconstruct:** check out the commit recorded in that run's `metrics.json`, copy the run's `config.yaml` to
  `configs/a1.yaml`, and run `python -m src.train --model <model>`. The committed split and the fixed seed give
  the same data order; small numerical differences on the GPU are possible.

---

## Reproducibility

Every reported number must be traceable to its configuration, dataset split, checkpoint, experiment ID, and commit
(handbook §4.2). Each run folder records all of them:

| Requirement | Where |
|---|---|
| Configuration | `results/a1/runs/<run_id>/config.yaml` |
| Dataset split | `split_file` in that config → `results/a1/splits/split_seed42.json` |
| Checkpoint | `best.pt` (see [Checkpoints](#checkpoints)), selected by `monitor` on the validation set |
| Experiment ID | `run_id` (the folder name) |
| Commit | `commit` in `metrics.json` |
| Seed | `seed` in `metrics.json` and `config.yaml` |
| Hardware and software | `device` and `env` in `metrics.json` |

| Item | Value |
|---|---|
| Seed(s) | 42 for the main comparison |
| Hardware | AMD Ryzen 7 7735HS, 15.2 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Windows 11. The device of each run is recorded in its `metrics.json` |
| Software | Python 3.10, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA 12.6. Exact versions: `requirements.lock.txt` |
| Checkpoint selection | highest validation macro-F1, early stopping with patience 5 |
| Experiment tracking | run folders under `results/a1/runs/`; no external tracking service |

All models in the main comparison must be trained and evaluated on the **same device**, since training and inference
times are not comparable between CPU and GPU.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the repository root, and use `python -m src.train`, not `python src/train.py`. |
| `ModuleNotFoundError: No module named 'src.common'` | Old code. `src/common/` was replaced by `src/utils/` and the `@register` decorator by the `MODELS` dict; remove the old import. |
| `UnicodeDecodeError: 'charmap' codec can't decode ...` | A file containing non-ASCII text (e.g. Vietnamese comments) was opened without `encoding="utf-8"`. Add it to the `open(...)` call. |
| `torch.cuda.is_available()` is `False` but the machine has an NVIDIA GPU | The CPU build of PyTorch is installed (`torch.__version__` ends with `+cpu`). Reinstall it: `pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| `WinError 32 ... being used by another process` during `pip install` | Another program holds a file of the environment (VS Code, a Jupyter kernel, another terminal, antivirus). Close them, then repeat the command. Delete leftover folders starting with `~` in `site-packages`. |
| `WARNING: Ignoring invalid distribution -orch` | Leftover `~...` folders from an interrupted install, in `...\envs\co3133\Lib\site-packages`. Delete only the folders whose names start with `~`. |
| `TypeError: __init__() got an unexpected keyword argument` | A key under `models.<name>` in `configs/a1.yaml` is not an argument of that model. |
| `RuntimeError: Error(s) in loading state_dict ... size mismatch` | The model was rebuilt with different arguments from the ones used in training. Make sure you evaluate with the run's own `config.yaml` (which `evaluate.py` does by default). |
| `NotImplementedError` when training `rnn` or `transformer` | The model is not implemented yet (TV 3). |
| `FileExistsError` when starting a run | Two runs of the same model and seed in the same minute share a `run_id`. Wait a minute and run again. |
| Training hangs at the start on Windows | Set `num_workers: 0` in `configs/a1.yaml`. |

---

## Current status (A1)

| Item | Status |
|---|---|
| Data pipeline, fixed split | done |
| Linear, MLP, CNN | implemented |
| LSTM/GRU, Transformer | not implemented yet (TV 3) |
| `src/train.py`, `src/evaluate.py`, `src/engine/plots.py` | done |
| CNN `dropout` argument | accepted but not used yet: `SmallCNN` contains no `nn.Dropout` layer |
| `scripts/run_a1_all.ps1`, `run_a1_seeds.ps1` | still use the old `--config` interface; to be updated (multi-seed runs also need a `--seed` option in `train.py`) |
| `scripts/make_tables.py` | not implemented yet |

---

## Publishing the site (one-time setup)

1. Push this repository to GitHub (public).
2. **Settings → Pages → Build and deployment**: source *Deploy from a branch*, branch `main`, folder `/docs`.
3. Wait for the first deployment, open the published URL, and paste it into the table above and into the LMS submission.

## Git workflow

- Work on your own branch (e.g. `pnguyen`), never directly on `main`.
- Commit code before official runs (see [Recommended workflow](#recommended-workflow-for-an-official-run)).
- Push your branch and open a Pull Request into `main`. In the description, mention anything that changes the two
  [fixed interfaces](#the-two-fixed-interfaces) or `configs/a1.yaml`.

## Milestones (23:59 GMT+7)

| Due | Assignment | Milestone | Weight |
|---|---|---|---|
| 09 Sep 2026 | Course | Group registration + Pages skeleton | gate |
| 23 Sep 2026 | A1 | M1 Draft | 25% of A1 |
| 07 Oct 2026 | A2 | M1 Dataset proposal | 15% of A2 |
| 21 Oct 2026 | A1 | M2 Final | 75% of A1 |
| 28 Oct 2026 | A2 | M2 Draft | 25% of A2 |
| 11 Nov 2026 | A2 | M3 Final | 60% of A2 |
| 18 Nov 2026 | A3 | M1 Dataset proposal | 15% of A3 |
| 25 Nov 2026 | A3 | M2 Draft | 25% of A3 |
| 02 Dec 2026 | A3 | M3 Final | 60% of A3 |

Late submissions are accepted up to 7 days, at −20% of the milestone score per started calendar week; beyond 7 days
the milestone scores 0 without a prior written exception.

## AI usage

See [AI_USAGE.md](AI_USAGE.md), plus the disclosure sections on the landing page, on each assignment page, and in
each report.
