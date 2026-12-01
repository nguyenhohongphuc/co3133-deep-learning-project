# Assignment 3 — Image-only

> This folder now only keeps this README (data attribution and the AI disclosure note below, until the
> team consolidates AI usage). The image-only code moved into the shared A3 layout: model
> `src/a3/models/image_only.py`, loop/loaders `src/a3/image_engine.py`, scripts `scripts/a3_train_image.py`
> and `scripts/a3_evaluate_image.py`, config `configs/a3_image_only.yaml`, notebooks
> `notebooks/a3_image_only_0{1,2,3}_*.ipynb`. The original code is at tag `a3-draft`.

Uses the existing team manifests unchanged (12 classes). No text is fed to the model. Default ResNet-50 ImageNet fine-tuning, white letterbox, 224 pixels, FP16 on CUDA. Confirm backbone and preprocessing with fusion team before claiming a controlled comparison.

## Setup
Split loading, split checks and image preprocessing come from the shared loader `src/a3/data.py` (same as text-only and fusion); the model is `src/a3/models/image_only.py`, the per-epoch loop and loaders are `src/a3/image_engine.py`, training and evaluation are `scripts/a3_train_image.py` and `scripts/a3_evaluate_image.py`, and settings are in `configs/a3_image_only.yaml`. In the existing `co3133` environment, install missing packages using `pip install pandas numpy pillow matplotlib scikit-learn tqdm ipykernel`. Requires compatible PyTorch/torchvision with CUDA and Python 3.10+, recent PyTorch with `torch.amp.GradScaler`. Do not replace your working CUDA build blindly. First pretrained run requires Internet or cached weights.

`data.image_root` in `configs/a3_image_only.yaml` defaults to `data/raw/abo/images/small` and `data.split_dir` to `data/processed/abo`; edit the YAML or pass `--image-root`, `--split-dir`, `--output-dir` if the files live elsewhere. Never use the independently generated 33-class subset.

Run the notebooks in `notebooks/` in order, or from the repository root run `python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 4` then `python -m scripts.a3_evaluate_image configs/a3_image_only.yaml`. Resume interrupted training with `python -m scripts.a3_train_image configs/a3_image_only.yaml --workers 4 --resume` using identical config; checkpoints are local trusted files only. Notebook default workers=0 for Windows safety. For a new experiment use a separate output directory. Best checkpoint selected solely by validation macro-F1; test only after configuration is finalized. Results saved under repo/results/a3_image_only/resnet50. Do not commit raw data or large checkpoints; provide checkpoint access or reconstruction instructions.

Metrics include listing-level accuracy and macro-F1, per-class metrics, confusion matrix, predictions and errors, wall-clock epoch time, isolated forward latency and parameter count. Repeated images within a split are retained to preserve the team protocol. Exact-overlap checks are not proof against all near duplicates.

Data attribution: Amazon.com; dataset construction by Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Images are resized/padded and augmented for training. See https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html.

AI disclosure: ChatGPT (GPT-6.2) assisted code and experiment design on 2026-11-24. Student must verify local execution, record representative prompts, modifications and verification evidence, and add an entry to the team's AI_USAGE.md and report. No training results are supplied in this package.
