# ProtoP-OD: Explainable Object Detection with Prototypical Parts

**TL;DR.** ProtoP-OD is a part-based object detector that is interpretable by design. It learns mutually exclusive, class-aligned local prototype features through a bottleneck ("prototype neck") that carries the visual information used by the detection transformer.

**Abstract.** The interpretation and visualization of the behavior of detection transformer models focuses on the representation of the attended areas, e.g. through attention maps. Such visualizations highlight the positions in the image that the model attends to but provide limited insight into the *semantics* the model is focusing on. In this paper, we introduce an extension to detection transformer models that identifies prototypical local features and subsequently uses them in order to propose detections. We term this prototype part-based object detector ProtoP-OD. These features, which we call prototypical parts, are designed to be mutually exclusive and align with the classifications of the model. The proposed extension consists of a bottleneck module, the prototype neck, that computes a discretized representation of prototype activations and a new loss term that aligns prototypes with object classes. This setup leads to interpretable latent space representations in the prototype neck that enable visual inspection of the perceived image contents and better understanding of the model's reliability. We provide examples of the quality of the explanations produced by ProtoP-OD, show that our method incurs only a limited performance penalty for the explainability provided, and discuss how it can be adapted to other object detection architectures.

This codebase is a fork of [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR).

## Citation

```bibtex
@inproceedings{rath-manakidis_protop-od_2024,
	location = {Singapore},
	title = {{ProtoP}-{OD}: Explainable Object Detection with Prototypical Parts},
	shorttitle = {{ProtoP}-{OD}},
	url = {https://link.springer.com/chapter/10.1007/978-981-96-7945-4_31},
	url2 = {http://arxiv.org/abs/2402.19142},
	isbn = {978-981-96-7945-4},
	pages = {505--523},
	booktitle = {Horizons of {AI}: Ethical Considerations and Interdisciplinary Engagements},
	publisher = {Springer Nature Singapore},
	author = {Rath-Manakidis, Pavlos and Strothmann, Frederik and Glasmachers, Tobias and Wiskott, Laurenz},
	editor = {Farmanbar, Mina and Tzamtzi, Maria and Schoeffmann, Klaus and Kouvakas, Nikolaos and Verma, Ajit Kumar},
	date = {2024-02-29},
	langid = {english},
}
```

## Installation

Tested with Python 3.11, PyTorch ≥ 2.3 (distributed training uses `init_process_group(..., device_id=...)`), and CUDA 12.x/13.x on Linux. A CUDA-capable GPU, matching CUDA toolkit / `nvcc`, and Python C headers (`python3-dev`, or a conda/uv-managed Python) are required to build the custom deformable-attention operator.

### 1. Python environment & dependencies

```bash
# Create a virtual environment (venv or conda)
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch and torchvision matching your system CUDA version
# (see https://pytorch.org/get-started/locally/ for the appropriate index URL)
pip install torch torchvision

# Install remaining core dependencies
pip install -r requirements.txt
```

Optional dependencies:
- **Sparsemax neck (`--sparse_neck`):** `pip install sparsemax` (only imported when `--sparse_neck` is passed).

### 2. Compile and verify the custom CUDA operator

ProtoP-OD uses the custom `MultiScaleDeformableAttention` CUDA extension included under `models/ops/`. Compile and install it into the active environment with:

```bash
cd models/ops
pip install --no-build-isolation .
python test.py   # unit test; should print all-True checks
cd ../..
```

> **Note:** Make sure `CUDA_HOME` (or `nvcc` on `PATH`) matches the CUDA major version used to build your installed PyTorch. `--no-build-isolation` ensures `setup.py` builds against the active environment's PyTorch.

## Dataset Preparation

Download [COCO 2017](https://cocodataset.org/) and place (or symlink) it under `data/coco/` (or pass `--coco_path /path/to/coco`):

```text
ProtoP-OD/
└── data/
    └── coco/
        ├── train2017/
        ├── val2017/
        └── annotations/
            ├── instances_train2017.json
            └── instances_val2017.json
```

## Usage

### Smoke test

Run a short train + eval + checkpoint cycle (3 iterations per epoch) to verify the installation and dataset:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --batch_size 2 --num_workers 2 --epochs 1 --debug \
    --output_dir exps/smoketest
```

### Single-GPU training

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --backbone resnet50 --dilation \
    --batch_size 15 --bf16 \
    --hardmax_prototypes 0.0--0.05 --proto_align_coef 1.2--0.7 \
    --output_dir exps/base_run --resume exps/base_run/checkpoint.pth
```

### Multi-GPU distributed training

`--batch_size` is per-GPU (the example below uses an effective batch size of 32):

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    main.py --backbone resnet101 --dilation \
    --batch_size 16 --bf16 \
    --hardmax_prototypes 0.0--0.05 --proto_align_coef 1.2--0.7 \
    --output_dir exps/large --resume exps/large/checkpoint.pth
```

### Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --backbone resnet50 --dilation --eval \
    --resume exps/base_run/checkpoint.pth --output_dir exps/base_run
```

Pass neck-mode flags matching the checkpoint (e.g., `--sparse_neck` for Sparsemax or `--hardmax_prototypes 1.0` for Argmax); `main.py` checks these against the saved checkpoint arguments unless `--allow_resume_mismatch` is set.

### Reproducing paper experiments

`experiment.py` runs the multi-GPU, multi-seed experiment grid defined in `experiments.yaml` (which enables `bf16: True` by default, whereas `main.py` defaults to fp32; set `bf16: False` on GPUs without bfloat16 support). Each trial executes in an isolated `main.py` subprocess pinned to a single physical GPU (`nvidia-smi` index), writing its logs to `<trial_dir>/stdout.log` and coordinating concurrent runners via `<trial_dir>/.lock`:

```bash
python experiment.py --list-presets                       # list named presets (quick, paper, preprint, all)
python experiment.py --preset quick --dry_run             # preview the 5-trial quick verification preset
python experiment.py 0,1,2,3 --preset paper               # run all published chapter tables on GPUs 0-3
python experiment.py 0,1 --exp base_config align_coef:proto_align_coef=8.0 --trials 1
python experiment.py 2 --preset paper                     # add GPU 2 to an already-running sweep
python experiment.py --preset paper --print-cmds          # emit standalone main.py commands (e.g. Slurm)
```

Pressing `Ctrl+C` (or sending `SIGTERM`) once drains the queue and signals active trials (`SIGUSR1`) to save their checkpoint and exit cleanly at the end of the current epoch; a second interrupt terminates immediately.

### Key ProtoP-OD flags

| Flag | Default | Description |
| --- | --- | --- |
| `--prototype_n` | `300` | Number of prototypes in the prototype neck |
| `--sparse_neck` | `False` | Use Sparsemax instead of Softmax (requires `pip install sparsemax`) |
| `--hardmax_prototypes` | `0.05` | Probability of Hardmax (one-hot) quantization during training; `>= 1.0` also applies Hardmax during eval (schedulable) |
| `--hardmax_backward` | `1e-3` | Straight-through gradient scale for Hardmax (schedulable) |
| `--proto_align_coef` | `1.2` | Prototype alignment loss weight (schedulable) |
| `--neck_after_encoder` | `False` | Place the prototype neck between transformer encoder and decoder instead of before the encoder |
| `--no_neck` | `False` | Disable the prototype neck and alignment loss (neck-ablation baseline) |
| `--bf16` | `False` | Run backbone and transformer under bfloat16 autocast (neck normalization/quantization, MSDA op, detection heads, and criterion/matcher stay fp32) |
| `--no_compile` | `False` | Disable `torch.compile` on the backbone body, transformer FFNs, and prototype neck projections |
| `--eval_on_resume` | `False` | Run a validation pass immediately after loading a resumed checkpoint |
| `--allow_resume_mismatch` | `False` | Allow resuming from a checkpoint whose saved architecture or training arguments differ from the current CLI flags |

**Hyperparameter schedules:** `--hardmax_prototypes`, `--hardmax_backward`, and `--proto_align_coef` accept either a constant float (e.g. `1.2`) or a piecewise-linear schedule `start[--t:mid]*--end` where intermediate timepoints `t` are strictly increasing values in `(0, 1)` representing the fraction of training epochs elapsed (e.g. `0.0--0.05` ramps linearly from `0.0` to `0.05`).

**Environment tips:** `main.py` does not auto-select an idle GPU—always set `CUDA_VISIBLE_DEVICES` on shared machines. When running with `torch.compile` on networked filesystems, point `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` to local disk, and consider `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Reproducibility

- **Seed-level reproducibility:** `experiment.py` assigns fixed per-trial seeds (`42 + 13 * trial_idx`) for variance estimation, giving seed-deterministic model initialization, data shuffling, and augmentations.
- **Resume continuation:** Checkpoints store model/optimizer/LR-scheduler states along with Python, NumPy, PyTorch CPU, and CUDA RNG states.
- **No bitwise run-to-run determinism:** The custom MSDA CUDA backward kernel uses non-deterministic `atomicAdd`, cuDNN deterministic mode is left at defaults, and `--bf16` differs numerically from fp32.

### Aggregating results

`viz/extract_results.py` reads per-trial `log.txt`, `config.json`, and `run_failed` files under `--output_root` (following `experiments.yaml` by default, or `--scan` for ad-hoc directories) and renders summary and paper/preprint tables (no notebook or pandas required):

```bash
python viz/extract_results.py                                 # Markdown tables for experiments.yaml
python viz/extract_results.py --preset paper --compare-paper  # compare reproduced runs vs paper targets
python viz/extract_results.py --output_root exps --format latex
python viz/extract_results.py --output_root exps --format csv -o results.csv
python viz/extract_results.py --scan --include-incomplete     # inspect ad-hoc directories
```

## Visualization

Spatial attention-map estimation (`attn_info_to_maps`) lives in `viz/utils.py`.

## Erratum: Alignment Error (AE) values

Most AE values in the published chapter (Tables 31.1 and 31.2) and in the preprint (Tables 3, 4 and 5) were reported as 100·AE² instead of 100·AE, because of a bug in the script that generated the paper's tables. The AE definition (Eq. 31.4) and the AE computed during training are correct, and this codebase reports AE as defined, i.e. 100·AE. The demonstrator models (Table 31.1, last row; preprint Table 2) are not affected. Neither are mAP, PX, EE, AAP or the ablation losses.

Squaring is monotonic on [0, 1], so the ranking of the configurations by AE and the comparative conclusions drawn from it are unchanged. The absolute AE values are higher than published, however, and the published table understates the gap between the demonstrator model and the other configurations: the demonstrator's AE (41.28%) is *lower* than that of the Base Configuration (45.7%), not higher.

Corrected AE values, recomputed from the original training logs (final epoch; mean ± standard deviation over three trials):

| Configuration | Table | Published AE (%) | Corrected AE (%) |
| --- | --- | ---: | ---: |
| Base Configuration | 31.1 / P3 | 20.9 ± 0.40 | 45.7 ± 0.43 |
| Few Prototypes | 31.1 / P3 | 20.7 ± 0.34 | 45.5 ± 0.38 |
| Sparsemax | P3 | 22.6 ± 0.91 | 47.0 ± 0.36 ¹ |
| Argmax | 31.1 / P3 / P5 (100%) | 27.9 ± 0.43 | 52.9 ± 0.41 |
| Strong Alignment (8.0) | 31.1 / 31.2 / P3 / P4 | 14.4 ± 0.78 | 38.0 ± 1.03 |
| No alignment (0.0) | 31.2 / P4 | 96.9 ± 0.61 | 98.4 ± 0.31 |
| Very low alignment (0.1) | 31.2 / P4 | 45.0 ± 1.50 | 67.0 ± 1.12 |
| Low alignment (0.5) | 31.2 / P4 | 24.3 ± 0.45 | 49.3 ± 0.46 |
| Medium alignment (2.0) | 31.2 / P4 | 17.2 ± 0.24 | 41.5 ± 0.29 |
| Argmax frequency 0% | P5 | 20.1 ± 0.48 | 44.8 ± 0.54 |
| Argmax frequency 25% | P5 | 20.5 ± 0.75 | 45.3 ± 0.82 |
| Argmax frequency 50% | P5 | 22.5 ± 0.19 | 47.4 ± 0.20 |
| Argmax frequency 75% | P5 | 25.1 ± 0.35 | 50.1 ± 0.35 |

"31.x" refers to the chapter's tables and "P*n*" to the preprint's.
¹ Two of the three Sparsemax trials have complete logs; the value is their mean.

## License

Licensed under the Apache License, Version 2.0. See [APACHE_LICENSE](APACHE_LICENSE).
