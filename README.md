# VesselTok: Tokenizing Vessel-like 3D Biomedical Graph Representations for Reconstruction and Generation

![](vesseltok_overview.png)

Official code for **"VesselTok: Tokenizing Vessel-like 3D Biomedical Graph Representations for Reconstruction and Generation"**, accepted at **ECCV 2026**.

- Paper: [arXiv:2603.18797](https://arxiv.org/abs/2603.18797)
- Authors: Chinmay Prabhakar, Bastian Wittmann, Tamaz Amiranashvili, Paul Büschl, Ezequiel de la Rosa, Julian McGinnis, Benedikt Wiestler, Bjoern Menze, Suprosanna Shit
- License: noncommercial research use only — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

This repository implements a two-stage pipeline for curvilinear anatomical structures (blood vessels, airways):

1. **Stage 1 — Implicit-function autoencoder**: encodes a centerline graph (with pseudo-radius) into a latent token set and decodes it back into an occupancy field, from which a graph is recovered.

2. **Stage 2 — Generative modeling on the latent space**: An EDM-style diffusion model (unconditional / category-conditional generation). Additionally, a SiT-style flow-matching model  for conditional point-cloud infilling.

Around this core, the repo also contains evaluation metrics (Chamfer/IoU/clDice, Betti-number topology errors, FID/MMD via a PointNet feature extractor, graph-property distributional comparisons), out-of-distribution (OOD) generalization checks, comparison baselines (GNN-based link prediction, heuristic graph completion, a raw-coordinate DDPM baseline), and a downstream vessel-radius prediction task.


---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Configuration System](#configuration-system)
- [Data Setup](#data-setup)
- [Stage 1: Autoencoder Training](#stage-1-autoencoder-training)
- [Stage 2a: Diffusion Model (Unconditional / Category-Conditional Generation)](#stage-2a-diffusion-model-unconditional--category-conditional-generation)
- [Stage 2b: Flow-Matching Model (Conditional Infilling)](#stage-2b-flow-matching-model-conditional-infilling)
- [Evaluation & Metrics](#evaluation--metrics)
- [Out-of-Distribution (OOD) Generalization](#out-of-distribution-ood-generalization)
- [Downstream Task: Vessel Radius Prediction](#downstream-task-vessel-radius-prediction)
- [Pretrained Checkpoints](#pretrained-checkpoints)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Repository Structure

```
.
├── environment_setup.py           # load_config() — the single entry point every script uses to load YAML config + CLI overrides
├── compute_betti_chars.py         # standalone Betti-number (b0/b1/b2) comparison between predicted and GT skeletons
├── configs/
│   ├── base_config.yaml           # local/workstation config (paths, hyperparameters for every stage)
│   └── base_config_cluster.yaml   # cluster config, auto-selected when $SLURM_JOB_USER is set
├── utils/
│   ├── dataset_utils.py           # dataset name/category dictionaries, "bad sample" filter lists
│   ├── diffusion_utils.py         # shared diffusion helpers
│   ├── file_utils.py              # I/O helpers
│   └── inference_utils.py         # shared inference helpers
├── implicit_fn_attempt/           # Stage 1: implicit-function autoencoder
│   ├── im_training/                    # train_val.py (training + inference), train_utils.py
│   ├── im_dataset/                     # dataset_factory.py + per-dataset loaders (individual_datasets/), data-split & preprocessing scripts
│   ├── im_models/                      # shape2vec.py, vessel_tok.py — the two supported autoencoder architectures
│   ├── im_metrics/                     # reconstruction metrics: clDice, Chamfer/IoU, Betti errors, PointNet-based FID/MMD
│   ├── im_ablations/                   # resolution/threshold/subsampling/graph-size ablations
│   ├── im_ood_checks/                  # OOD dataset construction + evaluation (kidney, half-scans, TopCoW)
│   ├── occ_to_graph/                   # occupancy/skeleton → graph conversion, Betti/graph-property comparison drivers
│   └── property_from_structure_prediction/  # downstream vessel-radius regression task
└── diffusion_on_implicit_fn/       # Stage 2: generative modeling on the Stage-1 latent space
    ├── run_diffusion_training.py       # EDM-style latent diffusion (unconditional / category-conditional)
    ├── edm_models.py                   # LatentArrayTransformer + EDMPrecond + EDMLoss
    ├── diffusion_utils.py              # checkpoint/output path builders, DistributionNodes (adaptive latent-count sampling)
    ├── compute_novelty.py              # memorization/novelty check vs. training set (IoU + clDice nearest-neighbor)
    ├── flow_matching_model/            # SiT-style flow-matching, built around conditional point-cloud infilling
    │   ├── train_flow_matching.py
    │   ├── hunyuan_dit.py                  # DiT backbone adapted from Tencent Hunyuan3D (non-commercial license, see THIRD_PARTY_NOTICES.md)
    │   ├── infill_atm_dataset.py           # builds/loads the fixed ATM-Infill benchmark
    │   ├── patch_creation.py               # point-cloud corruption utilities (partial/conditioning input construction)
    │   └── transport/                      # SiT ODE/SDE transport library (adapted, MIT-licensed, see THIRD_PARTY_NOTICES.md)
    └── gnn_baselines/                   # comparison baselines: raw-coordinate DDPM, GraphSAGE, SEAL, heuristic link prediction
```

---

## Installation

Validated with **Python 3.13.5**, **PyTorch 2.6.0+cu124** (CUDA 12.4, driver 580.173.02), on an **NVIDIA RTX A6000 (48GB)**. Other recent Python/CUDA combinations compatible with the pinned packages below should also work, but haven't been tested.

```bash
git clone [REPOSITORY_URL]
cd centerline_diffuse

python3.13 -m venv .venv
source .venv/bin/activate

# 1) Install torch matched to your CUDA toolkit first
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 2) Install the rest of the pinned dependencies
pip install -r requirements.txt
```

`requirements.txt` covers everything installable via a plain `pip install`. A few packages need extra care:

- **PyTorch3D** (`pytorch3d==0.7.8`) has no generic pip wheel — it must be built/installed matched exactly to your torch + CUDA version. Follow the [official PyTorch3D install instructions](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) for your platform.
- **torch-geometric / torch-cluster / torch-scatter** need wheels matched to your exact torch+CUDA build:
  ```bash
  pip install torch_geometric==2.7.0
  pip install torch_cluster==1.6.3 torch_scatter==2.1.2 \
      -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
  ```
  (adjust the `torch-2.6.0+cu124` suffix in the URL to match your installed torch/CUDA version)
- **Optional, only for specific scripts** (commented out in `requirements.txt` — install only if you run the corresponding script):
  - `sageattention` — opt-in accelerated attention in `flow_matching_model/hunyuan_dit.py`, enabled only when `USE_SAGEATTN=1` is set in the environment.
  - `mesh2sdf`, `point-cloud-utils` — only used by `implicit_fn_attempt/im_metrics/mc_sampling.py` (baseline mesh SDF precomputation for the "ShapeNet-like" baseline datasets).

### Weights & Biases

Training scripts log to [Weights & Biases](https://wandb.ai). Run `wandb login` once, or set `im_configs.wandb.wandb_mode=disabled` (and equivalently for `im_diff_configs`/`im_flow_matching`, where applicable) to log locally only.

---

## Configuration System

- If the environment variable `SLURM_JOB_USER` is set, `configs/base_config_cluster.yaml` is loaded; otherwise `configs/base_config.yaml` is loaded.
- Any command-line argument of the form `some.nested.key=value` is merged in afterward via OmegaConf and **overrides** the YAML value.

This means every example command below can be run as-is (using the YAML defaults) or with inline overrides, e.g.:

```bash
python -m implicit_fn_attempt.im_training.train_val \
    im_configs.dataset.dataset_type=combined \
    im_configs.training.epochs=20000 \
    im_configs.training.model_name=shape2vec
```

All commands below assume you run them **from the repository root**, as `python -m package.module ...` (so that the absolute imports used throughout the codebase resolve correctly), except where noted otherwise.

---

## Data Setup

Download the VesselTok data archive from Hugging Face:

```bash
pip install -U huggingface_hub

hf download chinmay55/VesselTok-data VesselTok_Data_Release.zip \
    --repo-type dataset \
    --local-dir .
```

Then extract the archive to a directory of your choice:

```bash
unzip VesselTok_Data_Release.zip -d /path/to/DATASET_BASE
```

Hereafter, we refer to the extraction directory as `DATASET_BASE`.

Point the relevant `setup.*` entries in `configs/base_config.yaml` (or `configs/base_config_cluster.yaml` when running on a SLURM cluster) to the corresponding subdirectories under `DATASET_BASE`. For example:

```yaml
ALL_CENTERLINES_PATH: /path/to/DATASET_BASE/all_centerlines
```

The `RELEASE_README.txt` included in the archive documents the mapping between the released directories and the corresponding configuration keys.

The release contains data derived from ATM'22, AIIB23, AeroPath, CoSTA, PARSE 2022, HiPaS, Pulmonary_AV, TopCoW, and a kidney vasculature volume. Users should follow the citation and usage terms of each original dataset when using the corresponding derived data.


The train/val/test/all split pickle files for the `atm` and `combined` dataset types are already committed under
`implicit_fn_attempt/im_dataset/individual_datasets/` (`{split}_atm_files.pkl`,
`{split}_combined_files.pkl`), so you can go straight to [Stage 1](#stage-1-autoencoder-training) after
setting up `DATASET_BASE`.

(Optional) To regenerate these splits, or to produce splits for another `dataset_type` (`pulmonary`,
`hipas`, `aiib`, `aero`, `expand`, `costa`):

```bash
python -m implicit_fn_attempt.im_dataset.create_centerline_data_splits
```

This creates the reproducible 75/10/15 train/val/test split (seeded) per dataset, plus a "combined"
split, and pickles the file lists to `implicit_fn_attempt/im_dataset/individual_datasets/`. (Also
optional, for training speed: run `implicit_fn_attempt/im_metrics/mc_sampling.py` to precompute query
points at a different resolution, or to prepare the mesh-based baseline dataset variant. Then, set `im_configs.training.use_precomputed_gt_distance=True`)

---

## Stage 1: Autoencoder Training

Trains the implicit-function autoencoder that maps a centerline graph to a latent token set and back to an occupancy field.

```bash
python -m implicit_fn_attempt.im_training.train_val \
    im_configs.dataset.dataset_type=combined \
    im_configs.training.model_name=shape2vec \
    im_configs.model.model_type=kl_d256_m512_l4 \
    im_configs.training.epochs=20000
```

Key config knobs (`im_configs.*` in `configs/base_config.yaml`):

- `dataset.dataset_type`: `atm` or `combined` are ready to use out of the box (split files included in this release). `pulmonary`, `hipas`, `aiib`, `aero`, `expand`, `costa` are also implemented in `dataset_factory.py`, but need their split files generated first — see [Data Setup](#data-setup).
- `training.model_name`: `shape2vec` or `vessel_tok` — selects which module in `implicit_fn_attempt/im_models/` supplies `model.model_type`.
- `training.is_baseline`: `True` switches to the mesh-based ("ShapeNet-like") baseline dataset/pipeline instead of the graph-based one.

**Outputs:**
- Checkpoints under `im_configs.training.ckpt_loc/occupancy/{model_type}/{dataset_name}/...` (`model_epoch_{N}.pth`, `best_model.pth`, `last.pth`).
- Periodic evaluation point clouds/skeletons/NIfTI volumes under `im_configs.training.result_save_dir/...`.
- Metrics (train/val loss, accuracy, Chamfer/IoU/clDice) logged to Weights & Biases.

### Inference / test-set evaluation

After training, open `implicit_fn_attempt/im_training/train_val.py`, comment out the `main()` call and uncomment the `inference()` call at the bottom of the file, then re-run the same command. This writes reconstructions to `.../test_check/epoch_inference/` and prints final Chamfer/IoU/clDice test metrics.

---

## Stage 2a: Diffusion Model (Unconditional / Category-Conditional Generation)

An EDM-style (Karras et al.) diffusion model trained on the frozen Stage-1 latent space.

**Prerequisite:** a trained Stage-1 checkpoint. By default the diffusion trainer loads `im_diff_configs.training.im_model_checkpoint_name` (default `"best_model.pth"`) from the Stage-1 checkpoint directory implied by `im_configs.training.ckpt_loc` and the current `model_type`/`dataset_type`.

```bash
python -m diffusion_on_implicit_fn.run_diffusion_training \
    im_diff_configs.training.epochs=16000 \
    im_diff_configs.model.model_type=kl_d256_m512_l4_d24_edm
```

**Outputs:**
- Diffusion checkpoints under `im_diff_configs.training.ckpt_loc/{model_type}/{im_ckpt_dir}/diff_model_epoch_{N}.pth`.
- Periodic conditional (per-anatomy-category) generated point clouds/meshes under `im_diff_configs.training.result_save_dir/...`.

### Sampling / inference

Open `diffusion_on_implicit_fn/run_diffusion_training.py`, comment out the `main()` call and uncomment the `inference()` call at the bottom of the file, then re-run the same command to generate samples from a trained diffusion checkpoint.

---

## Stage 2b: Flow-Matching Model (Conditional Infilling)

A separate generative pipeline (SiT-style flow-matching, `transport/`) built specifically for **conditional point-cloud infilling** (completing a partial vessel/airway scan), using the same frozen Stage-1 autoencoder.

### Step 1 — Build the fixed ATM-Infill benchmark (once)

```bash
python -m diffusion_on_implicit_fn.flow_matching_model.infill_atm_dataset
```

This calls `prepare_incomplete_pc_samples()`, which writes a fixed set of partial ATM point clouds to `setup.ATM_INFILL_DATASET_DIR` — it will raise an error if that directory already exists (to avoid silently overwriting the benchmark).

### Step 2 — Train the flow-matching model

```bash
python -m diffusion_on_implicit_fn.flow_matching_model.train_flow_matching \
    im_flow_matching.training.epochs=10000 \
    im_flow_matching.training.num_gpus_to_use=1
```

Training is DDP-enabled (`num_gpus_to_use=-1` for all visible GPUs); it currently trains on the ATM dataset specifically, conditioned on partial point clouds constructed on-the-fly via `patch_creation.batch_drop_knn_neighborhood`.

---

## Evaluation & Metrics

| Metric | Script | Notes |
|---|---|---|
| Chamfer distance, IoU, clDice (reconstruction) | `implicit_fn_attempt/im_metrics/compute_recons_metric.py` | `python -m implicit_fn_attempt.im_metrics.compute_recons_metric` — set `model_name` at the top of `__main__` to match what you trained. |
| FID / MMD / COV (PointNet features) | `implicit_fn_attempt/im_metrics/train_point_net.py` then `implicit_fn_attempt/im_metrics/compute_fid_using_point_net.py` | First train the PointNet classifier (uncomment the `main()` call in `train_point_net.py`'s `__main__`), which saves `best_point_net_model.pth` to `setup.GRAPH_POS_CACHE_DIR`. Then run `compute_fid_using_point_net.py` (edit the hardcoded generated-samples directory at line 589). |
| Graph-property distributions (edge length, degree, tortuosity, ...) | `implicit_fn_attempt/occ_to_graph/graph_property_comparison.py` | Edit the hardcoded `base_dir` at line 505. |
| Betti-number MMD/COV | `implicit_fn_attempt/occ_to_graph/metric_computation_mmd.py` | Edit the `EXPERIMENTS` list at the top of the file (marked "EDIT THIS SECTION ONLY"), then `python -m implicit_fn_attempt.occ_to_graph.metric_computation_mmd`. |

---

## Out-of-Distribution (OOD) Generalization

Evaluates generalization to anatomy the model was not trained on (a large kidney vasculature graph, plus "half-scan" splits of in-distribution anatomies).

1. **Crop and render GT chunks** (edit the hardcoded source path at `implicit_fn_attempt/im_ood_checks/create_ood_kidney_chunks.py:9-11` first):
   ```bash
   python -m implicit_fn_attempt.im_ood_checks.create_ood_kidney_chunks
   ```
2. **Run the trained model on the chunks.** `evaluate_ood_generalization.py`'s `__main__` currently calls `baseline_inference(dataset_name="kidney")` by default — edit it to call `inference(...)` instead if you want the non-baseline model.
   ```bash
   python -m implicit_fn_attempt.im_ood_checks.evaluate_ood_generalization
   ```
3. **Stitch chunks back into one volume** (edit `BASE_PATH` at `implicit_fn_attempt/im_ood_checks/integrate_kidney_chunks.py:22`):
   ```bash
   python -m implicit_fn_attempt.im_ood_checks.integrate_kidney_chunks
   ```
4. **Quantitative Betti-based comparison**: `evaluate_ood_reconstruction_performance(dataset_name, method_name)` in `implicit_fn_attempt/occ_to_graph/skeleton_to_graph.py` — this file's `__main__` requires manually uncommenting the relevant function call.

For other OOD variants ("half-scan" splits of TopCoW/ATM/CoSTA), see `implicit_fn_attempt/im_ood_checks/create_ood_samples.py`, which is controlled by a module-level `DATASET_NAME` constant and has `crate_half_sets()` / `get_top_cow_samples()` commented out in `__main__` by default.

---

## Downstream Task: Vessel Radius Prediction

Predicts per-edge vessel radius from graph structure alone, in `implicit_fn_attempt/property_from_structure_prediction/`.

1. **Train** (uncomment the training call in `train_radius_predictor.py`'s `__main__`):
   ```bash
   python -m implicit_fn_attempt.property_from_structure_prediction.train_radius_predictor
   ```
   Trains one model per anatomical category, saving to `radius_pred_configs.training.ckpt_loc/best_model_{category}.pth`.
2. **Run inference on arbitrary graphs** (edit the hardcoded source directories at `run_radius_predictor_on_arbitray_graphs.py:115-127`):
   ```bash
   python -m implicit_fn_attempt.property_from_structure_prediction.run_radius_predictor_on_arbitray_graphs
   ```
3. **Compare predicted vs. GT radius distributions** against the output of step 2 (edit hardcoded directories at `radii_distr_comparison.py:515-519`):
   ```bash
   python -m implicit_fn_attempt.property_from_structure_prediction.radii_distr_comparison
   ```

---

## Pretrained Checkpoints

Pretrained Stage-1 autoencoder checkpoints (`best_model.pth` and `last.pth` for each) are available in the [VesselTok Hugging Face release](https://huggingface.co/datasets/chinmay55/VesselTok-data) under the `checkpoints/` directory, for both supported architectures — trained on the `combined` dataset:
- `checkpoints/shape2vec/` — the baseline (mesh-based) variant (`is_baseline: True`)
- `checkpoints/vessel_tok/` — the main graph-based method (`is_baseline: False`)

To download them:

```bash
hf download chinmay55/VesselTok-data \
    --repo-type dataset \
    --include "checkpoints/**" \
    --local-dir .
```

The download is a **flat** layout (`checkpoints/shape2vec/best_model.pth`, `checkpoints/vessel_tok/best_model.pth`, ...), but `get_checkpoint_dir()` in `implicit_fn_attempt/im_training/train_utils.py` expects checkpoints nested by model type, dataset, and baseline/augmentation status. Let `CKPT_DIR` denote whatever you set `im_configs.training.ckpt_loc` (or the cluster-config equivalent) to, and move the downloaded files into:

```text
CKPT_DIR/occupancy/kl_d256_m512_l4_shape2vec/combined/baseline/     <- checkpoints/shape2vec/*.pth
CKPT_DIR/occupancy/kl_d256_m512_l4_vessel_tok/combined/with_aug/    <- checkpoints/vessel_tok/*.pth
```

With `configs/base_config.yaml`'s current defaults (`model_name: vessel_tok`, `dataset_type: combined`, `is_baseline: False`), [Stage 1 inference](#inference--test-set-evaluation) will pick up the `vessel_tok` checkpoint with no config overrides needed. To evaluate the `shape2vec` checkpoint instead, override `im_configs.training.model_name=shape2vec im_configs.training.is_baseline=True`.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{prabhakar2026vesseltok,
  title     = {VesselTok: Tokenizing Vessel-like 3D Biomedical Graph Representations for Reconstruction and Generation},
  author    = {Prabhakar, Chinmay and Wittmann, Bastian and Amiranashvili, Tamaz and B{\"u}schl, Paul and de la Rosa, Ezequiel and McGinnis, Julian and Wiestler, Benedikt and Menze, Bjoern and Shit, Suprosanna},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  note      = {arXiv:2603.18797}
}
```

*(Please cross-check this entry against the final ECCV proceedings citation once available — page/editor fields are not yet known.)*

---

## License

This repository is released for **noncommercial research and academic use only**, under a [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE). Portions of the code are adapted from third-party projects under their own licenses, including a non-commercial license from Tencent Hunyuan3D that is stricter than the terms above for those specific files — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full breakdown.

---

## Acknowledgements

This codebase adapts components from:
- [Tencent Hunyuan3D](https://github.com/Tencent-Hunyuan) (DiT backbone, `flow_matching_model/hunyuan_dit.py`)
- [SiT](https://github.com/willisma/SiT) (flow-matching transport library and transformer backbone)

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full license details.
