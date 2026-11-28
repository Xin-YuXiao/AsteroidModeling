# Reproducing PCGS

Run commands from the repository root after completing [installation](../README.md#installation). The reported runs use one NVIDIA A100. Dependencies are specified in [environment.yml](../environment.yml) and [data/requirements.txt](../data/requirements.txt).

### Pinned Git Submodules
| Submodule path | Upstream repository | Pinned commit |
|---|---|---|
| `submodules/diff-surfel-rasterization` | `https://github.com/hbb1/diff-surfel-rasterization.git` | `e0ed020` (`e0ed0207b3e0669960cfad70852200a4a5847f61`) |
| `submodules/simple-knn` | `https://gitlab.inria.fr/bkerbl/simple-knn.git` | `f155ec0` (`f155ec04131cb579f53443a06879d37115f4612f`) |

## Data preparation

All spacecraft images, SPICE kernels, and mission shape models are public archival products; no mission data are
redistributed in this repository. Exact frame lists and train/test splits are tracked under `data/lists/`.

| Campaign key | Body & instrument | Observation dates (UTC) | Frames (train/test) | Phase angle | Reference shape model | Public archive |
|---|---|---|---|---|---|---|
| `ryugu_7deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2019 Jan 15 | 60 (1 × 50/10) | 7.1–7.3° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `itokawa` | Itokawa · Hayabusa AMICA (v-band DN) | 2005 Sep 29 – Oct 2 | 60 (3 × 50/10) | 9.3–10.4° | SPC, Gaskell et al. (2008), 3.1M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa/) |
| `ryugu_19deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2018 Jul 10 | 60 (3 × 50/10) | 18.5–18.7° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `ryugu_40deg` | Ryugu · Hayabusa2 ONC-T (v-band L2c) | 2018 Aug 31 | 48 (2 × 40/8) | 39.9–40.3° | SfM-MVS, Watanabe et al. (2019), 3.0M facets | [JAXA DARTS](https://data.darts.isas.jaxa.jp/pub/hayabusa2/) |
| `bennu` | Bennu · OSIRIS-REx MapCam (pan L2 *I/F*) | 2018 Nov 30 – Dec 13 | 60 (3 × 50/10) | 26.1–59.9° | OLA v21 laser altimetry, Seabrook et al. (2022), 3.15M facets | [NASA PDS SBN / SBIB](https://sbib.psi.edu/) |

### Bennu reference model
Before running `prepare_data.sh bennu`, manually download:
- File: `g_00880mm_alt_obj_0000n00000_v021.obj` (0.88 m mean edge length, km, `IAU_BENNU` body-fixed frame)
- Destination path: `datasets/bennu/shape/g_00880mm_alt_obj_0000n00000_v021.obj` (or `$PCGS_DATA/bennu/shape/`)

`scripts/prepare_data.sh bennu` verifies this file's presence and exits with an informative message if missing.

### Preparing All Five Campaigns
```bash
conda activate pcgs-data
for c in itokawa ryugu_7deg ryugu_19deg ryugu_40deg bennu; do
  bash scripts/prepare_data.sh "$c"
done
```
Each invocation downloads the archival frames and NAIF SPICE kernels, computes SPICE poses and solar vectors, runs
COLMAP SIFT matching and bundle adjustment (fixed pinhole intrinsics, SPICE-aligned metric body-fixed frame), builds
sunlit foreground masks and evaluation-only `frame_to_ref.json` transforms, checks exact parity against `data/lists/`,
and prints `SCENE_OK` when the frame and split lists match.

---

## Running experiments

```bash
conda activate pcgs
bash scripts/run_campaign.sh itokawa 0 0
bash scripts/reproduce_paper.sh 0
```

The 12 PCGS runs use three splits each for Itokawa, Ryugu 19° and Bennu, two splits for Ryugu 40° and one for Ryugu 7°. Set `ALL_SPLITS=1` to run all 15 splits.

| Variable | Purpose |
|---|---|
| `PCGS_DATA` | Prepared data directory (default `datasets/`) |
| `PCGS_OUTPUT` | Output directory (default `output/`) |
| `TAG` | Run name (default `pcgs`) |
| `DROP_FLAGS` / `EXTRA_FLAGS` | Remove or append training flags |
| `EVAL_ALL=1` | Evaluate raw and pre-smoothing meshes as well |

Stages with existing outputs are skipped. Use a new run tag when changing settings.

### Outputs

Under `output/itokawa/pcgs_s0/`:

| File | Content |
|---|---|
| `point_cloud/iteration_30000/point_cloud.ply` | Trained surfels |
| `phot.pt` | Photometric checkpoint |
| `test/ours_30000/` | Held-out renders |
| `mesh_mvpoisson_fairoff.ply` | Extracted mesh in body-fixed coordinates (km) |
| `mesh_mvpoisson_fairoff_sfm_t20.ply` | Evaluation mesh |
| `table_mesh_mvpoisson_fairoff_sfm_t20.json` | Geometric metrics |
| `nvs_table.json` | Novel-view metrics |

## Individual stages

### Standalone Training

[`scripts/run_campaign.sh`](../scripts/run_campaign.sh) sources campaign-specific settings from [`configs/`](../configs/). To run training directly:

```bash
S=datasets/itokawa/scene_split0
export OBJECT_EXTENT=$(python -c "import numpy as np; p=np.loadtxt('$S/sparse/0/points3D.txt', usecols=(1,2,3), comments='#'); print(round(1.1*np.percentile(np.linalg.norm(p,axis=1),99),5))")

python train.py -s "$S" -m output/itokawa/pcgs_s0 --eval \
  --depth_ratio 1 --lambda_mask 0.05 --sun_shading --sh_degree 0 --lambda_mv 0.15 --mv_mode ncc --pixfix \
  --limb_halfmax --lambda_albedo_tv 0.1 --tv_max_phase 15 --cast_shadows --shadow_slope 1.0 \
  --shadow_gate 0.9 --shadow_min_phase 15 --sil_night
```

`OBJECT_EXTENT` (km) replaces the camera-ring radius that 2DGS uses to scale densification and position learning rates (spacecraft ranges are ~30&times; larger than the asteroid radius). `train.py` exits if PCGS options are passed without `OBJECT_EXTENT`, and defaults the PCGS-specific flags to `off`.

<details>
<summary>Full CLI Flag Reference (verified against <code>arguments/__init__.py</code> &amp; <code>configs/*.sh</code>)</summary>

<br>

| Flag | Description | Default | Paper (`configs/*.sh`) |
|---|---|---:|---:|
| `--sun_shading` | Albedo &times; lunar-Lambert shading under SPICE Sun from `--shading_from_iter` (`3000`) | off | on |
| `--sh_degree` | Spherical-harmonic degree (`0` = view-independent scalar albedo; 2DGS flag) | `3` | `0` |
| `--depth_ratio` | Surfel depth blend (`1` = median termination depth; 2DGS flag) | `0.0` | `1` |
| `--lambda_mask` | Silhouette binary cross-entropy weight | `0.0` | `0.05` |
| `--limb_halfmax` | Refine silhouette target to 50% crossing of blurred limb | off | on |
| `--sil_night` | Zero silhouette weight in directional night-side band beyond terminator | off | on |
| `--lambda_mv`, `--mv_mode` | Plane-warped 7&times;7 multi-view NCC loss weight &amp; mode from `--mv_from_iter` (`7000`) | `0.0`, `ncc` | `0.15`, `ncc` |
| `--lambda_albedo_tv`, `--tv_max_phase` | Isotropic albedo TV weight applied to views with phase `&lt; tv_max_phase` (deg) | `0.0`, `180.0` | `0.1`, `15` |
| `--cast_shadows` | Enable virtual Sun-view cast-shadow map from `--shadow_from_iter` (`3000`) | off | on |
| `--shadow_slope`, `--shadow_gate`, `--shadow_min_phase` | Slope-scaled bias factor, brightness darkness gate, minimum phase angle (deg) | `0.0`, `0.0`, `0.0` | `1.0`, `0.9`, `15` |
| `--shadow_res`, `--shadow_bias_m`, `--shadow_tau_m` | Virtual Sun-view resolution (px), constant depth bias (m), sigmoid edge softness (m) | `1024`, `3.0`, `0.5` | defaults |
| `--pixfix` | Align rasteriser principal point &amp; depth lifting to COLMAP pixel-centre convention | off | on |

</details>

<details>
<summary>Running Variants &amp; Leave-One-Out Ablations (<code>DROP_FLAGS</code> / <code>EXTRA_FLAGS</code> / <code>TAG</code>)</summary>

<br>

[`scripts/run_campaign.sh`](../scripts/run_campaign.sh) supports removing boolean switches with `DROP_FLAGS`, overriding or appending arguments with `EXTRA_FLAGS`, and naming output runs with `TAG`:

```bash
# Without the night-side terminator band (Bennu ablation)
DROP_FLAGS=--sil_night TAG=pcgs_noband bash scripts/run_campaign.sh bennu 0 0

# Without multi-view NCC loss
EXTRA_FLAGS="--lambda_mv 0" TAG=pcgs_nomv bash scripts/run_campaign.sh itokawa 0 0

# Reverting to unconstrained 2DGS spherical harmonics (view-dependent colour)
DROP_FLAGS="--sun_shading --cast_shadows" EXTRA_FLAGS="--sh_degree 3 --lambda_albedo_tv 0" \
  TAG=pcgs_sh3 bash scripts/run_campaign.sh itokawa 0 0
```

</details>

### Mesh Extraction &amp; Decomposition

```bash
M=output/itokawa/pcgs_s0; S=datasets/itokawa/scene_split0   # with OBJECT_EXTENT exported as above
python pcgs/render_views.py -s "$S" -m "$M" --sun_shading   # held-out views -> test/ours_30000/
python extraction/mvfuse.py -s "$S" -m "$M"                 # -> mesh_mvpoisson.ply & mesh_mvtsdf.ply
python extraction/fair_holes.py "$M"                        # -> mesh_mvpoisson_fair.ply
python extraction/offset_to_sfm.py "$S" "$M/mesh_mvpoisson_fair.ply" "$M/mesh_mvpoisson_fairoff.ply"
```

- [`extraction/mvfuse.py`](../extraction/mvfuse.py) retains median depths confirmed by &ge;3 of 6 neighbouring training views (`3&deg;&ndash;40&deg;` apart) within `1.5 m` and runs depth-11 screened Poisson meshing (`mesh_mvpoisson.ply`) alongside a 1 m-voxel TSDF (`mesh_mvtsdf.ply`).
- [`extraction/fair_holes.py`](../extraction/fair_holes.py) re-solves vertices farther than `2 m` from the TSDF surface (plus two mesh rings) as a discrete biharmonic membrane without altering watertight topology.
- [`extraction/offset_to_sfm.py`](../extraction/offset_to_sfm.py) shifts the surface along area-weighted vertex normals by the median signed distance to SfM tie points (reprojection residual &le;1 px).
- **`mesh_mvpoisson_fairoff.ply`** is the extracted PCGS shape model.
- [`pcgs/decompose.py`](../pcgs/decompose.py) exports observed image, rendered prediction, albedo, lunar-Lambert shading $\Phi$, normals, and opacity for diagnostic figures (Fig. 1).

### Shared Evaluation Protocol

For the PCGS mesh:

```bash
SC=datasets/itokawa/scene; MESH="$M/mesh_mvpoisson_fairoff"
python evaluation/align_to_sfm.py "$SC" "$MESH.ply" "${MESH}_sfm.ply"
python evaluation/smooth_mesh.py "${MESH}_sfm.ply" "${MESH}_sfm_t20.ply" 20
python evaluation/eval_mesh.py --rec "${MESH}_sfm_t20.ply" --ref datasets/itokawa/ref_mesh_km.ply \
  --out "$M/table_mesh_mvpoisson_fairoff_sfm_t20.json" --keep-largest \
  --frame-tf "$SC/frame_to_ref.json" --align similarity frame --samples 1000000
python evaluation/nvs_metrics.py --run "$M" --device cuda
```

Neither extraction nor tie-point alignment touches any reference model. Evaluation registers every reconstruction using one shared SfM-to-reference similarity transform per image set (`--align frame`) and computes one-sided vertex errors (Mean, RMSE), symmetric 10<sup>6</sup>-sample surface metrics (Chamfer, F@1m, normal angle), enclosed volume error, and gain-/offset-matched held-out PSNR/SSIM/LPIPS. Pass `EVAL_ALL=1` to `scripts/run_campaign.sh` to additionally evaluate the raw and pre-smoothing meshes (Table 2 of the manuscript).

---

## Validation

Use the [supplementary tables](../supplementary/README.md) to compare results. CPU tests, linting and syntax checks are defined in [checks.yml](../.github/workflows/checks.yml).

```bash
python docs/check_docs.py
```

Training took 17–47 min on one A100 in the reported experiments, excluding mesh extraction and evaluation. Prepared datasets and 12 PCGS runs occupy approximately 20 GB.

## Troubleshooting

- **`undefined symbol: iJIT_NotifyEvent` on `import torch`:** PyTorch 2.1 builds from the `pytorch` channel break with `mkl >= 2024.1`. Keep `mkl=2023.1.0` as pinned in [`environment.yml`](../environment.yml).
- **`No module named pkg_resources` when compiling CUDA extensions:** Keep `setuptools<70` (pinned in [`environment.yml`](../environment.yml)) because PyTorch 2.1 `cpp_extension` imports `pkg_resources`.
- **Submodule compilation fails or targets the wrong CUDA version:** Export `CUDA_HOME=/usr/local/cuda-11.8` and install with `pip install --no-build-isolation`.
- **`GLIBCXX_... not found` from OpenCV or Open3D:** Prepend the Conda environment's library directory: `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` (`scripts/run_campaign.sh` does this automatically).
- **`Address already in use` when launching parallel runs:** `train.py` opens a GUI viewer port; pass a unique `--port` (`scripts/run_campaign.sh` assigns a random port automatically).
- **Densification explodes or reconstructed surface stays blurry:** Confirm `OBJECT_EXTENT` is exported in km (see [Training](#standalone-training)).
