# Contributing to PCGS

Thank you for your interest in contributing to **PCGS** (*Photometrically Constrained Gaussian Splatting*)! Bug
reports, documentation fixes, new spacecraft campaigns, additional benchmark baselines, and code improvements are all
welcome.

## 1. Local Development Setup

### Fast CPU environment (linting &amp; unit tests)

Matches [`.github/workflows/checks.yml`](.github/workflows/checks.yml) and runs without a GPU:

```bash
conda create -n pcgs-dev python=3.10 && conda activate pcgs-dev
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 \
            trimesh==5.2.0 open3d==0.18.0 matplotlib==3.10.9 pytest ruff==0.6.6
```

### Full GPU training environment

For training, rendering, or CUDA-extension work, use [`environment.yml`](environment.yml) (Python 3.10, PyTorch 2.1.2,
CUDA 11.8) as documented in the [README](README.md#installation).

## 2. Running Checks Before Opening a Pull Request

For changes to the README, technical reference or project page, run `python docs/check_docs.py` (Python 3.10+, no additional dependencies).

Every PR touching code runs the CPU verification suite in CI. Run the same four checks locally:

```bash
# 1. Lint PCGS modules (config in pyproject.toml: line-length=120, Python 3.10)
ruff check pcgs extraction evaluation data scripts tests benchmark

# 2. Byte-compile all Python modules (including upstream 2DGS entry points)
python -m compileall -q train.py render.py arguments gaussian_renderer scene utils \
  pcgs extraction evaluation data scripts benchmark

# 3. Validate syntax of all shell scripts
for f in scripts/*.sh data/*.sh configs/*.sh benchmark/*.sh benchmark/baselines/*.sh; do
  bash -n "$f"
done

# 4. Run CPU unit tests
python -m pytest -q
```

## 3. Adding a New Spacecraft Campaign

To add a new asteroid or small-body mission dataset:

1. **Downloader:** Add `data/fetch_<campaign>.sh` pulling archival images and SPICE kernels only from official public
   mission archives (e.g., JAXA DARTS, NASA PDS Small Bodies Node, ESA PSA, NASA NAIF). Never commit raw images,
   kernels, or reference meshes to Git.
2. **Scene builder:** Extend `data/build_scene.py` and `scripts/prepare_data.sh` to generate the COLMAP text model,
   `meta.json` (body-fixed SPICE Sun vectors and phase angles), lit masks, three deterministic train/test splits, and
   `frame_to_ref.json`.
3. **Frame &amp; split manifests:** Commit the plain-text frame list and split manifests under `data/lists/<campaign>/` so
   `scripts/prepare_data.sh` can verify `SCENE_OK`.
4. **Configuration:** Add `configs/<campaign>.sh` defining `DATA_DIR` and `FLAGS` (matching the unified PCGS defaults
   unless documenting a deliberate variant).

## 4. Adding a New Reconstruction Baseline

To benchmark an additional reconstruction method under the shared protocol:

1. Pin the upstream repository URL and commit hash in [`benchmark/baselines/`](benchmark/baselines/) (setup script +
   minimal split/object-extent patch that leaves the baseline's own training and meshing logic untouched).
2. Add a `<method>` branch in [`benchmark/run_method.sh`](benchmark/run_method.sh) and its target mesh mapping in
   [`benchmark/run_job.sh`](benchmark/run_job.sh).
3. Document the method key, repository, pinned commit, and extracted mesh in [`benchmark/README.md`](benchmark/README.md).

## 5. Dual-License Boundary (Important)

This repository separates MIT-licensed PCGS code from upstream 2DGS/3DGS files (see [`NOTICE.md`](NOTICE.md)):

- **MIT License ([`LICENSE`](LICENSE)):** `pcgs/`, `extraction/`, `evaluation/`, `data/`, `configs/`, `scripts/`,
  `benchmark/`, `tests/`, `docs/`, `supplementary/`.
- **Gaussian-Splatting License ([`LICENSE.md`](LICENSE.md)):** `train.py`, `render.py`, `arguments/`,
  `gaussian_renderer/`, `scene/`, `utils/`, `submodules/` (non-commercial research and evaluation).

Please keep new features, losses, priors, and helpers inside `pcgs/` (or the other MIT-licensed directories) and keep
edits to upstream 2DGS files (`train.py`, `arguments/__init__.py`, `scene/`) minimal and strictly gated by
default-off flags. New MIT-licensed Python files should include the SPDX header:

```python
# SPDX-License-Identifier: MIT
```

## 6. Pull Request Checklist

- Keep pull requests focused and concise; include a brief summary of what changed and why.
- Add or update unit tests in [`tests/test_cpu.py`](tests/test_cpu.py) for new geometry, photometry, or mask logic.
- Confirm all four checks in Section 2 pass cleanly with zero warnings.
- Never commit datasets, trained checkpoints, `.ply`/`.obj` meshes, or machine-specific files (`benchmark/env.local.sh`).
