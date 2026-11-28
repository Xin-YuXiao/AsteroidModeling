## Summary

<!-- Briefly explain what this PR changes and why. Link any related issues (e.g., Closes #123). -->

## Verification checklist

- [ ] CPU unit tests pass: `python -m pytest -q`
- [ ] Linter passes on PCGS code: `ruff check pcgs extraction evaluation data scripts tests benchmark`
- [ ] Shell syntax verified on any modified shell scripts: `bash -n <script>.sh`
- [ ] Documentation / `README.md` / `docs/` updated if CLI options, outputs, or workflows changed

## Dual-license acknowledgment

Please confirm you have checked [`NOTICE.md`](https://github.com/Xin-YuXiao/AsteroidModeling/blob/main/NOTICE.md) and understand the repository's dual-license boundary:

- [ ] Contributions to PCGS-authored paths (`pcgs/`, `extraction/`, `evaluation/`, `data/`, `configs/`, `scripts/`, `benchmark/`, `tests/`, `docs/`, `supplementary/`) are submitted under the **MIT License** ([`LICENSE`](https://github.com/Xin-YuXiao/AsteroidModeling/blob/main/LICENSE)).
- [ ] Any edits to 2DGS / 3DGS-derived files (`train.py`, `render.py`, `arguments/`, `gaussian_renderer/`, `scene/`, `utils/`, `submodules/`) remain subject to the non-commercial **Gaussian-Splatting License** ([`LICENSE.md`](https://github.com/Xin-YuXiao/AsteroidModeling/blob/main/LICENSE.md)) and preserve upstream copyright notices.
