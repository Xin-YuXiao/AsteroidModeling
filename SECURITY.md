# Security Policy

## Supported Versions

Security and integrity fixes are applied to the active development branch (`main`) of
[Xin-YuXiao/AsteroidModeling](https://github.com/Xin-YuXiao/AsteroidModeling).

| Version / Branch | Supported |
|---|---|
| `main` (latest) | Yes |
| Older snapshots / tags | No |

## Reporting a Vulnerability

If you discover a security issue (for example, unsafe deserialization, shell injection in data-preparation or
benchmark scripts, supply-chain issues in pinned dependencies, or accidentally exposed credentials), **please do not
open a public GitHub issue**.

Instead, report it privately via one of the following channels:

1. **GitHub Private Vulnerability Reporting** (preferred): use the **Security &rarr; Advisories &rarr; Report a
   vulnerability** workflow on the repository page.
2. **Email:** contact the corresponding author at [hefei@mail.iggcas.ac.cn](mailto:hefei@mail.iggcas.ac.cn) with
   `[SECURITY] AsteroidModeling` in the subject line.

Please include a clear description of the issue, reproduction steps, affected file paths, and any suggested mitigation.
We aim to acknowledge reports within 5 business days and coordinate a fix before public disclosure.

## Credential &amp; Environment Hygiene

- **Never commit secrets or local machine details.** Do not include API tokens, SSH keys, cluster hostnames, or
  personal paths in commits, pull requests, issue logs, or `benchmark/env.local.sh` (which is excluded from Git;
  use [`benchmark/env.example.sh`](benchmark/env.example.sh) as a template).
- **Model checkpoints (`*.pt`, `*.pth`):** PyTorch checkpoints saved by `train.py` (`phot.pt`, `chkpnt*.pth`) use
  `torch.load`. Only load checkpoints produced by your own runs or obtained from verified project archives (e.g., the
  official Zenodo release upon publication).

## Data Provenance &amp; Third-Party Code

- **Mission data:** All spacecraft imagery, SPICE kernels, and reference shape models are downloaded directly by the
  user from official public planetary archives (JAXA DARTS, NASA PDS Small Bodies Node, NASA NAIF); none are
  redistributed in this repository.
- **Third-party baselines &amp; submodules:** Git submodules (`submodules/diff-surfel-rasterization`,
  `submodules/simple-knn`) and benchmark baselines in [`benchmark/README.md`](benchmark/README.md) are referenced at
  explicitly pinned upstream commits. Review third-party repositories before executing setup scripts in shared or
  privileged environments.
