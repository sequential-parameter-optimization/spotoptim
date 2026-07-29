# Security Policy

## Supported Versions

Security fixes are applied to the current release line only. `spotoptim` uses
semantic versioning, and there is no long-term-support branch: the latest
version on [PyPI](https://pypi.org/project/spotoptim/) is the supported one.
Older releases are never patched in place — upgrade instead.

| Version | Supported |
| ------- | --------- |
| latest release | :white_check_mark: |
| anything older | :x: |

Published releases are never yanked, so a pinned build keeps resolving. In
particular `spotoptim==0.12.8` is pinned by the public leaderboard reproduction
ZIP and must remain installable.

## Reporting a Vulnerability

Please do **not** open a public issue for security-related bugs.

Report privately by email to **thomas.bartz-beielstein@th-koeln.de**, or open a
*confidential* issue on
[GitLab](https://gitlab.git.nrw/thk-f10/spotsevenlab/spotoptim/-/issues/new)
(tick "This issue is confidential").

GitHub's Private Security Advisory flow is no longer available: the GitHub
repository is archived and development moved to GitLab.

### Response process

* Acknowledgement of receipt within 48 hours.
* A follow-up with a remediation plan if the report is accepted.
* A timeline for the fix and a coordinated disclosure date.

## Dependency surface

The base install is deliberately small: `numpy`, `scipy`, `scikit-learn`,
`pandas`, `tabulate`, `dill`. Everything heavier is an opt-in extra, so a
deployment only carries what it asks for:

| Extra | Pulls in |
| ----- | -------- |
| `torch` | `torch`, `tensorboard`, `torchmetrics` (CPU wheels via the pinned `pytorch-cpu` index) |
| `viz` | `matplotlib`, `seaborn` |
| `stats` | `statsmodels` |
| `remote` | `requests` |
| `all` | all of the above |

`dill` is used for experiment persistence. As with `pickle`, **never load a
saved experiment produced by an untrusted party** — deserialization executes
arbitrary code by design.

## What the project does and does not verify

Quality assurance runs locally — there is no CI. `make verify` runs, on the
maintainer's machine, before every push and release:

| Command | What it checks |
| ------- | -------------- |
| `make guard` | REUSE/SPDX licensing compliance |
| `make lint` | black and isort (blocking); ruff and ty (reported, not blocking) |
| `make test` | the full suite, including `@pytest.mark.slow`, with the `fail_under = 68` coverage floor |
| `make doc` | the documentation renders end to end |

`.pre-commit-config.yaml` adds the only automated enforcement that survives:
`ruff` and `black --check` on commit, and the fast test suite on push. Install
it once per clone with
`uv run pre-commit install --hook-type pre-push --hook-type pre-commit`.

**What is not provided.** The GitLab migration ended several guarantees that
only existed inside CI. They are gone, not relocated:

* CodeQL scanning and OpenSSF Scorecard reports.
* GitLab SAST and Secret Detection — `.gitlab-ci.yml` was retired along with
  the GitHub workflows.
* Codecov reporting. The coverage floor is still enforced by `make test`.
* The nightly full-suite run. `make test` *is* the full suite, but it only runs
  when someone runs it.
* Clean-room Linux verification — tests run on one workstation, one Python
  version, one platform.
* Signed release artifacts. Wheels are uploaded with `twine` and an API token;
  there is no Sigstore signature or transparency-log entry.
* An SBOM. This project has never produced one.

See [RELEASING.md](RELEASING.md) for the full release procedure.

Thank you for helping keep `spotoptim` secure.
