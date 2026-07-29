<!--
SPDX-FileCopyrightText: 2026 bartzbeielstein
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Releasing spotoptim

Releases are cut by hand from a developer machine. There is no CI: the
`Makefile` at the repository root is the entire pipeline, and `make verify` is
the gate that the retired GitHub Actions workflows used to provide.

## Prerequisites

* `uv` (the whole Python toolchain runs through `uv run` / `uvx`)
* Quarto CLI — `1.9.38`, the version recorded in the `Makefile` (`make doc`
  warns on a mismatch)
* An ssh key for `bartz@advm1.gm.fh-koeln.de` (documentation host)
* A PyPI API token in `~/.pypirc`. The project previously published through a
  GitHub Trusted Publisher (OIDC); that path died with the workflows, so uploads
  now authenticate with a token.

## Before you start

```sh
git fetch --prune --tags        # tags decide the version and the changelog range
git status                      # must be clean; `make release` refuses otherwise
```

Check the latest tag against `version` in `pyproject.toml`. This repository had
**no tags at all** after the GitLab migration — semantic-release had pushed them
to the now-archived GitHub repo, and they did not come across. `v3.3.1` was
created by hand as the baseline so `git-cliff` has a range to work from. If
`git describe --tags --abbrev=0` is ever behind `pyproject.toml` again, fix the
tags before releasing, or the generated changelog section will cover the wrong
range.

## Cutting a release

The version is chosen by you; nothing derives it from commit messages any more.
Conventional Commits still matter — `git-cliff` groups the changelog by them.

```sh
make verify                     # optional: release runs it too, this just fails faster
make release VERSION=3.4.0
```

`make release` refuses to proceed unless `VERSION` is `X.Y.Z`, the working tree
is clean, you are on `main`, and the tag `v3.4.0` does not already exist. It
then runs the full `verify` gate, writes the version into `pyproject.toml` via
`scripts/update_version.py --set`, relocks (`uv.lock` is committed and carries
the version), and prepends a generated section to `CHANGELOG.md`.

**It stops there, without committing.** Read the generated changelog section —
this is the review step that replaces the automated release notes. Edit it by
hand if a commit message reads poorly; the file is yours now.

```sh
git diff                        # read the CHANGELOG section and the version bump
make release-commit VERSION=3.4.0
```

That commits (`chore(release): 3.4.0`), creates an annotated tag `v3.4.0`, and
pushes both to GitLab.

The documentation version needs no separate step: `version_config.py` runs as a
Quarto pre-render hook and reads the version from the installed distribution, so
it follows `pyproject.toml` automatically.

## Publishing

```sh
make build                      # wheel + sdist in dist/
TWINE_REPOSITORY=testpypi make publish   # rehearsal, first time or when unsure
make publish                    # the real upload
make doc-publish                # render and rsync the site to advm1
```

## What is no longer produced

The GitLab migration ended several CI-only guarantees. They are gone, not
relocated, and the documentation should not claim otherwise:

* **CodeQL** and **OpenSSF Scorecard** scans, and their README badges.
* **GitLab SAST and Secret Detection.** `.gitlab-ci.yml` pulled in GitLab's
  `Security/SAST` and `Security/Secret-Detection` templates. It was the only
  pipeline that would still have run on the new origin, and it was retired
  deliberately along with everything else.
* **Codecov** reporting. Coverage is still enforced locally: `fail_under = 68`
  in `[tool.coverage.report]` fails `make test` below the floor.
* **The nightly full-suite run.** `ci.yml` ran the complete suite (including
  `@pytest.mark.slow`) on a 03:17 UTC schedule; PRs only ran the fast subset.
  Locally, `make test` *is* the full suite — `make test-fast` is the subset —
  so the slow tests now run whenever you run the gate, and never otherwise.
* **Clean-room Linux verification.** Tests now run only on the maintainer's
  machine — one Python version, one platform.
* **PyPI Trusted Publisher (OIDC)** uploads, replaced by an API token.
* **No SBOM.** Unlike `spotforecast2` and `spotforecast2-safe`, this project
  never produced one, and the migration did not add one. If it is wanted,
  `uv export --preview-features sbom-export --format cyclonedx1.5 --no-dev`
  is the whole of it.

`.pre-commit-config.yaml` survives and is now the only automated enforcement
anywhere in the project: `ruff` and `black --check` on commit, and the fast test
suite on push. Install it once per clone:

```sh
uv run pre-commit install --hook-type pre-push --hook-type pre-commit
```

## Never yank

`spotoptim==0.12.8` is pinned by the public leaderboard reproduction ZIP. Do not
remove it (or `spotforecast2-safe==18.1.0` / `spotforecast2==5.1.1`) from PyPI.
This constraint is independent of how releases are cut.
