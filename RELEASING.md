<!--
SPDX-FileCopyrightText: 2026 bartzbeielstein
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Releasing spotoptim

Releases are cut by hand from a developer machine. There is no CI: the
`Makefile` at the repository root is the entire pipeline, and `make verify` is
the gate that the retired GitHub Actions workflows used to provide.

The whole release is three `make` commands. Every git, uv and twine call is
wrapped by a target — you should never need to type one by hand. Each target
ends with a `==> Next:` hint naming the typical next command, so the terminal
walks you through this runbook step by step; a failing gate prints its own
`Fix:` line instead.

```sh
make preflight                  # what is unreleased, and is the tree ready
make release VERSION=3.4.0      # verify + bump + changelog, STOPS for review
make ship VERSION=3.4.0         # tag -> GitLab -> PyPI -> docs
```

## Prerequisites

* `uv` (the whole Python toolchain runs through `uv run` / `uvx`)
* Quarto CLI — `1.9.38`, the version recorded in the `Makefile` (`make doc`
  warns on a mismatch)
* An ssh key for `bartz@advm1.gm.fh-koeln.de` (documentation host)
* A PyPI API token in `~/.pypirc`, in a section named after the index-server
  alias — `[spotoptim]` — because that file holds one **project-scoped** token per
  project and twine's default `[pypi]` section does not exist here. The Makefile
  sets `TWINE_REPOSITORY = spotoptim` so the right one is picked automatically; get
  this wrong and twine stops mid-`ship` on an interactive token prompt.

  ```ini
  [distutils]
  index-servers =
      ...
      spotoptim

  [spotoptim]
  repository = https://upload.pypi.org/legacy/
  username = __token__
  password = pypi-<project-scoped token>
  ```

  `make publish` checks the section exists before it uploads anything. It also
  refuses when `dist/` holds artifacts of another version, or when the version is
  already on PyPI — a version number cannot be reused.

  A token in `TWINE_PASSWORD` (e.g. exported from `.zshrc`) also works and takes
  precedence, but it has to be account-wide rather than project-scoped, it is
  exported to every process, and `.zshrc` tends to end up in a dotfiles repo. The
  project previously published through a GitHub Trusted Publisher (OIDC); that
  path died with the workflows.

## Step 1 — `make preflight`

Fetches tags, then reports the version in `pyproject.toml`, the latest tag, the
commits since it, and whether the working tree is clean.

It warns when the version and the latest tag disagree. This repository had **no
tags at all** after the GitLab migration — semantic-release had pushed them to
the now-archived GitHub repo, and they did not come across. `v3.3.1` was created
by hand as the baseline so `git-cliff` has a range to work from. If the warning
ever fires again, fix the tags before releasing, or the generated changelog
section will cover the wrong range.

It also runs `check-commits`, which lists any commit subject `git-cliff` cannot
parse. Commit your own work before `make release`; the target refuses a dirty
tree. For the one mechanical case — a regenerated `docs/reference/_sidebar.yml`
after adding a public symbol — use `make docs-stubs`.

## Step 2 — `make release VERSION=X.Y.Z`

The version is chosen by you; nothing derives it from commit messages any more.
Conventional Commits still matter — `git-cliff` groups the changelog by them.

The target refuses to proceed unless `VERSION` is `X.Y.Z`, the working tree is
clean, you are on `main`, the tag does not already exist, and every commit in
the range parses. It then runs the full `verify` gate, writes the version into
`pyproject.toml` via `scripts/update_version.py --set`, relocks (`uv.lock` is
committed and carries the version), and prepends a generated section to
`CHANGELOG.md`.

**It stops there, without committing.** Read the generated changelog section —
this is the review step that replaces the automated release notes. Edit
`CHANGELOG.md` by hand if a commit message reads poorly; the file is yours now.

`verify` renders the site, so it leaves `_freeze/` modified. That is expected;
`ship` sweeps it into the release commit.

## Step 3 — `make ship VERSION=X.Y.Z`

One target, in this order, stopping at the first failure:

1. `release-commit` — commits `chore(release): X.Y.Z`, creates the annotated tag
   `vX.Y.Z`, pushes both to GitLab. **The tag on GitLab is the GitLab release.**
2. `build` — wheel + sdist into `dist/`. This project produces no SBOM.
3. `publish` — `twine check`, then upload to PyPI
4. `doc-publish` — re-render and rsync `_site/` to advm1. The documentation
   version needs no separate step: `version_config.py` runs as a Quarto
   pre-render hook and reads the version from the installed distribution.
5. `freeze-commit` — commits and pushes any `_freeze/` churn that render left

`ship` aborts immediately unless `pyproject.toml` is already at `VERSION`, so it
cannot run before `make release`. Past that check it is the point of no return:
a PyPI version number cannot be reused, and `0.12.8` must never be yanked (it is
pinned by the public leaderboard reproduction ZIP).

To rehearse the upload against TestPyPI first (needs a `[testpypi]` section in
`~/.pypirc`):

```sh
make build
make publish-test
make ship VERSION=3.4.0         # build reruns; the rehearsal changes nothing
```

To add a GitLab Release object with the changelog section attached — optional,
the tag alone is what GitLab needs:

```sh
make gitlab-release VERSION=3.4.0
```

## When a step fails

Every gate stops the run and prints its own `Fix:` line. This table is the same
information in one place.

| Gate | Failure | Fix |
|---|---|---|
| `check-commits` | a commit subject is not a Conventional Commit; `git-cliff` would drop it from the changelog | not yet pushed: `git rebase -i <last-tag>`, reword to `type(scope): subject`. Already pushed: `ALLOW_UNPARSED=1 make release VERSION=X.Y.Z`, then add the entry to `CHANGELOG.md` by hand at the review step |
| `guard` | missing SPDX headers | add `SPDX-FileCopyrightText` + `SPDX-License-Identifier` to each listed file |
| `lint` | black | `make format` |
| `lint-report` | isort / ruff / ty counts | reporting only by default. `STRICT=1 make lint` makes them blocking. `isort` currently reports ~170 files, so run it scoped, never repo-wide in one go. `ruff` is already at zero and could be promoted |
| `test` | a test failed, or coverage below the floor | `uv run pytest tests/ -x --lf` to iterate on the failure |
| `doc` | a Quarto cell raised | the traceback names the `.qmd`; docstring examples come from `src/` |
| `release` | no `## [X.Y.Z]` section written | every commit in the range was unparseable — `make check-commits` |
| `ship` | `pyproject.toml is not at X.Y.Z` | run `make release VERSION=X.Y.Z` first |

Not every skipped commit is an error: `cliff.toml` deliberately hides the
`style`, `chore`, `test`, `build` and `ci` types. Only "1 commit(s) were skipped
due to **parse error(s)**" means something was lost — run
`uvx git-cliff --tag vX.Y.Z --unreleased -vv` to see which.

To abandon a staged release before `make ship`:

```sh
git checkout -- pyproject.toml CHANGELOG.md uv.lock
```

If `ship` fails partway, nothing rolls back automatically — it stops at the
failing step. Re-running it is not safe once the tag exists, so finish the
remaining steps individually: `make build`, `make publish`, `make doc-publish`,
`make freeze-commit`.

### Why errors cannot pass silently any more

Three things used to let a failing step through:

* `isort`, `ruff` and `ty` ran with a leading `-` in the recipe, so make printed
  `Error 1 (ignored)` amid thousands of lines of findings and carried on. They
  are now summarized as counts, and `STRICT=1` turns them into a gate.
* Multi-command recipe lines (`a; b; c`) ran `b` and `c` even after `a` failed.
  Every such recipe now starts with `set -eo pipefail;`. This is deliberately
  *not* done with `.SHELLFLAGS`: macOS ships GNU Make 3.81, which ignores that
  variable entirely, so relying on it would fail open and silent.
* `git-cliff` exits 0 while warning that it skipped unparseable commits, which
  produced a changelog with entries missing. `check-commits` now refuses the
  release, and `release` additionally asserts the new section exists.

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
