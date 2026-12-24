# Contributing to spotoptim

Thank you for contributing! This guide covers the development setup, the
documentation workflow, and how releases are cut.

There is no CI. The `Makefile` at the repository root is the whole pipeline;
`make help` lists every target and `make verify` is the gate before every push.

---

## Development Setup

```sh
# Clone and set up the project venv (managed by uv)
git clone git@github.com:sequential-parameter-optimization/spotoptim.git
cd spotoptim
make sync          # uv sync --extra dev --extra docs
```

| Target | What it does |
| ------ | ------------ |
| `make sync` | install/refresh the dev environment |
| `make test` | full suite (including `@pytest.mark.slow`) with the coverage floor |
| `make test-fast` | the fast subset, `-m "not slow"` |
| `make format` | black + isort |
| `make lint` | formatting checks (blocking) plus ruff and ty (reported) |
| `make guard` | REUSE/SPDX licensing compliance |
| `make doc` | build the API reference and render the site into `_site/` |
| `make doc-publish` | render, then push `_site/` locally to `gh-pages` |
| `make verify` | `guard lint test doc` — run this before every push |
| `make build` | wheel + sdist into `dist/` |
| `make release` | stage a release (see [RELEASING.md](RELEASING.md)) |

> **Optional**: activate for shorter commands in interactive shell sessions:
> ```sh
> source .venv/bin/activate   # then use python, pytest, ruff, … directly
> ```
> Not required when using `uv run <cmd>` or full paths like `.venv/bin/pytest`.

---

## Documentation Setup

The API docs use [Quarto](https://quarto.org) + [quartodoc](https://machow.github.io/quartodoc/).
Both come from the `docs` extra, which `make sync` installs — no separate venv
is needed. (A `.venv-docs` at Python 3.13 used to be required because quartodoc
0.11.x could not run on 3.14; that is no longer the case, and
`requirements-docs.txt` has been removed.)

---

## Documentation Workflow

After editing docstrings in `src/spotoptim/**`:

```sh
make doc          # quartodoc_build.py -> quartodoc interlinks -> quarto render
open _site/index.html
```

> **No need to commit the generated `.qmd` files** — they are gitignored and
> rebuilt by `make doc`. Only commit changes to `_quarto.yml` or docstrings.

> **Do commit `_freeze/`.** Quarto's `freeze: auto` reuses stored cell outputs
> and re-executes only documents whose source changed. There is no CI cache any
> more, so the committed store is the only thing that keeps a fresh clone from
> re-executing every document.

Publish with `make doc-publish` (`DRY_RUN=1 make doc-publish` previews the file
list without pushing).

---

## Git hooks

`.pre-commit-config.yaml` is the only automated enforcement left anywhere in the
project. Hooks live in `.git/` and are per-clone, so install them once:

```sh
uv run pre-commit install --hook-type pre-push --hook-type pre-commit
```

- on `git commit` → `ruff check` + `black --check` on changed files
- on `git push` → the fast test suite, blocking the push if it fails

Emergency bypass (use sparingly): `git push --no-verify`. The bare
`pre-commit install` wires only the commit stage — `--hook-type pre-push` is
required for the test gate.

---

## Keeping `_quarto.yml` in Sync

`_quarto.yml` is **hand-maintained** — it is not auto-generated from `src/`.
It has two distinct parts:

### 1. The `quartodoc:` sections block (manual)

This declares *which modules and symbols* appear in the API reference.
When you **add or rename a submodule** in `src/spotoptim/`, you must add it to the
relevant `sections: contents:` list in `_quarto.yml`. For example:

```yaml
# _quarto.yml (excerpt)
quartodoc:
  sections:
    - title: "My New Area"
      contents:
        - mymodule          # top-level module page
        - mymodule.submod   # submodule page
```

`generated_sections.yml` is a **manually-regenerated snapshot** — it is not read by
the build and is not auto-updated. To refresh it, run:
```sh
python check_links.py   # regenerates generated_sections.yml from hardcoded lists
```
Note that `check_links.py` has its own hardcoded copy of the sections list, so if you
add a module you must update **both** `_quarto.yml` **and** `check_links.py` if you
want `generated_sections.yml` to stay in sync. In practice you can safely ignore
`generated_sections.yml` — **`_quarto.yml` is the only file that matters for the build**.

### 2. The rendered `.qmd` stubs (automatic)

Once the sections config is correct, `quartodoc build` reads the docstrings from
`src/` and writes stub files like `docs/reference/mymodule.qmd`. These are
**gitignored** and rebuilt by `make doc` — you never commit them manually.

### Update workflow

```
New/renamed module in src/spotoptim/
        │
        ▼
1. Edit _quarto.yml            ← MANUAL
   Add module to sections: contents:

        │
        ▼
2. make doc
   → writes/updates docs/reference/*.qmd stubs   ← AUTO

        │
        ▼
3. quarto render               ← AUTO
   → builds _site/ HTML from the .qmd stubs
```

### Summary

| File | Updated by | Used by build? |
|------|-----------|----------------|
| `_quarto.yml` | You, manually | ✅ Yes — the only file that matters |
| `generated_sections.yml` | Running `python check_links.py` manually | ❌ No — just a snapshot |
| `check_links.py` | You, manually | Only if you want to refresh the snapshot |
| `docs/reference/*.qmd` | `quartodoc build` automatically | ✅ Yes — but gitignored, never commit |

> **Only commit changes to `_quarto.yml`** (and `generated_sections.yml` if used).
> Never commit the generated `.qmd` stubs — they are gitignored and rebuilt by CI.

---

## Verification

There is no CI. `make verify` runs the whole gate locally, in this order:

| Step | What it checks |
|------|----------------|
| `make guard` | REUSE/SPDX licensing compliance |
| `make lint` | black and isort (blocking); ruff and ty (reported, not blocking) |
| `make test` | the full suite, including `@pytest.mark.slow`, with `fail_under = 68` |
| `make doc` | the documentation renders end to end |

`make format` deliberately does **not** run `ruff check --fix`. The retired CI
ran ruff with `continue-on-error`, so a backlog of findings accumulated; an
unattended `--fix` sweep would rewrite hundreds of files at once. Pay that debt
down deliberately, on a scoped path.

What the retired pipeline used to do and no longer does — CodeQL, OpenSSF
Scorecard, GitLab SAST and Secret Detection, Codecov, the nightly full-suite
run, PyPI Trusted Publisher uploads — is listed in [RELEASING.md](RELEASING.md).
Do not reintroduce a workflow to "fix" one of them without deciding to
reintroduce CI as a whole.

---

## Docstring Style

Use **Google-style docstrings** (configured via `parser: google` in `_quarto.yml`):

```python
def my_function(x: np.ndarray, n: int = 10) -> float:
    """One-line summary.

    Args:
        x (np.ndarray): Input array, shape (n_samples, n_features).
        n (int, optional): Number of evaluations. Defaults to 10.

    Returns:
        float: The result.

    Examples:
        >>> import numpy as np
        >>> my_function(np.array([[0.5, 0.5]]))
        0.0
    """
```

---

## Branch Strategy

- **`main`** — single branch for development and releases
- Push directly to `main`, or use short-lived feature branches with pull
  requests on [GitHub](https://github.com/sequential-parameter-optimization/spotoptim)
- Nothing happens automatically on push. Releases are cut by hand with
  `make release VERSION=X.Y.Z`, reviewed, then `make release-commit` — see
  [RELEASING.md](RELEASING.md)

Conventional Commits still matter: `git-cliff` groups the generated CHANGELOG
section by commit type, so a sloppy subject line ends up in the release notes
verbatim.
