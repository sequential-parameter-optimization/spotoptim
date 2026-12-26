# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# spotoptim - local build, test, documentation and release workflow.
#
# There is no CI. Everything runs on this machine; `make verify` is the gate
# the deleted GitHub Actions workflows (and the GitLab SAST pipeline) used to
# provide. git is touched only by the release targets - never by test, lint,
# doc or build.
#
# Release runbook: RELEASING.md
#
# This Makefile is SELF-CONTAINED and belongs to this repository alone. The
# sibling projects (spotforecast2-safe, spotforecast2) each have their own
# independent copy - no include, no shared makefile fragment, no cross-repo
# coupling of any kind. The three copies already differ (dependency-group
# layout, which gates exist, whether an SBOM is produced) and are free to keep
# diverging; divergence is expected rather than a defect.

# ---------------------------------------------------------------------------
# Project settings - the only section that changes when porting
# ---------------------------------------------------------------------------
PKG            := spotoptim
SITE           := _site
RELEASE_BRANCH := main

# Index-server alias in ~/.pypirc. That file holds one PROJECT-SCOPED API token
# per alias, which is why the alias must be named: twine otherwise looks for a
# [pypi] section, does not find one, and stops mid-`ship` on an interactive
# "Enter your API token:" prompt. Do NOT move the token into the environment
# (.zshrc): an env token has to be account-wide rather than project-scoped, it
# is exported to every process, and .zshrc tends to end up in a dotfiles repo.
TWINE_REPOSITORY ?= spotoptim

# The Quarto CLI version this project renders with. Renders are not blocked on
# a mismatch, but `make doc` warns so version drift is never silent. The
# retired quarto-build.yml pinned 1.8.27; the pin now names the version that
# actually produces the published site.
QUARTO_VERSION := 1.9.38

# Documentation host (GitHub Pages branch, pushed locally without Actions).
GH_PAGES_BRANCH ?= gh-pages
DEPLOY_URL      ?= https://sequential-parameter-optimization.github.io/spotoptim/
# ---------------------------------------------------------------------------

# Set DRY_RUN=1 to preview `make doc-publish` without pushing.
DRY_RUN        ?=

# Release version, supplied by the maintainer: make release VERSION=3.4.0
VERSION        ?=

# Every pipeline target ends with a "==> Next:" hint naming the typical next
# command, so the RELEASING.md runbook is mirrored in the terminal. Hints are
# suppressed when a target runs inside a larger one: `ship`, `release` and
# `publish-test` pass IN_PIPELINE=1 to their sub-makes, and targets that also
# run as prerequisites (make verify) additionally check $(MAKECMDGOALS). Hints
# print only on success - a failing step keeps its own "Fix:" message as the
# last word.
IN_PIPELINE    ?=

# make stops BETWEEN recipe lines on failure, but not INSIDE one: a line like
# `a; b; c` runs b and c even after a fails, and reports only c's status. The
# fix is `set -eo pipefail;` at the head of every multi-command recipe line, and
# `&&` rather than `;` between commands that must not run out of order.
#
# NOT .SHELLFLAGS: macOS ships GNU Make 3.81, which ignores that variable
# entirely (it arrived in 3.82). Anything relying on it fails open and silent.
SHELL          := /bin/bash

# twine reads both. Non-interactive turns a missing credential into an error
# with a message instead of a prompt that silently blocks an unattended `ship`.
export TWINE_REPOSITORY
export TWINE_NON_INTERACTIVE := 1

# Commits that git-cliff can parse. Anything else is silently dropped from the
# changelog, so `check-commits` refuses the release instead.
CONVENTIONAL_RE := ^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9_./-]+\))?!?: .+

.DEFAULT_GOAL := help
.PHONY: help sync deps-audit deps-upgrade test test-fast format lint lint-report guard check-quarto doc \
        doc-publish build verify preflight check-commits docs-stubs release \
        release-commit ship publish publish-test github-release freeze-commit clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Release pipeline (runbook: RELEASING.md - each step prints what to do next):"
	@echo "    make preflight  ->  make release VERSION=X.Y.Z  ->  make ship VERSION=X.Y.Z"

# The `dev` EXTRA (not the PEP 735 group of the same name) additionally pulls
# spotoptim[all] and spotdesirability, which the full test suite needs; `docs`
# owns quartodoc, griffe and jupyter. No bare `uv lock` here: uv.lock is
# committed and `uv sync` relocks on demand, so an unconditional lock would
# churn a tracked file and then trip the clean-tree guard in `make release`.
sync:  ## Install the dev environment (relocks only if pyproject.toml changed)
	uv sync --extra dev --extra docs

# Replaces GitHub Dependabot security PRs with a local audit/upgrade loop.
# Audits the full cross-platform uv.lock (all extras + groups), not just what
# happens to be installed in .venv.
deps-audit:  ## Audit uv.lock locally for known vulnerabilities (pip-audit)
	@set -eo pipefail; \
	tmp_req=$$(mktemp /tmp/spotoptim-req.XXXXXX.txt); \
	trap 'rm -f "$$tmp_req"' EXIT; \
	uv export --frozen --no-hashes --all-extras --all-groups --no-emit-project -o "$$tmp_req" --quiet; \
	uvx pip-audit -r "$$tmp_req" --disable-pip --no-deps
	@echo ""
	@echo "==> Next: make deps-upgrade   # if any fixable vulnerability was reported"

deps-upgrade:  ## Refresh uv.lock to latest compatible versions and sync .venv
	uv lock --upgrade
	$(MAKE) --no-print-directory sync
	@echo ""
	@echo "==> Next: make deps-audit && make verify   # verify before committing uv.lock"

test: sync  ## Run the full test suite with coverage (floor: [tool.coverage.report])
	uv run pytest tests/ -n auto --tb=short \
		--cov=src/$(PKG) --cov-branch --cov-report=term
	@test -n "$(IN_PIPELINE)$(filter verify,$(MAKECMDGOALS))" || { \
		echo ""; \
		echo "==> Next: make verify   # the full gate (guard lint test doc) before any push"; }

test-fast: sync  ## Run the test suite without the @pytest.mark.slow end-to-end tests
	uv run pytest tests/ -m "not slow" -n auto
	@echo ""
	@echo "==> Next: make test     # full suite with coverage - the slow tests were skipped here"

# `ruff check --fix` is deliberately NOT wired in here. The retired ci.yml ran
# ruff with continue-on-error and never failed on it, so the codebase carries a
# large accumulated ruff debt and an unattended --fix sweep rewrites hundreds of
# files in one go. Run it by hand, on a scoped path, when you intend to pay that
# debt down.
format:  ## Auto-format: black + isort
	uv run black src/ tests/
	uv run isort src/ tests/
	@echo ""
	@echo "==> Next: make lint     # confirm the tree is clean under black"

# black is blocking: .pre-commit-config.yaml already runs `black --check` on
# every changed file, so the tree is clean under it and a failure here is always
# something you just introduced.
#
# isort, ruff and ty are reporting-only (a leading `-` ignores the exit status).
# The retired ci.yml ran ruff and ty with continue-on-error and never ran isort
# at all, so 170 of 237 files have unsorted imports. Enforcing isort here would
# turn every migration into a 170-file rewrite. Promote each of these to
# blocking once its backlog is paid down - deliberately, on scoped paths.
lint: sync  ## Check formatting (blocking); summarize import order, ruff and ty
	@echo "==> black --check"
	@uv run black --check src/ tests/ || { \
		echo ""; \
		echo "  FAILED: files are not black-formatted."; \
		echo "  Fix: make format"; \
		exit 1; }
	@$(MAKE) --no-print-directory lint-report
	@test -n "$(IN_PIPELINE)$(filter verify,$(MAKECMDGOALS))" || \
		echo "==> Next: make verify   # the full gate before any push"

# isort, ruff and ty report counts rather than block, and rather than burying a
# real failure under thousands of lines. A jump in a count is the signal.
# STRICT=1 turns all three into a gate; promote each once its backlog is paid
# down. Note `make format` rewrites 170 files at once - scope it deliberately.
lint-report:  ## Count isort, ruff and ty findings (STRICT=1 makes them blocking)
	@set -eo pipefail; \
	isort_out=$$(uv run isort --check-only src/ tests/ 2>&1 || true); \
	isort_n=$$(printf '%s\n' "$$isort_out" | grep -c '^ERROR' || true); \
	ruff_out=$$(uv run ruff check --quiet --output-format=concise src/ tests/ || true); \
	ruff_n=$$(printf '%s' "$$ruff_out" | grep -c . || true); \
	ty_out=$$(uv run ty check src/ 2>&1 || true); \
	ty_n=$$(printf '%s\n' "$$ty_out" | sed -n 's/^Found \([0-9][0-9]*\) diagnostic.*/\1/p' | tail -1); \
	ty_n=$${ty_n:-0}; \
	echo ""; \
	echo "  isort : $$isort_n files  (detail: uv run isort --check-only src/ tests/)"; \
	echo "  ruff  : $$ruff_n findings  (detail: uv run ruff check src/ tests/)"; \
	echo "  ty    : $$ty_n findings  (detail: uv run ty check src/)"; \
	if [ -n "$(STRICT)" ] && [ $$((isort_n + ruff_n + ty_n)) -gt 0 ]; then \
		echo ""; \
		echo "  FAILED: STRICT=1 and the tree is not clean under isort/ruff/ty."; \
		echo "  Fix: uv run isort <path> / uv run ruff check --fix <path>  (scoped)"; \
		exit 1; \
	fi; \
	echo "  (reporting only - rerun with STRICT=1 to make these blocking)"; \
	echo ""

# Deliberately slim. This project has no prohibited-dependency contract (torch,
# matplotlib and friends ship as documented extras) and no API-coverage script,
# so REUSE/SPDX is the whole of it. There is no "docs/reference is in sync"
# check either: docs/reference/*.qmd is gitignored and regenerated on every
# build, so a git-diff gate would be a no-op.
guard: sync  ## Compliance gate: SPDX / REUSE licensing
	@echo "==> reuse lint (SPDX headers)"
	@uvx reuse lint || { \
		echo ""; \
		echo "  FAILED: files are missing SPDX headers or a license."; \
		echo "  Fix: add the SPDX-FileCopyrightText and SPDX-License-Identifier lines"; \
		echo "       to each file listed above."; \
		exit 1; }
	@test -n "$(IN_PIPELINE)$(filter verify,$(MAKECMDGOALS))" || { \
		echo ""; \
		echo "==> Next: make verify   # the full gate before any push"; }

check-quarto:
	@set -eo pipefail; \
	have=$$(quarto --version 2>/dev/null || echo "not installed"); \
	if [ "$$have" != "$(QUARTO_VERSION)" ]; then \
		echo "WARNING: quarto $$have found, $(QUARTO_VERSION) is the recorded pin"; \
	fi

doc: sync check-quarto  ## Build the API reference and render the Quarto site into _site/
	uv run python docs/quartodoc_build.py
	uv run quartodoc interlinks
	uv run quarto render --no-cache
	@test -n "$(IN_PIPELINE)$(filter verify doc-publish,$(MAKECMDGOALS))" || { \
		echo ""; \
		echo "==> Next: preview $(SITE)/index.html locally,"; \
		echo "    then publish with: make doc-publish   (DRY_RUN=1 to preview the gh-pages push)"; }

doc-publish: doc  ## Render and push _site/ to the gh-pages branch locally (DRY_RUN=1 to preview)
	@set -eo pipefail; \
	touch $(SITE)/.nojekyll; \
	if [ -n "$(DRY_RUN)" ]; then \
		echo "DRY_RUN: would publish $(SITE)/ to origin/$(GH_PAGES_BRANCH) ($(DEPLOY_URL))"; \
		ls -la $(SITE)/; \
	else \
		git_dir=$$(git rev-parse --absolute-git-dir); \
		tmp_index=$$(mktemp -u /tmp/spotoptim-gh-pages.XXXXXX); \
		trap 'rm -f "$$tmp_index"' EXIT; \
		GIT_DIR="$$git_dir" GIT_WORK_TREE="$(CURDIR)/$(SITE)" GIT_INDEX_FILE="$$tmp_index" git add -f -A; \
		tree=$$(GIT_DIR="$$git_dir" GIT_INDEX_FILE="$$tmp_index" git write-tree); \
		ver=$$(grep -m1 '^version = ' pyproject.toml | cut -d'"' -f2); \
		commit=$$(git commit-tree "$$tree" -m "docs: publish site for v$$ver"); \
		git push --force origin "$${commit}:refs/heads/$(GH_PAGES_BRANCH)"; \
		echo "Published: $(DEPLOY_URL)"; \
	fi
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Next: make freeze-commit   # commit any _freeze/ churn the render left"; }

build:  ## Build the wheel and sdist into dist/
	rm -rf dist
	uv build
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Next: make publish         # upload dist/ to PyPI (no SBOM step here)"; \
		echo "    or rehearse first:  make publish-test   (needs [testpypi] in ~/.pypirc)"; }

verify: guard lint test doc  ## Full pre-release gate (replaces the deleted CI workflows)
	@echo "==> verify: all gates passed"
	@test -n "$(IN_PIPELINE)" || \
		echo "==> Next: safe to push - or start a release with: make preflight"

# ---------------------------------------------------------------------------
# Release - three commands, end to end:
#
#   make preflight                 what is unreleased, and is the tree ready
#   make release VERSION=X.Y.Z     verify + bump + changelog, STOPS for review
#   make ship VERSION=X.Y.Z        tag -> GitHub -> PyPI -> docs, in that order
#
# Everything below wraps the git, uv and twine calls so the maintainer never
# types them by hand. `ship` is the point of no return: a PyPI version number
# cannot be reused, and 0.12.8 must never be yanked (leaderboard repro pin).
# ---------------------------------------------------------------------------

preflight:  ## Report release readiness: tags, version, unreleased commits, tree state
	@git fetch --prune --tags
	@set -eo pipefail; \
	cur=$$(grep -m1 '^version = ' pyproject.toml | cut -d'"' -f2); \
	tag=$$(git describe --tags --abbrev=0 2>/dev/null || echo ""); \
	echo ""; \
	echo "  version in pyproject.toml : $$cur"; \
	echo "  latest tag                : $${tag:-none}"; \
	if [ -n "$$tag" ] && [ "v$$cur" != "$$tag" ]; then \
		echo "  WARNING: version and tag disagree - fix the tags before releasing,"; \
		echo "           git-cliff would otherwise read the wrong commit range"; \
	fi; \
	echo ""; \
	echo "  unreleased commits:"; \
	if [ -n "$$tag" ]; then \
		git log --oneline "$$tag..HEAD" | sed 's/^/    /'; \
	else \
		git log --oneline | sed 's/^/    /'; \
	fi; \
	echo ""; \
	if [ -n "$$(git status --porcelain)" ]; then \
		echo "  working tree is DIRTY - commit your work before 'make release':"; \
		git status --short | sed 's/^/    /'; \
		echo "  (for a regenerated docs/reference/_sidebar.yml use: make docs-stubs)"; \
	else \
		echo "  working tree is clean - ready for 'make release VERSION=X.Y.Z'"; \
	fi; \
	echo ""
	@$(MAKE) --no-print-directory check-commits ALLOW_UNPARSED=1
	@set -eo pipefail; \
	echo ""; \
	if [ -n "$$(git status --porcelain)" ]; then \
		echo "==> Next: commit your work first ('make docs-stubs' for a regenerated sidebar),"; \
		echo "    then re-run: make preflight"; \
	else \
		echo "==> Next: pick the version yourself (nothing derives it any more) and stage it:"; \
		echo "    make release VERSION=X.Y.Z"; \
	fi

# git-cliff drops commits it cannot parse and exits 0 while doing it - the
# release still "succeeds" with a changelog that is missing entries. This turns
# that warning into a stop. ALLOW_UNPARSED=1 proceeds anyway, for the case where
# the offending commit is already pushed and rewording it would rewrite history.
check-commits:  ## Verify every commit since the last tag parses as a Conventional Commit
	@set -eo pipefail; \
	tag=$$(git describe --tags --abbrev=0 2>/dev/null || echo ""); \
	bad=$$(git log --no-merges --pretty=%s $${tag:+$$tag..HEAD} | \
		grep -vE '$(CONVENTIONAL_RE)' || true); \
	if [ -z "$$bad" ]; then \
		echo "==> all commits since $${tag:-the root} parse as Conventional Commits"; \
	else \
		echo ""; \
		echo "  These commits do NOT parse as Conventional Commits, and git-cliff"; \
		echo "  would silently drop them from CHANGELOG.md:"; \
		echo ""; \
		printf '%s\n' "$$bad" | sed 's/^/      /'; \
		echo ""; \
		echo "  Fix, if the commit is NOT yet pushed:"; \
		echo "      git rebase -i $${tag:-HEAD~5}    # mark 'reword', use 'type(scope): subject'"; \
		echo "  Fix, if it IS pushed (do not rewrite published history):"; \
		echo "      ALLOW_UNPARSED=1 make release VERSION=X.Y.Z"; \
		echo "      then add the missing entry to CHANGELOG.md by hand at the review step"; \
		echo ""; \
		test -n "$(ALLOW_UNPARSED)" || exit 1; \
		echo "  ALLOW_UNPARSED=1 - continuing; remember to hand-edit CHANGELOG.md"; \
	fi

# docs/reference/*.qmd is gitignored, but the sidebar quartodoc generates beside
# it is tracked - so adding a public symbol dirties the tree and trips the
# clean-tree guard in `release`. This is the one mechanical commit for that.
docs-stubs:  ## Regenerate the API reference and commit the sidebar if it changed
	uv run python docs/quartodoc_build.py
	uv run quartodoc interlinks
	@set -eo pipefail; \
	if [ -z "$$(git status --porcelain -- docs/reference)" ]; then \
		echo "==> docs/reference already current"; \
	else \
		git add docs/reference && \
		git commit -m "docs(api): regenerate the quartodoc reference sidebar" && \
		echo "==> committed the regenerated sidebar"; \
	fi
	@echo ""
	@echo "==> Next: re-run what sent you here - usually make preflight before a release"

release:  ## Stage a release: make release VERSION=X.Y.Z (bumps + changelog, no commit)
	@test -n "$(VERSION)" || { \
		echo "ERROR: set VERSION, e.g. make release VERSION=3.4.0"; exit 1; }
	@echo "$(VERSION)" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$$' || { \
		echo "ERROR: VERSION must be X.Y.Z, got '$(VERSION)'"; exit 1; }
	@test -z "$$(git status --porcelain)" || { \
		echo "ERROR: working tree is dirty - commit or stash first"; exit 1; }
	@test "$$(git rev-parse --abbrev-ref HEAD)" = "$(RELEASE_BRANCH)" || { \
		echo "ERROR: releases are cut from $(RELEASE_BRANCH)"; exit 1; }
	@git fetch --prune --tags
	@git rev-parse -q --verify "refs/tags/v$(VERSION)" >/dev/null && { \
		echo "ERROR: tag v$(VERSION) already exists"; exit 1; } || true
	$(MAKE) --no-print-directory check-commits
	$(MAKE) verify IN_PIPELINE=1
	uv run python scripts/update_version.py --set $(VERSION)
	uv lock
	uvx git-cliff --tag v$(VERSION) --unreleased --prepend CHANGELOG.md
	@grep -q '^## \[$(VERSION)\]' CHANGELOG.md || { \
		echo ""; \
		echo "ERROR: git-cliff wrote no '## [$(VERSION)]' section to CHANGELOG.md."; \
		echo "       Every commit in the range was skipped, or the range is empty."; \
		echo "       Fix: make check-commits    # shows which subjects fail to parse"; \
		echo "       Undo the bump: git checkout -- pyproject.toml CHANGELOG.md uv.lock"; \
		exit 1; }
	@git --no-pager diff --stat
	@echo ""
	@echo "==> Staged $(VERSION) - nothing is committed yet."
	@echo "==> Next: review the '## [$(VERSION)]' section in CHANGELOG.md (edit it freely), then"
	@echo "    publish end to end:      make ship VERSION=$(VERSION)"
	@echo "    rehearse upload first:   make build && make publish-test"
	@echo "    abandon this release:    git checkout -- pyproject.toml CHANGELOG.md uv.lock"

release-commit:  ## Commit, tag and push the staged release (called by `ship`)
	@test -n "$(VERSION)" || { echo "ERROR: set VERSION"; exit 1; }
	git commit -am "chore(release): $(VERSION)"
	git tag -a "v$(VERSION)" -m "Release $(VERSION)"
	git push origin $(RELEASE_BRANCH) --follow-tags
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Next: v$(VERSION) is tagged and pushed - do NOT run 'make ship' now,"; \
		echo "    it would try to commit again. Finish the remaining steps one by one:"; \
		echo "    make build && make publish && make doc-publish && make freeze-commit"; }

# Recursive $(MAKE) rather than prerequisites: the order here is load-bearing
# and prerequisite order is not guaranteed under `make -j`. No sbom step - this
# project does not produce one.
ship: ## Publish a staged release end to end: GitHub tag, then PyPI, then docs
	@test -n "$(VERSION)" || { \
		echo "ERROR: set VERSION, e.g. make ship VERSION=3.4.0"; exit 1; }
	@grep -q '^version = "$(VERSION)"$$' pyproject.toml || { \
		echo "ERROR: pyproject.toml is not at $(VERSION)."; \
		echo "       Run 'make release VERSION=$(VERSION)' first."; exit 1; }
	$(MAKE) release-commit VERSION=$(VERSION) IN_PIPELINE=1
	$(MAKE) build IN_PIPELINE=1
	$(MAKE) publish IN_PIPELINE=1
	$(MAKE) doc-publish IN_PIPELINE=1
	$(MAKE) freeze-commit IN_PIPELINE=1
	@echo ""
	@echo "==> shipped $(VERSION)"
	@echo "    GitHub: tag v$(VERSION) on $(RELEASE_BRANCH)"
	@echo "    PyPI:   https://pypi.org/project/spotoptim/$(VERSION)/"
	@echo "    Docs:   $(DEPLOY_URL)"
	@echo "==> Next (optional): make github-release VERSION=$(VERSION)"
	@echo "    attaches the changelog section to the pushed tag as a GitHub Release"

publish:  ## Upload dist/ to PyPI (called by `ship`; token from ~/.pypirc)
	@test -n "$$TWINE_PASSWORD" || \
	grep -qE '^\[$(TWINE_REPOSITORY)\]' $(HOME)/.pypirc 2>/dev/null || { \
		echo "ERROR: no [$(TWINE_REPOSITORY)] section in ~/.pypirc, and TWINE_PASSWORD is unset."; \
		echo "  Without one, twine stops here and prompts for a token by hand."; \
		echo ""; \
		echo "  Fix: mint a PROJECT-SCOPED token at"; \
		echo "       https://pypi.org/manage/project/spotoptim/settings/"; \
		echo "  then add to ~/.pypirc (chmod 600):"; \
		echo ""; \
		echo "      [$(TWINE_REPOSITORY)]"; \
		echo "      repository = https://upload.pypi.org/legacy/"; \
		echo "      username = __token__"; \
		echo "      password = pypi-<the token>"; \
		echo ""; \
		echo "  and add '$(TWINE_REPOSITORY)' to the index-servers list under [distutils]."; \
		exit 1; }
	@set -eo pipefail; \
	ver=$$(grep -m1 '^version = ' pyproject.toml | cut -d'"' -f2); \
	ls dist/*.whl >/dev/null 2>&1 || { \
		echo "ERROR: dist/ holds no wheel."; \
		echo "  Fix: make build"; exit 1; }; \
	stale=$$(ls dist/ | grep -vF "$$ver" || true); \
	if [ -n "$$stale" ]; then \
		echo "ERROR: dist/ holds artifacts that are not version $$ver:"; \
		printf '%s\n' "$$stale" | sed 's/^/      /'; \
		echo "  Fix: make build    # rm -rf dist, then rebuild"; \
		exit 1; \
	fi; \
	if curl -fsS -o /dev/null "https://pypi.org/pypi/spotoptim/$$ver/json" 2>/dev/null; then \
		echo "ERROR: spotoptim $$ver is already on PyPI - a version cannot be re-uploaded."; \
		echo "  Fix: cut a new version with 'make release VERSION=X.Y.Z' instead."; \
		exit 1; \
	fi
	uvx twine check dist/*
	uvx twine upload dist/*
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Next: make doc-publish     # the re-render puts the new version on the site"; }

publish-test:  ## Rehearse the upload against TestPyPI (needs [testpypi] in ~/.pypirc)
	TWINE_REPOSITORY=testpypi $(MAKE) publish IN_PIPELINE=1
	@echo ""
	@echo "==> Next: rehearsal done - the real upload happens inside: make ship VERSION=X.Y.Z"

# Optional: the tag pushed by `release-commit` is what GitHub needs. This only
# adds a Release object with the changelog section attached, and requires
# `gh auth login` once.
github-release:  ## Optional: create a GitHub Release object from the pushed tag
	@test -n "$(VERSION)" || { echo "ERROR: set VERSION"; exit 1; }
	@awk '/^## \[$(VERSION)\]/{f=1;print;next} /^## \[/{if(f)exit} f' \
		CHANGELOG.md > .release-notes.md
	@test -s .release-notes.md || { \
		echo "ERROR: no '## [$(VERSION)]' section found in CHANGELOG.md"; \
		rm -f .release-notes.md; exit 1; }
	gh release create "v$(VERSION)" --title "v$(VERSION)" --notes-file .release-notes.md
	@rm -f .release-notes.md
	@echo ""
	@echo "==> GitHub Release v$(VERSION) created - the release is complete."

# A render refreshes _freeze/ execute-results, and the repo tracks them (there
# is no CI cache behind that directory). Called by `ship`; a no-op when clean.
freeze-commit:  ## Commit and push freeze-cache churn left by a render
	@set -eo pipefail; \
	if [ -z "$$(git status --porcelain -- _freeze)" ]; then \
		echo "==> freeze cache clean - nothing to commit"; \
	else \
		git add _freeze && \
		git commit -m "docs: refresh freeze cache after the release render" && \
		git push origin $(RELEASE_BRANCH); \
	fi
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Done - the pipeline ends here."; \
		echo "    Optional: make github-release VERSION=X.Y.Z"; }

clean:  ## Remove build and render artifacts (keeps the committed _freeze cache)
	rm -rf $(SITE) .quarto dist _environment
