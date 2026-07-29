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

# The Quarto CLI version this project renders with. Renders are not blocked on
# a mismatch, but `make doc` warns so version drift is never silent. The
# retired quarto-build.yml pinned 1.8.27; the pin now names the version that
# actually produces the published site.
QUARTO_VERSION := 1.9.38

# Documentation host. Override any of these on the command line, e.g.
#   make doc-publish DEPLOY_PATH=/home/bartz/public_html/spotoptim-staging
DEPLOY_USER    ?= bartz
DEPLOY_HOST    ?= advm1.gm.fh-koeln.de
DEPLOY_PATH    ?= /home/bartz/public_html/spotoptim
DEPLOY_URL     ?= https://advm1.gm.fh-koeln.de/~bartz/spotoptim/
# ---------------------------------------------------------------------------

RSYNC_FLAGS    := -avz --delete
ifdef DRY_RUN
RSYNC_FLAGS    += --dry-run
endif

# Release version, supplied by the maintainer: make release VERSION=3.4.0
VERSION        ?=

.DEFAULT_GOAL := help
.PHONY: help sync test test-fast format lint guard check-quarto doc doc-publish \
        build verify release release-commit publish clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# The `dev` EXTRA (not the PEP 735 group of the same name) additionally pulls
# spotoptim[all] and spotdesirability, which the full test suite needs; `docs`
# owns quartodoc, griffe and jupyter. No bare `uv lock` here: uv.lock is
# committed and `uv sync` relocks on demand, so an unconditional lock would
# churn a tracked file and then trip the clean-tree guard in `make release`.
sync:  ## Install the dev environment (relocks only if pyproject.toml changed)
	uv sync --extra dev --extra docs

test: sync  ## Run the full test suite with coverage (floor: [tool.coverage.report])
	uv run pytest tests/ -n auto --tb=short \
		--cov=src/$(PKG) --cov-branch --cov-report=term

test-fast: sync  ## Run the test suite without the @pytest.mark.slow end-to-end tests
	uv run pytest tests/ -m "not slow" -n auto

# `ruff check --fix` is deliberately NOT wired in here. The retired ci.yml ran
# ruff with continue-on-error and never failed on it, so the codebase carries a
# large accumulated ruff debt and an unattended --fix sweep rewrites hundreds of
# files in one go. Run it by hand, on a scoped path, when you intend to pay that
# debt down.
format:  ## Auto-format: black + isort
	uv run black src/ tests/
	uv run isort src/ tests/

# black is blocking: .pre-commit-config.yaml already runs `black --check` on
# every changed file, so the tree is clean under it and a failure here is always
# something you just introduced.
#
# isort, ruff and ty are reporting-only (a leading `-` ignores the exit status).
# The retired ci.yml ran ruff and ty with continue-on-error and never ran isort
# at all, so 170 of 237 files have unsorted imports. Enforcing isort here would
# turn every migration into a 170-file rewrite. Promote each of these to
# blocking once its backlog is paid down - deliberately, on scoped paths.
lint: sync  ## Check formatting (blocking); report import order, ruff and ty findings
	uv run black --check src/ tests/
	-uv run isort --check-only src/ tests/
	-uv run ruff check src/ tests/
	-uv run ty check src/

# Deliberately slim. This project has no prohibited-dependency contract (torch,
# matplotlib and friends ship as documented extras) and no API-coverage script,
# so REUSE/SPDX is the whole of it. There is no "docs/reference is in sync"
# check either: docs/reference/*.qmd is gitignored and regenerated on every
# build, so a git-diff gate would be a no-op.
guard: sync  ## Compliance gate: SPDX / REUSE licensing
	uvx reuse lint

check-quarto:
	@have=$$(quarto --version 2>/dev/null || echo "not installed"); \
	if [ "$$have" != "$(QUARTO_VERSION)" ]; then \
		echo "WARNING: quarto $$have found, $(QUARTO_VERSION) is the recorded pin"; \
	fi

doc: sync check-quarto  ## Build the API reference and render the Quarto site into _site/
	uv run python docs/quartodoc_build.py
	uv run quartodoc interlinks
	uv run quarto render

doc-publish: doc  ## Render and rsync _site/ to the web server (DRY_RUN=1 to preview)
	rsync $(RSYNC_FLAGS) $(SITE)/ $(DEPLOY_USER)@$(DEPLOY_HOST):$(DEPLOY_PATH)/
	@echo "Published: $(DEPLOY_URL)"

build:  ## Build the wheel and sdist into dist/
	rm -rf dist
	uv build

verify: guard lint test doc  ## Full pre-release gate (replaces the deleted CI workflows)
	@echo "==> verify: all gates passed"

release:  ## Stage a release: make release VERSION=X.Y.Z (bumps + changelog, no commit)
	@test -n "$(VERSION)" || { \
		echo "ERROR: set VERSION, e.g. make release VERSION=3.4.0"; exit 1; }
	@echo "$(VERSION)" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$$' || { \
		echo "ERROR: VERSION must be X.Y.Z, got '$(VERSION)'"; exit 1; }
	@test -z "$$(git status --porcelain)" || { \
		echo "ERROR: working tree is dirty - commit or stash first"; exit 1; }
	@test "$$(git rev-parse --abbrev-ref HEAD)" = "$(RELEASE_BRANCH)" || { \
		echo "ERROR: releases are cut from $(RELEASE_BRANCH)"; exit 1; }
	@git rev-parse -q --verify "refs/tags/v$(VERSION)" >/dev/null && { \
		echo "ERROR: tag v$(VERSION) already exists"; exit 1; } || true
	$(MAKE) verify
	uv run python scripts/update_version.py --set $(VERSION)
	uv lock
	uvx git-cliff --tag v$(VERSION) --unreleased --prepend CHANGELOG.md
	@git --no-pager diff --stat
	@echo ""
	@echo "==> Review the CHANGELOG section above, then:"
	@echo "    make release-commit VERSION=$(VERSION)"

release-commit:  ## Commit, tag and push the staged release
	@test -n "$(VERSION)" || { echo "ERROR: set VERSION"; exit 1; }
	git commit -am "chore(release): $(VERSION)"
	git tag -a "v$(VERSION)" -m "Release $(VERSION)"
	git push origin $(RELEASE_BRANCH) --follow-tags

publish:  ## Upload dist/ to PyPI (TWINE_REPOSITORY=testpypi for a rehearsal)
	uvx twine check dist/*
	uvx twine upload dist/*

clean:  ## Remove build and render artifacts (keeps the committed _freeze cache)
	rm -rf $(SITE) .quarto dist _environment
