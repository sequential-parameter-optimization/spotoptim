# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the pluggable OptimizationLogger protocol and built-in loggers."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from spotoptim import (
    HTMLReportLogger,
    JSONLLogger,
    OptimizationLogger,
    SpotOptim,
    TensorBoardLogger,
    TrackioLogger,
)
from spotoptim.loggers import BaseLogger, load_jsonl, render_html_report
from spotoptim.utils.serialization import get_pickle_safe_optimizer


def _sphere(X: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(X)
    return np.sum(arr**2, axis=1)


class _RecordingLogger(BaseLogger):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_start(self, optimizer) -> None:
        self.events.append("start")

    def on_eval(self, optimizer, X, y) -> None:
        self.events.append("eval")

    def on_iteration(self, optimizer) -> None:
        self.events.append("iteration")

    def on_end(self, optimizer) -> None:
        self.events.append("end")


class TestLoggerProtocol:
    def test_builtin_loggers_satisfy_protocol(self):
        for logger in (
            BaseLogger(),
            _RecordingLogger(),
            JSONLLogger(),
            HTMLReportLogger(),
            TrackioLogger(),
            TensorBoardLogger(),
        ):
            assert isinstance(logger, OptimizationLogger)

    def test_custom_logger_receives_lifecycle_events(self):
        rec = _RecordingLogger()
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-3, 3), (-3, 3)],
            n_initial=4,
            max_iter=7,
            seed=42,
            loggers=[rec],
        )
        res = opt.optimize()
        assert res.success
        assert rec.events[0] == "start"
        assert rec.events[-1] == "end"
        assert rec.events.count("start") == 1
        assert rec.events.count("end") == 1
        assert rec.events.count("eval") == len(res.y)
        assert rec.events.count("iteration") >= 1

    def test_exception_in_objective_still_calls_on_end(self):
        rec = _RecordingLogger()

        def boom(X):
            raise RuntimeError("objective exploded")

        opt = SpotOptim(
            fun=boom,
            bounds=[(-1, 1), (-1, 1)],
            n_initial=4,
            max_iter=6,
            seed=0,
            loggers=[rec],
        )
        with pytest.raises(RuntimeError, match="objective exploded"):
            opt.optimize()
        assert rec.events[0] == "start"
        assert rec.events[-1] == "end"


class TestJSONLLogger:
    def test_full_run_and_load(self, tmp_path: Path):
        out = tmp_path / "run" / "events.jsonl"
        logger = JSONLLogger(path=out)
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-5, 5), (-5, 5)],
            var_name=["alpha", "beta"],
            n_initial=4,
            max_iter=8,
            seed=1,
            loggers=[logger],
        )
        res = opt.optimize()
        assert out.exists()

        records = load_jsonl(out)
        types_seen = [r["type"] for r in records]
        assert types_seen[0] == "start"
        assert types_seen[-1] == "end"
        evals = [r for r in records if r["type"] == "eval"]
        assert len(evals) == len(res.y)
        assert set(evals[0]["x"].keys()) == {"alpha", "beta"}
        assert records[-1]["n_evals"] == len(res.y)

        # Idempotent on_end
        logger.on_end(opt)
        assert len(load_jsonl(out)) == len(records)

    def test_clean_overwrites_existing_file(self, tmp_path: Path):
        out = tmp_path / "events.jsonl"
        out.write_text('{"type": "stale"}\n', encoding="utf-8")
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=5,
            seed=2,
            loggers=[JSONLLogger(path=out, clean=True)],
        )
        opt.optimize()
        records = load_jsonl(out)
        assert all(r["type"] != "stale" for r in records)

    def test_factor_dim_reduction_and_noisy_repeats(self, tmp_path: Path):
        out = tmp_path / "noisy_factor.jsonl"
        rng = np.random.default_rng(7)

        def noisy_mixed(X):
            arr = np.atleast_2d(X)
            vals = np.zeros(arr.shape[0])
            for i in range(arr.shape[0]):
                vals[i] = float(arr[i, 0]) ** 2 + float(arr[i, 1]) + rng.normal(0, 0.01)
            return vals

        opt = SpotOptim(
            fun=noisy_mixed,
            bounds=[(-2, 2), (1, 1), ["low", "high"]],
            var_name=["x", "fixed", "level"],
            var_type=["float", "float", "factor"],
            n_initial=6,
            max_iter=10,
            repeats_initial=2,
            repeats_surrogate=2,
            seed=7,
            loggers=[JSONLLogger(path=out)],
        )
        opt.optimize()
        records = load_jsonl(out)
        iters = [r for r in records if r["type"] == "iteration"]
        assert iters
        assert "min_mean_y" in iters[0]
        assert "min_var_y" in iters[0]
        evals = [r for r in records if r["type"] == "eval"]
        assert all(ev["x"]["level"] in {"low", "high"} for ev in evals)


class TestHTMLReportLogger:
    def test_export_report_is_self_contained_and_complete(self, tmp_path: Path):
        out = tmp_path / "report.html"
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-5, 5), (-5, 5)],
            var_name=["a", "b"],
            n_initial=4,
            max_iter=8,
            seed=42,
        )
        opt.optimize()
        returned = opt.export_report(out, title="My Test Run")
        assert returned == out
        content = out.read_text(encoding="utf-8")

        # No external script/link tags
        assert not re.search(r'<script[^>]+src=["\']https?://', content, re.I)
        assert not re.search(r'<link[^>]+href=["\']https?://', content, re.I)
        assert 'http-equiv="refresh"' not in content
        assert "My Test Run" in content
        assert "Convergence History" in content
        assert "Parallel Coordinates" in content
        assert "Parameter Importance" in content
        assert "Evaluations Table" in content

        # Embedded JSON parses cleanly
        m = re.search(
            r'<script type="application/json" id="spotoptim-data">(.*?)</script>',
            content,
            re.S,
        )
        assert m is not None
        payload = json.loads(m.group(1).replace("<\\/", "</"))
        assert payload["n_evals"] == len(opt.y_)
        assert payload["var_names"] == ["a", "b"]

    def test_live_refresh_adds_then_strips_meta_refresh(self, tmp_path: Path):
        out = tmp_path / "live.html"
        seen_refresh = []

        class _Probe(BaseLogger):
            def on_iteration(self, optimizer):
                if out.exists():
                    seen_refresh.append(
                        'http-equiv="refresh"' in out.read_text(encoding="utf-8")
                    )

        html_logger = HTMLReportLogger(
            path=out, refresh_every=1, auto_refresh_seconds=3
        )
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-3, 3), (-3, 3)],
            n_initial=4,
            max_iter=8,
            seed=11,
            loggers=[html_logger, _Probe()],
        )
        opt.optimize()
        assert any(seen_refresh), "Expected auto-refresh meta tag during run"
        final_html = out.read_text(encoding="utf-8")
        assert 'http-equiv="refresh"' not in final_html

    def test_factor_and_multiobjective_pareto_in_html(self, tmp_path: Path):
        out = tmp_path / "mo.html"

        def mo_fun(X):
            arr = np.atleast_2d(X)
            out_arr = np.zeros((arr.shape[0], 2))
            for i in range(arr.shape[0]):
                x0 = float(arr[i, 0])
                x1 = 0.0 if arr[i, 1] == "fast" else 1.0
                out_arr[i, 0] = x0**2 + 0.1 * x1
                out_arr[i, 1] = (x0 - 2.0) ** 2 + 0.1 * x1
            return out_arr

        opt = SpotOptim(
            fun=mo_fun,
            bounds=[(-1, 3), ["fast", "slow"]],
            var_name=["x", "mode"],
            var_type=["float", "factor"],
            n_initial=6,
            max_iter=10,
            seed=5,
        )
        opt.optimize()
        render_html_report(opt, path=out)
        content = out.read_text(encoding="utf-8")
        m = re.search(
            r'<script type="application/json" id="spotoptim-data">(.*?)</script>',
            content,
            re.S,
        )
        assert m is not None
        payload = json.loads(m.group(1).replace("<\\/", "</"))
        assert payload["y_mo"] is not None
        assert len(payload["y_mo"]["names"]) == 2
        assert any(payload["y_mo"]["pareto"])
        assert all(row[1] in {"fast", "slow"} for row in payload["rows"])


class TestTrackioLogger:
    def test_missing_trackio_raises_helpful_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "trackio", None)
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=5,
            seed=0,
            loggers=[TrackioLogger(project="test")],
        )
        with pytest.raises(ImportError, match="spotoptim\\[trackio\\]"):
            opt.optimize()

    def test_mocked_trackio_lifecycle_and_noisy_metrics(self, monkeypatch):
        calls = {"init": [], "log": [], "finish": 0}
        fake = types.ModuleType("trackio")
        fake.init = lambda **kw: calls["init"].append(kw)
        fake.log = lambda metrics, step=None: calls["log"].append((metrics, step))
        fake.finish = lambda: calls.__setitem__("finish", calls["finish"] + 1)
        monkeypatch.setitem(sys.modules, "trackio", fake)

        rng = np.random.default_rng(3)
        logger = TrackioLogger(project="demo", name="run-1")
        opt = SpotOptim(
            fun=lambda X: np.sum(np.atleast_2d(X) ** 2, axis=1)
            + rng.normal(0, 0.05, len(np.atleast_2d(X))),
            bounds=[(-2, 2), (-2, 2)],
            n_initial=6,
            max_iter=10,
            repeats_initial=2,
            repeats_surrogate=2,
            seed=3,
            loggers=[logger],
        )
        opt.optimize()
        assert len(calls["init"]) == 1
        assert calls["init"][0]["project"] == "demo"
        assert calls["init"][0]["name"] == "run-1"
        assert calls["finish"] == 1
        # Idempotent finish
        logger.on_end(opt)
        assert calls["finish"] == 1

        step_logs = [m for m, s in calls["log"] if s is not None]
        assert step_logs
        assert "y_min" in step_logs[0]
        assert "y_mean_best" in step_logs[0]
        assert "y_var_best" in step_logs[0]


class TestTensorBoardLoggerAndBugFix:
    def test_tensorboard_logger_via_loggers_param(self, tmp_path: Path):
        tb_dir = str(tmp_path / "tb_run")
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-3, 3), (-3, 3)],
            n_initial=4,
            max_iter=7,
            seed=42,
            loggers=[TensorBoardLogger(path=tb_dir, clean=True)],
        )
        res = opt.optimize()
        assert res.success
        assert Path(tb_dir).exists()
        assert any(Path(tb_dir).iterdir())

    def test_legacy_tensorboard_noisy_branch_bug_fixed(self, monkeypatch):
        from spotoptim.utils import tensorboard as tb_mod

        scalar_tags: list[str] = []

        class _FakeWriter:
            def add_scalars(self, tag, values, step):
                scalar_tags.extend(f"{tag}/{k}" for k in values)

            def add_scalar(self, tag, value, step):
                scalar_tags.append(tag)

            def flush(self):
                pass

        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=6,
            repeats_initial=2,
            repeats_surrogate=2,
            seed=0,
        )
        opt.X_ = np.array([[0.0, 0.0], [1.0, 1.0]])
        opt.y_ = np.array([0.0, 2.0])
        opt.min_y = 0.0
        opt.min_X = np.array([0.0, 0.0])
        opt.min_mean_y = 0.0
        opt.min_var_y = 0.01
        opt.min_mean_X = np.array([0.0, 0.0])
        opt.counter = 2
        opt.success_rate = 0.5
        opt.tb_writer = _FakeWriter()

        tb_mod.write_tensorboard_scalars(opt)
        assert "y_variance_at_best" in scalar_tags
        assert "y_values/mean_best" in scalar_tags


class TestLoggerSerialization:
    def test_get_pickle_safe_optimizer_excludes_loggers(self, tmp_path: Path):
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=6,
            seed=9,
            loggers=[
                JSONLLogger(path=tmp_path / "events.jsonl"),
                HTMLReportLogger(path=tmp_path / "report.html"),
            ],
        )
        opt.optimize()
        safe = get_pickle_safe_optimizer(opt, unpickleables="file_io")
        assert safe._loggers is None


class TestGeneralizedHelpers:
    def test_console_logger_iteration_and_improvement(self):
        import io
        from spotoptim import ConsoleLogger

        buf_iter = io.StringIO()
        cl_iter = ConsoleLogger(
            mode="iteration", every=2, show_best_x=True, stream=buf_iter
        )
        assert isinstance(cl_iter, OptimizationLogger)
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=8,
            seed=1,
            loggers=[cl_iter],
        )
        opt.optimize()
        out_iter = buf_iter.getvalue()
        assert "step |" in out_iter
        assert "best_x" in out_iter
        assert "Done:" in out_iter

        buf_imp = io.StringIO()
        cl_imp = ConsoleLogger(mode="improvement", show_best_x=True, stream=buf_imp)
        opt2 = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=8,
            seed=1,
            loggers=[cl_imp],
        )
        opt2.optimize()
        assert cl_imp.improvements
        assert "[new best]" in buf_imp.getvalue()
        assert "improvements" in buf_imp.getvalue()

        with pytest.raises(ValueError, match="Unsupported mode"):
            ConsoleLogger(mode="invalid")  # type: ignore[arg-type]

    def test_notebook_plot_logger_mocked_and_fallback(self, monkeypatch):
        from spotoptim import NotebookPlotLogger

        # Fallback when IPython is unavailable
        monkeypatch.setitem(sys.modules, "IPython", None)
        monkeypatch.setitem(sys.modules, "IPython.display", None)
        nb_fallback = NotebookPlotLogger(every=1)
        assert isinstance(nb_fallback, OptimizationLogger)
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=6,
            seed=2,
            loggers=[nb_fallback],
        )
        opt.optimize()

        # Mocked IPython display
        shown = {"clear": 0, "display": 0}
        fake_ipython = types.ModuleType("IPython")
        fake_ipython.get_ipython = lambda: None
        fake_ipython.version_info = (9, 0, 0)
        fake_display = types.ModuleType("IPython.display")
        fake_display.clear_output = lambda wait=False: shown.__setitem__(
            "clear", shown["clear"] + 1
        )
        fake_display.display = lambda obj: shown.__setitem__(
            "display", shown["display"] + 1
        )
        monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
        monkeypatch.setitem(sys.modules, "IPython.display", fake_display)

        opt2 = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=7,
            seed=3,
            loggers=[NotebookPlotLogger(log_y=True, every=1, title="Test")],
        )
        opt2.optimize()
        assert shown["clear"] >= 1
        assert shown["display"] >= 1

    def test_html_helpers_and_snapshots(self, tmp_path: Path):
        from spotoptim.loggers import has_auto_refresh, load_html_report_data

        out = tmp_path / "snap.html"
        logger = HTMLReportLogger(path=out, refresh_every=1, auto_refresh_seconds=4)
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            n_initial=4,
            max_iter=7,
            seed=4,
            loggers=[logger],
        )
        opt.optimize()
        assert logger.snapshots
        assert all(s["auto_refresh"] for s in logger.snapshots)
        assert not has_auto_refresh(out)
        payload = load_html_report_data(out)
        assert payload["n_evals"] == len(opt.y_)

    def test_jsonl_to_dataframe(self, tmp_path: Path):
        from spotoptim.loggers import jsonl_to_dataframe

        out = tmp_path / "df.jsonl"
        opt = SpotOptim(
            fun=_sphere,
            bounds=[(-2, 2), (-2, 2)],
            var_name=["alpha", "beta"],
            n_initial=4,
            max_iter=7,
            seed=5,
            loggers=[JSONLLogger(path=out)],
        )
        opt.optimize()
        df_eval = jsonl_to_dataframe(out, record_type="eval")
        assert len(df_eval) == len(opt.y_)
        assert {"alpha", "beta", "y"}.issubset(df_eval.columns)
        df_iter = jsonl_to_dataframe(out, record_type="iteration")
        assert not df_iter.empty
        assert {"step", "min_y", "alpha", "beta"}.issubset(df_iter.columns)

    def test_plot_jsonl_runs_modes(self, tmp_path: Path):
        import matplotlib.pyplot as plt
        from spotoptim.plot.runs import plot_jsonl_runs

        paths = []
        for seed in (0, 1):
            p = tmp_path / f"run_{seed}.jsonl"
            SpotOptim(
                fun=_sphere,
                bounds=[(-2, 2), (-2, 2)],
                var_name=["x1", "x2"],
                n_initial=4,
                max_iter=7,
                seed=seed,
                loggers=[JSONLLogger(path=p, clean=True)],
            ).optimize()
            paths.append(p)

        for band in ("minmax", "iqr", "std"):
            fig, axes = plot_jsonl_runs(
                {"GP": paths},
                n_initial=4,
                band=band,
                design_run=paths[-1],
                show=False,
            )
            assert len(axes) == 2
            plt.close(fig)

        fig2, ax2 = plot_jsonl_runs(paths, log_y=False, show=False)
        assert ax2 is not None
        plt.close(fig2)

        with pytest.raises(ValueError, match="Unsupported band"):
            plot_jsonl_runs(paths, band="bogus", show=False)  # type: ignore[arg-type]

    def test_factor_biobjective(self):
        from spotoptim.mo import factor_biobjective

        X_str = np.array([[0.0, "fast"], [2.0, "slow"]], dtype=object)
        out_str = factor_biobjective(X_str)
        assert out_str.shape == (2, 2)
        np.testing.assert_allclose(out_str[0], [0.0, 4.4])
        np.testing.assert_allclose(out_str[1], [4.4, 0.0])

        X_idx = np.array([[0.0, 0], [2.0, 1]])
        out_idx = factor_biobjective(X_idx)
        np.testing.assert_allclose(out_idx, out_str)

        out_custom = factor_biobjective(
            np.array([[1.0, "a"], [1.0, "b"], [1.0, "c"]], dtype=object),
            levels=("a", "b", "c"),
            shift=1.0,
            trade_off=1.0,
        )
        np.testing.assert_allclose(out_custom[1], [1.5, 0.5])
