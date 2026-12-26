# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Self-contained interactive HTML report generator and logger for SpotOptim.

Uses only the Python standard library, NumPy, and SciPy — no PyTorch,
TensorBoard, Plotly, Matplotlib, or external CDN/network resources.
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import spearmanr

from .protocol import BaseLogger, _to_json_scalar

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


def _decode_full_X(
    optimizer: SpotOptimProtocol,
) -> Tuple[List[List[Any]], List[str], List[bool]]:
    """Extract full-dimension decoded X matrix, names, and categorical info."""
    X_raw = getattr(optimizer, "X_", None)
    if X_raw is None or len(X_raw) == 0:
        return [], [], []

    X_arr = np.asarray(X_raw)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)

    red_dim = bool(getattr(optimizer, "red_dim", False))
    all_var_name = getattr(optimizer, "all_var_name", None)
    var_name = getattr(optimizer, "var_name", None)
    factor_maps = getattr(optimizer, "_factor_maps", None) or {}

    if red_dim and hasattr(optimizer, "to_all_dim"):
        ident = getattr(optimizer, "ident", None)
        if ident is not None and X_arr.shape[1] != len(ident):
            X_full = np.asarray(optimizer.to_all_dim(X_arr))
        else:
            X_full = X_arr
    else:
        X_full = X_arr

    n_cols = X_full.shape[1]
    if all_var_name is not None and len(all_var_name) == n_cols:
        names = [str(n) for n in all_var_name]
    elif var_name is not None and len(var_name) == n_cols:
        names = [str(n) for n in var_name]
    else:
        names = [f"x{i}" for i in range(n_cols)]

    is_cat: List[bool] = []
    if factor_maps and hasattr(optimizer, "map_to_factor_values"):
        X_decoded = np.asarray(optimizer.map_to_factor_values(X_full), dtype=object)
    else:
        X_decoded = X_full.astype(object)

    rows: List[List[Any]] = []
    for col in range(n_cols):
        fmap = factor_maps.get(col)
        col_vals = X_decoded[:, col]
        has_str = any(isinstance(v, (str, np.str_)) for v in col_vals)
        is_cat.append(bool(fmap) or has_str)

    for row in X_decoded:
        rows.append([_to_json_scalar(v) for v in row])

    return rows, names, is_cat


def _compute_importance(
    X_numeric: np.ndarray, y: np.ndarray, names: List[str]
) -> List[Dict[str, Any]]:
    """Compute Spearman |rho| parameter importance safely."""
    items: List[Dict[str, Any]] = []
    y_arr = np.asarray(y, dtype=float).ravel()
    valid_y = np.isfinite(y_arr)
    for idx, name in enumerate(names):
        if idx >= X_numeric.shape[1]:
            items.append({"name": name, "importance": 0.0, "rho": 0.0})
            continue
        col = np.asarray(X_numeric[:, idx], dtype=float)
        mask = valid_y & np.isfinite(col)
        if mask.sum() < 3 or np.std(col[mask]) == 0 or np.std(y_arr[mask]) == 0:
            items.append({"name": name, "importance": 0.0, "rho": 0.0})
            continue
        rho = float(spearmanr(col[mask], y_arr[mask]).statistic)
        if not np.isfinite(rho):
            rho = 0.0
        items.append({"name": name, "importance": abs(rho), "rho": rho})
    items.sort(key=lambda d: d["importance"], reverse=True)
    return items


def _pareto_mask(y_mo: np.ndarray) -> List[bool]:
    """Return boolean mask of non-dominated points (minimization)."""
    n = y_mo.shape[0]
    mask = [True] * n
    for i in range(n):
        if not np.all(np.isfinite(y_mo[i])):
            mask[i] = False
            continue
        for j in range(n):
            if i == j or not np.all(np.isfinite(y_mo[j])):
                continue
            if np.all(y_mo[j] <= y_mo[i]) and np.any(y_mo[j] < y_mo[i]):
                mask[i] = False
                break
    return mask


def _extract_numeric_matrix(
    rows: List[List[Any]], is_cat: List[bool]
) -> Tuple[np.ndarray, List[Optional[List[str]]]]:
    """Build a numeric matrix for correlations/parallel coords plus category maps."""
    n_rows = len(rows)
    n_cols = len(is_cat)
    mat = np.full((n_rows, n_cols), np.nan, dtype=float)
    cat_labels: List[Optional[List[str]]] = [None] * n_cols
    for col in range(n_cols):
        if is_cat[col]:
            labels: List[str] = []
            seen: Dict[str, int] = {}
            for r in range(n_rows):
                key = str(rows[r][col])
                if key not in seen:
                    seen[key] = len(labels)
                    labels.append(key)
                mat[r, col] = float(seen[key])
            cat_labels[col] = labels
        else:
            for r in range(n_rows):
                val = rows[r][col]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    mat[r, col] = float(val)
    return mat, cat_labels


def _build_report_payload(optimizer: SpotOptimProtocol, title: str) -> Dict[str, Any]:
    """Build the JSON-serializable report payload from an optimizer instance."""
    rows, names, is_cat = _decode_full_X(optimizer)
    y_raw = getattr(optimizer, "y_", None)
    y_list: List[Optional[float]] = []
    if y_raw is not None and len(y_raw) > 0:
        y_arr = np.asarray(y_raw, dtype=float).ravel()
        y_list = [_to_json_scalar(v) for v in y_arr]  # type: ignore[misc]
    else:
        y_arr = np.array([], dtype=float)

    n_evals = len(y_list)
    best_so_far: List[Optional[float]] = []
    best_idx: Optional[int] = None
    best_y: Optional[float] = None
    running_best = float("inf")
    for idx, val in enumerate(y_list):
        if val is not None and np.isfinite(val):
            if val < running_best:
                running_best = val
                best_idx = idx
            best_so_far.append(running_best)
        else:
            best_so_far.append(None if running_best == float("inf") else running_best)

    if best_idx is not None:
        best_y = float(running_best)
    else:
        opt_best_y = getattr(optimizer, "best_y_", None)
        if opt_best_y is not None:
            best_y = _to_json_scalar(opt_best_y)  # type: ignore[assignment]

    best_x_dict: Dict[str, Any] = {}
    if best_idx is not None and best_idx < len(rows):
        best_x_dict = {names[i]: rows[best_idx][i] for i in range(len(names))}

    if rows and len(y_arr) == len(rows):
        X_num, cat_labels = _extract_numeric_matrix(rows, is_cat)
        importance = _compute_importance(X_num, y_arr, names)
        x_num_rows = [[_to_json_scalar(v) for v in r] for r in X_num]
    else:
        cat_labels = [None] * len(names)
        importance = []
        x_num_rows = []

    y_mo_payload: Optional[Dict[str, Any]] = None
    y_mo_raw = getattr(optimizer, "y_mo", None)
    if y_mo_raw is not None:
        y_mo_arr = np.asarray(y_mo_raw, dtype=float)
        if y_mo_arr.ndim == 2 and y_mo_arr.shape[1] >= 2 and y_mo_arr.shape[0] > 0:
            obj_names = getattr(optimizer, "objective_names", None)
            if obj_names is not None and len(obj_names) == y_mo_arr.shape[1]:
                mo_names = [str(o) for o in obj_names]
            else:
                mo_names = [f"f{i}" for i in range(y_mo_arr.shape[1])]
            y_mo_payload = {
                "names": mo_names,
                "values": [[_to_json_scalar(v) for v in r] for r in y_mo_arr],
                "pareto": _pareto_mask(y_mo_arr),
            }

    return {
        "title": title,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "acquisition": _to_json_scalar(getattr(optimizer, "acquisition", None)),
        "seed": _to_json_scalar(getattr(optimizer, "seed", None)),
        "n_evals": n_evals,
        "n_iter": int(getattr(optimizer, "n_iter_", 0)),
        "success_rate": _to_json_scalar(getattr(optimizer, "success_rate", None)),
        "best_y": best_y,
        "best_idx": best_idx,
        "best_x": best_x_dict,
        "var_names": names,
        "is_cat": is_cat,
        "cat_labels": cat_labels,
        "rows": rows,
        "x_num": x_num_rows,
        "y": y_list,
        "best_so_far": best_so_far,
        "importance": importance,
        "y_mo": y_mo_payload,
    }


_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  {refresh_meta}
  <title>{escaped_title}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f6f8fa;
      --card: #ffffff;
      --text: #1f2328;
      --muted: #59636e;
      --border: #d0d7de;
      --accent: #0969da;
      --accent2: #1a7f37;
      --warn: #d1242f;
      --grid: #eaeef2;
      --row-hover: #f0f6fc;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0d1117;
        --card: #161b22;
        --text: #e6edf3;
        --muted: #8b949e;
        --border: #30363d;
        --accent: #58a6ff;
        --accent2: #3fb950;
        --warn: #f85149;
        --grid: #21262d;
        --row-hover: #1f2937;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 1.5rem;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      line-height: 1.45;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }}
    header h1 {{ margin: 0; font-size: 1.5rem; }}
    header .meta {{ color: var(--muted); font-size: 0.88rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.85rem;
      margin-bottom: 1.25rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.1rem;
      margin-bottom: 1.1rem;
    }}
    .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 1.25rem; font-weight: 700; margin-top: 0.2rem; word-break: break-word; }}
    .kpi .sub {{ color: var(--muted); font-size: 0.82rem; margin-top: 0.2rem; }}
    .card-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      margin-bottom: 0.75rem;
    }}
    .card-head h2 {{ margin: 0; font-size: 1.05rem; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.65rem; font-size: 0.88rem; }}
    button, input[type="search"] {{
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.32rem 0.65rem;
      font-size: 0.86rem;
    }}
    button {{ cursor: pointer; }}
    button:hover {{ border-color: var(--accent); }}
    svg {{ width: 100%; height: auto; display: block; }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1.1rem;
    }}
    .slice-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 0.9rem;
    }}
    .table-wrap {{ overflow-x: auto; max-height: 460px; overflow-y: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{
      padding: 0.45rem 0.65rem;
      border-bottom: 1px solid var(--border);
      text-align: right;
      white-space: nowrap;
    }}
    th {{
      position: sticky;
      top: 0;
      background: var(--card);
      cursor: pointer;
      user-select: none;
      font-weight: 600;
    }}
    tr:hover td {{ background: var(--row-hover); }}
    tr.best-row td {{ font-weight: 700; color: var(--accent2); }}
    .tooltip {{
      position: fixed;
      pointer-events: none;
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.45rem 0.6rem;
      font-size: 0.8rem;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
      display: none;
      z-index: 999;
      max-width: 320px;
    }}
    .muted {{ color: var(--muted); font-size: 0.86rem; }}
    .hidden {{ display: none; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1 id="report-title">{escaped_title}</h1>
      <div class="meta" id="report-meta"></div>
    </div>
    <div class="meta">Generated locally by <strong>spotoptim</strong> (offline, zero external assets)</div>
  </header>

  <section class="kpi-grid" id="kpis"></section>

  <section class="card">
    <div class="card-head">
      <h2>Convergence History</h2>
      <div class="controls">
        <button id="toggle-log" type="button">Scale: Linear</button>
      </div>
    </div>
    <div id="conv-chart"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Parallel Coordinates (X vs. y)</h2>
      <div class="controls">
        <label for="topk-slider">Top <strong id="topk-label">100%</strong></label>
        <input id="topk-slider" type="range" min="10" max="100" step="5" value="100">
      </div>
    </div>
    <div id="pcp-chart"></div>
  </section>

  <div class="two-col">
    <section class="card">
      <div class="card-head"><h2>Parameter Importance (Spearman |&rho;|)</h2></div>
      <div id="imp-chart"></div>
    </section>
    <section class="card hidden" id="pareto-card">
      <div class="card-head"><h2>Multi-Objective Pareto Front</h2></div>
      <div id="pareto-chart"></div>
    </section>
  </div>

  <section class="card">
    <div class="card-head"><h2>1D Parameter Slices (x<sub>i</sub> vs. y)</h2></div>
    <div class="slice-grid" id="slice-grid"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Evaluations Table</h2>
      <div class="controls">
        <input id="table-search" type="search" placeholder="Filter rows...">
        <button id="csv-btn" type="button">Download CSV</button>
      </div>
    </div>
    <div class="table-wrap">
      <table id="eval-table">
        <thead></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <div class="tooltip" id="tooltip"></div>
  <script type="application/json" id="spotoptim-data">{safe_json}</script>
  <script>
  (function () {{
    "use strict";
    const data = JSON.parse(document.getElementById("spotoptim-data").textContent);
    const tip = document.getElementById("tooltip");
    const NS = "http://www.w3.org/2000/svg";

    function el(tag, attrs, parent) {{
      const node = document.createElementNS(NS, tag);
      if (attrs) {{
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      }}
      if (parent) parent.appendChild(node);
      return node;
    }}

    function fmt(v) {{
      if (v === null || v === undefined) return "—";
      if (typeof v === "number") {{
        if (Math.abs(v) !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3)) return v.toExponential(3);
        return Number(v.toFixed(5)).toString();
      }}
      return String(v);
    }}

    function showTip(evt, text) {{
      tip.textContent = text;
      tip.style.display = "block";
      tip.style.left = Math.min(evt.clientX + 12, window.innerWidth - 340) + "px";
      tip.style.top = (evt.clientY + 12) + "px";
    }}
    function hideTip() {{ tip.style.display = "none"; }}

    function colorForT(t) {{
      const clamped = Math.max(0, Math.min(1, t));
      const hue = 220 - clamped * 200;
      return "hsl(" + hue.toFixed(0) + ", 78%, 48%)";
    }}

    document.getElementById("report-meta").textContent =
      "Generated " + data.generated_at +
      (data.acquisition ? " · acquisition: " + data.acquisition : "") +
      (data.seed !== null ? " · seed: " + data.seed : "");

    // KPIs
    const kpiBox = document.getElementById("kpis");
    const bestXText = Object.entries(data.best_x || {{}})
      .map(([k, v]) => k + "=" + fmt(v))
      .join(", ") || "—";
    const kpis = [
      ["Best y", fmt(data.best_y), data.best_idx !== null ? "eval #" + data.best_idx : ""],
      ["Evaluations", String(data.n_evals), ""],
      ["Iterations", String(data.n_iter), ""],
      ["Success Rate", data.success_rate !== null ? (data.success_rate * 100).toFixed(1) + "%" : "—", ""],
      ["Best X", bestXText, ""],
    ];
    for (const [label, value, sub] of kpis) {{
      const d = document.createElement("div");
      d.className = "card kpi";
      const l = document.createElement("div"); l.className = "label"; l.textContent = label;
      const v = document.createElement("div"); v.className = "value"; v.textContent = value;
      d.appendChild(l); d.appendChild(v);
      if (sub) {{ const s = document.createElement("div"); s.className = "sub"; s.textContent = sub; d.appendChild(s); }}
      kpiBox.appendChild(d);
    }}

    // Convergence Plot
    let useLog = false;
    function renderConvergence() {{
      const box = document.getElementById("conv-chart");
      box.innerHTML = "";
      const pts = data.y.map((y, i) => ({{ i, y, best: data.best_so_far[i] }}))
        .filter(p => p.y !== null && (!useLog || p.y > 0));
      if (!pts.length) {{
        box.innerHTML = '<p class="muted">No plottable evaluations.</p>';
        return;
      }}
      const W = 860, H = 290, pad = {{ l: 64, r: 22, t: 16, b: 36 }};
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const xs = pts.map(p => p.i);
      const yVals = pts.flatMap(p => (p.best !== null && (!useLog || p.best > 0)) ? [p.y, p.best] : [p.y]);
      const tf = y => useLog ? Math.log10(y) : y;
      const xmin = Math.min(...xs), xmax = Math.max(...xs) || 1;
      let ymin = Math.min(...yVals.map(tf)), ymax = Math.max(...yVals.map(tf));
      if (ymin === ymax) {{ ymin -= 1; ymax += 1; }}
      const sx = x => pad.l + ((x - xmin) / Math.max(1, xmax - xmin)) * pw;
      const sy = y => pad.t + (1 - (tf(y) - ymin) / (ymax - ymin)) * ph;

      const svg = el("svg", {{ viewBox: "0 0 " + W + " " + H }}, box);
      for (let g = 0; g <= 4; g++) {{
        const gy = pad.t + (g / 4) * ph;
        el("line", {{ x1: pad.l, x2: W - pad.r, y1: gy, y2: gy, stroke: "var(--grid)" }}, svg);
        const val = ymax - (g / 4) * (ymax - ymin);
        const lbl = useLog ? Math.pow(10, val) : val;
        const t = el("text", {{ x: pad.l - 8, y: gy + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 }}, svg);
        t.textContent = fmt(lbl);
      }}
      el("text", {{ x: W / 2, y: H - 6, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }}, svg).textContent = "Evaluation index";

      // Best-so-far step path
      let dPath = "";
      let prevY = null;
      for (const p of pts) {{
        if (p.best === null || (useLog && p.best <= 0)) continue;
        const px = sx(p.i), py = sy(p.best);
        dPath += (dPath === "" ? "M" + px + "," + py : "L" + px + "," + prevY + "L" + px + "," + py);
        prevY = py;
      }}
      if (dPath) el("path", {{ d: dPath, fill: "none", stroke: "var(--accent)", "stroke-width": 2.2 }}, svg);

      for (const p of pts) {{
        const isBest = p.i === data.best_idx;
        const c = el("circle", {{
          cx: sx(p.i), cy: sy(p.y), r: isBest ? 5.5 : 3.2,
          fill: isBest ? "var(--accent2)" : "var(--muted)", opacity: isBest ? 1 : 0.72
        }}, svg);
        c.addEventListener("mousemove", e => showTip(e, "eval #" + p.i + " | y=" + fmt(p.y) + " | best=" + fmt(p.best)));
        c.addEventListener("mouseleave", hideTip);
      }}
    }}
    document.getElementById("toggle-log").addEventListener("click", function () {{
      useLog = !useLog;
      this.textContent = "Scale: " + (useLog ? "Log10" : "Linear");
      renderConvergence();
    }});
    renderConvergence();

    // Parallel Coordinates
    function renderPCP(topPct) {{
      const box = document.getElementById("pcp-chart");
      box.innerHTML = "";
      if (!data.x_num.length || !data.var_names.length) {{
        box.innerHTML = '<p class="muted">No points to display.</p>';
        return;
      }}
      const dims = [...data.var_names, "y"];
      const valid = data.x_num.map((r, i) => ({{ i, vals: [...r, data.y[i]], y: data.y[i] }}))
        .filter(d => d.y !== null && d.vals.every(v => v !== null));
      if (!valid.length) {{
        box.innerHTML = '<p class="muted">No complete finite points to display.</p>';
        return;
      }}
      const sorted = [...valid].sort((a, b) => a.y - b.y);
      const keepN = Math.max(1, Math.ceil((topPct / 100) * sorted.length));
      const kept = new Set(sorted.slice(0, keepN).map(d => d.i));
      const yMin = sorted[0].y, yMax = sorted[sorted.length - 1].y;
      const ySpan = yMax - yMin || 1;

      const W = Math.max(760, dims.length * 115), H = 300, pad = {{ l: 48, r: 48, t: 28, b: 28 }};
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const axX = idx => pad.l + (idx / Math.max(1, dims.length - 1)) * pw;
      const ranges = dims.map((_, d) => {{
        const vs = valid.map(r => r.vals[d]);
        const mn = Math.min(...vs), mx = Math.max(...vs);
        return [mn, mx === mn ? mn + 1 : mx];
      }});
      const axY = (d, v) => {{
        const [mn, mx] = ranges[d];
        return pad.t + (1 - (v - mn) / (mx - mn)) * ph;
      }};

      const svg = el("svg", {{ viewBox: "0 0 " + W + " " + H }}, box);
      // Draw lines (non-best first)
      for (const r of valid) {{
        const inKeep = kept.has(r.i);
        const t = 1 - (r.y - yMin) / ySpan; // 1 = best, 0 = worst
        const pts = r.vals.map((v, d) => axX(d) + "," + axY(d, v)).join(" ");
        const pl = el("polyline", {{
          points: pts, fill: "none",
          stroke: inKeep ? colorForT(t) : "var(--border)",
          "stroke-width": r.i === data.best_idx ? 3 : (inKeep ? 1.4 : 0.8),
          opacity: r.i === data.best_idx ? 1 : (inKeep ? 0.65 : 0.2)
        }}, svg);
        pl.addEventListener("mousemove", e => {{
          const txt = "eval #" + r.i + " | y=" + fmt(r.y) + " | " +
            data.var_names.map((n, k) => n + "=" + fmt(data.rows[r.i][k])).join(", ");
          showTip(e, txt);
        }});
        pl.addEventListener("mouseleave", hideTip);
      }}
      dims.forEach((name, d) => {{
        const x = axX(d);
        el("line", {{ x1: x, x2: x, y1: pad.t, y2: H - pad.b, stroke: "var(--muted)", "stroke-width": 1.2 }}, svg);
        el("text", {{ x: x, y: pad.t - 10, "text-anchor": "middle", fill: "var(--text)", "font-size": 11, "font-weight": 600 }}, svg).textContent = name;
        el("text", {{ x: x, y: pad.t + 2, dx: 5, fill: "var(--muted)", "font-size": 10 }}, svg).textContent = fmt(ranges[d][1]);
        el("text", {{ x: x, y: H - pad.b + 14, "text-anchor": "middle", fill: "var(--muted)", "font-size": 10 }}, svg).textContent = fmt(ranges[d][0]);
      }});
    }}
    document.getElementById("topk-slider").addEventListener("input", function () {{
      document.getElementById("topk-label").textContent = this.value + "%";
      renderPCP(Number(this.value));
    }});
    renderPCP(100);

    // Parameter Importance
    (function renderImportance() {{
      const box = document.getElementById("imp-chart");
      if (!data.importance.length) {{
        box.innerHTML = '<p class="muted">Not enough data for importance analysis.</p>';
        return;
      }}
      const W = 460, rowH = 26, H = Math.max(120, data.importance.length * rowH + 24);
      const padL = 120, padR = 54, bw = W - padL - padR;
      const svg = el("svg", {{ viewBox: "0 0 " + W + " " + H }}, box);
      data.importance.forEach((it, idx) => {{
        const y = 12 + idx * rowH;
        el("text", {{ x: padL - 8, y: y + 14, "text-anchor": "end", fill: "var(--text)", "font-size": 11 }}, svg).textContent = it.name;
        const w = Math.max(0, Math.min(1, it.importance)) * bw;
        const bar = el("rect", {{ x: padL, y: y + 3, width: w, height: 15, rx: 3, fill: "var(--accent)" }}, svg);
        bar.addEventListener("mousemove", e => showTip(e, it.name + ": |rho|=" + it.importance.toFixed(3) + " (rho=" + it.rho.toFixed(3) + ")"));
        bar.addEventListener("mouseleave", hideTip);
        el("text", {{ x: padL + w + 6, y: y + 14, fill: "var(--muted)", "font-size": 10 }}, svg).textContent = it.importance.toFixed(3);
      }});
    }})();

    // Multi-objective Pareto Front
    if (data.y_mo && data.y_mo.names.length >= 2) {{
      document.getElementById("pareto-card").classList.remove("hidden");
      const box = document.getElementById("pareto-chart");
      const pts = data.y_mo.values.map((v, i) => ({{ x: v[0], y: v[1], p: data.y_mo.pareto[i], i }}))
        .filter(d => d.x !== null && d.y !== null);
      if (pts.length) {{
        const W = 460, H = 260, pad = {{ l: 56, r: 20, t: 16, b: 36 }};
        const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
        const xmin = Math.min(...pts.map(d => d.x)), xmax = Math.max(...pts.map(d => d.x)) || xmin + 1;
        const ymin = Math.min(...pts.map(d => d.y)), ymax = Math.max(...pts.map(d => d.y)) || ymin + 1;
        const sx = x => pad.l + ((x - xmin) / (xmax - xmin || 1)) * pw;
        const sy = y => pad.t + (1 - (y - ymin) / (ymax - ymin || 1)) * ph;
        const svg = el("svg", {{ viewBox: "0 0 " + W + " " + H }}, box);
        el("text", {{ x: W / 2, y: H - 6, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }}, svg).textContent = data.y_mo.names[0];
        el("text", {{ x: 14, y: H / 2, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11, transform: "rotate(-90 14 " + (H / 2) + ")" }}, svg).textContent = data.y_mo.names[1];
        for (const d of pts) {{
          const c = el("circle", {{
            cx: sx(d.x), cy: sy(d.y), r: d.p ? 5 : 3.2,
            fill: d.p ? "var(--accent2)" : "var(--muted)", opacity: d.p ? 1 : 0.55
          }}, svg);
          c.addEventListener("mousemove", e => showTip(e, "eval #" + d.i + (d.p ? " [Pareto]" : "") + " | " + data.y_mo.names[0] + "=" + fmt(d.x) + ", " + data.y_mo.names[1] + "=" + fmt(d.y)));
          c.addEventListener("mouseleave", hideTip);
        }}
      }}
    }}

    // 1D Slice Grid
    (function renderSlices() {{
      const grid = document.getElementById("slice-grid");
      data.var_names.forEach((name, d) => {{
        const wrap = document.createElement("div");
        const pts = data.x_num.map((r, i) => ({{ x: r[d], y: data.y[i], raw: data.rows[i][d], i }}))
          .filter(p => p.x !== null && p.y !== null);
        if (!pts.length) return;
        const W = 280, H = 190, pad = {{ l: 48, r: 14, t: 22, b: 30 }};
        const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
        const xmin = Math.min(...pts.map(p => p.x)), xmax = Math.max(...pts.map(p => p.x));
        const ymin = Math.min(...pts.map(p => p.y)), ymax = Math.max(...pts.map(p => p.y));
        const sx = x => xmax === xmin ? pad.l + pw / 2 : pad.l + ((x - xmin) / (xmax - xmin)) * pw;
        const sy = y => ymax === ymin ? pad.t + ph / 2 : pad.t + (1 - (y - ymin) / (ymax - ymin)) * ph;
        const svg = el("svg", {{ viewBox: "0 0 " + W + " " + H }}, wrap);
        el("text", {{ x: W / 2, y: 14, "text-anchor": "middle", fill: "var(--text)", "font-size": 11, "font-weight": 600 }}, svg).textContent = name;
        el("line", {{ x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b, stroke: "var(--border)" }}, svg);
        el("line", {{ x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b, stroke: "var(--border)" }}, svg);
        if (data.is_cat[d] && data.cat_labels[d]) {{
          data.cat_labels[d].forEach((lbl, idx) => {{
            el("text", {{ x: sx(idx), y: H - pad.b + 14, "text-anchor": "middle", fill: "var(--muted)", "font-size": 9 }}, svg).textContent = lbl;
          }});
        }} else {{
          el("text", {{ x: pad.l, y: H - pad.b + 14, fill: "var(--muted)", "font-size": 9 }}, svg).textContent = fmt(xmin);
          el("text", {{ x: W - pad.r, y: H - pad.b + 14, "text-anchor": "end", fill: "var(--muted)", "font-size": 9 }}, svg).textContent = fmt(xmax);
        }}
        for (const p of pts) {{
          const isBest = p.i === data.best_idx;
          const c = el("circle", {{
            cx: sx(p.x), cy: sy(p.y), r: isBest ? 5 : 3,
            fill: isBest ? "var(--accent2)" : "var(--accent)", opacity: isBest ? 1 : 0.72
          }}, svg);
          c.addEventListener("mousemove", e => showTip(e, "eval #" + p.i + " | " + name + "=" + fmt(p.raw) + " | y=" + fmt(p.y)));
          c.addEventListener("mouseleave", hideTip);
        }}
        grid.appendChild(wrap);
      }});
    }})();

    // Sortable & Searchable Evaluation Table
    const cols = ["eval", ...data.var_names, "y"];
    let sortCol = "y", sortAsc = true;
    const thead = document.querySelector("#eval-table thead");
    const tbody = document.querySelector("#eval-table tbody");
    const trHead = document.createElement("tr");
    cols.forEach(c => {{
      const th = document.createElement("th");
      th.textContent = c;
      th.addEventListener("click", () => {{
        if (sortCol === c) sortAsc = !sortAsc; else {{ sortCol = c; sortAsc = true; }}
        renderTable();
      }});
      trHead.appendChild(th);
    }});
    thead.appendChild(trHead);

    function renderTable() {{
      const q = document.getElementById("table-search").value.trim().toLowerCase();
      let items = data.rows.map((r, i) => {{
        const obj = {{ eval: i, y: data.y[i] }};
        data.var_names.forEach((n, k) => obj[n] = r[k]);
        return obj;
      }});
      if (q) {{
        items = items.filter(o => cols.some(c => String(o[c] ?? "").toLowerCase().includes(q)));
      }}
      items.sort((a, b) => {{
        const va = a[sortCol], vb = b[sortCol];
        if (va === vb) return 0;
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
        return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
      }});
      tbody.innerHTML = "";
      for (const o of items) {{
        const tr = document.createElement("tr");
        if (o.eval === data.best_idx) tr.className = "best-row";
        cols.forEach(c => {{
          const td = document.createElement("td");
          td.textContent = fmt(o[c]);
          tr.appendChild(td);
        }});
        tbody.appendChild(tr);
      }}
    }}
    document.getElementById("table-search").addEventListener("input", renderTable);
    renderTable();

    document.getElementById("csv-btn").addEventListener("click", () => {{
      const esc = v => {{
        const s = v === null || v === undefined ? "" : String(v);
        return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }};
      const lines = [cols.map(esc).join(",")];
      data.rows.forEach((r, i) => {{
        lines.push([i, ...r, data.y[i]].map(esc).join(","));
      }});
      const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "spotoptim_evaluations.csv";
      a.click();
    }});
  }})();
  </script>
</body>
</html>
"""


def render_html_report(
    optimizer: SpotOptimProtocol,
    path: Union[str, Path] = "spotoptim_report.html",
    title: Optional[str] = None,
    open_browser: bool = False,
    auto_refresh_seconds: Optional[int] = None,
) -> Path:
    """Render a self-contained interactive HTML report for an optimizer run.

    Args:
        optimizer: SpotOptim instance containing evaluated points.
        path: Destination path for the HTML file.
        title: Optional report heading. Defaults to ``"SpotOptim Optimization Report"``.
        open_browser: If ``True``, open the generated report in the default browser.
        auto_refresh_seconds: Optional positive integer to inject a
            ``<meta http-equiv="refresh">`` tag for live monitoring.

    Returns:
        Path to the written HTML report file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    report_title = title or "SpotOptim Optimization Report"
    payload = _build_report_payload(optimizer, report_title)

    # Prevent accidental </script> termination inside embedded JSON.
    safe_json = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    refresh_meta = ""
    if auto_refresh_seconds is not None and auto_refresh_seconds > 0:
        refresh_meta = (
            f'<meta http-equiv="refresh" content="{int(auto_refresh_seconds)}">'
        )

    doc = _HTML_TEMPLATE.format(
        refresh_meta=refresh_meta,
        escaped_title=html.escape(report_title),
        safe_json=safe_json,
    )

    # Atomic write so live browser refreshes never observe a partial file.
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(doc)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    if open_browser:
        webbrowser.open(target.resolve().as_uri())

    return target


_DATA_SCRIPT_RE = re.compile(
    r'<script type="application/json" id="spotoptim-data">(.*?)</script>', re.S
)


def load_html_report_data(path: Union[str, Path]) -> Dict[str, Any]:
    """Extract and parse the embedded JSON payload from a SpotOptim HTML report.

    Args:
        path: Path to an HTML report generated by ``render_html_report()`` or
            ``HTMLReportLogger``.

    Returns:
        Parsed payload dictionary containing run metadata, evaluations,
        importance scores, and optional multi-objective Pareto data.
    """
    text = Path(path).read_text(encoding="utf-8")
    match = _DATA_SCRIPT_RE.search(text)
    if match is None:
        raise ValueError(f"No embedded spotoptim report data found in {path}")
    return json.loads(match.group(1).replace("<\\/", "</"))


def has_auto_refresh(path: Union[str, Path]) -> bool:
    """Return ``True`` if an HTML report contains an auto-refresh meta tag."""
    return 'http-equiv="refresh"' in Path(path).read_text(encoding="utf-8")


class HTMLReportLogger(BaseLogger):
    """Logger that writes a self-contained interactive HTML report.

    Args:
        path: Output HTML file path.
        title: Optional report heading.
        refresh_every: If set to a positive integer, rewrite the report every
            ``refresh_every`` iterations with an auto-refresh meta tag so a
            browser tab updates live.
        auto_refresh_seconds: Browser refresh interval used during live
            updates. Removed automatically when the final report is written.
        open_browser: If ``True``, open the final report in the default browser.
    """

    def __init__(
        self,
        path: Union[str, Path] = "spotoptim_report.html",
        title: Optional[str] = None,
        refresh_every: Optional[int] = None,
        auto_refresh_seconds: int = 5,
        open_browser: bool = False,
    ) -> None:
        self.path: Path = Path(path)
        self.title: Optional[str] = title
        self.refresh_every: Optional[int] = refresh_every
        self.auto_refresh_seconds: int = auto_refresh_seconds
        self.open_browser: bool = open_browser
        self._iter_count: int = 0
        self.snapshots: List[Dict[str, Any]] = []

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Reset iteration counter and recorded snapshots at run start."""
        self._iter_count = 0
        self.snapshots = []

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Optionally rewrite the report periodically with auto-refresh."""
        self._iter_count += 1
        if self.refresh_every is not None and self.refresh_every > 0:
            if self._iter_count % self.refresh_every == 0:
                render_html_report(
                    optimizer,
                    path=self.path,
                    title=self.title,
                    open_browser=False,
                    auto_refresh_seconds=self.auto_refresh_seconds,
                )
                y_arr = getattr(optimizer, "y_", None)
                self.snapshots.append(
                    {
                        "step": int(getattr(optimizer, "counter", 0)),
                        "n_evals": int(len(y_arr)) if y_arr is not None else 0,
                        "best_y": _to_json_scalar(getattr(optimizer, "min_y", None)),
                        "auto_refresh": has_auto_refresh(self.path),
                    }
                )

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Write the final static report without auto-refresh."""
        render_html_report(
            optimizer,
            path=self.path,
            title=self.title,
            open_browser=self.open_browser,
            auto_refresh_seconds=None,
        )
