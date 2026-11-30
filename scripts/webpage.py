#!/usr/bin/env python3
"""Generate an interactive HTML dashboard at resources/index.html."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "resources" / "index.html"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SRS Benchmark — Interactive Results (__SPLIT__)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --seg-bg: #f1f5f9;
      --th-bg: #f8fafc;
      --hover: #f1f5f9;
      --best: #dcfce7;
      --best-text: #166534;
    }
    html[data-theme="dark"] {
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-soft: #1e3a5f;
      --seg-bg: #1e293b;
      --th-bg: #162032;
      --hover: #1e293b;
      --best: #14532d;
      --best-text: #bbf7d0;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      transition: background 0.15s, color 0.15s;
    }
    .container { max-width: 1320px; margin: 0 auto; padding: 20px 20px 48px; }
    header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 18px;
    }
    .theme-btn {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      margin-top: 2px;
    }
    .theme-btn:hover { border-color: var(--accent); background: var(--accent-soft); }
    h1 { margin: 0 0 3px; font-size: 1.65rem; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin: 0; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      margin-bottom: 18px;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .controls-top {
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .control-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .label { font-size: 0.82rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .seg {
      display: inline-flex;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      background: var(--seg-bg);
    }
    .seg button {
      border: none;
      background: transparent;
      padding: 7px 14px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      color: var(--muted);
    }
    .seg button.active { background: var(--accent); color: #fff; }
    select, .btn {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 0.86rem;
      background: var(--card);
      color: var(--text);
      cursor: pointer;
    }
    .btn:hover { background: var(--accent-soft); border-color: var(--accent); }
    .model-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      max-height: 145px;
      overflow-y: auto;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      font-size: 0.8rem;
      cursor: pointer;
      user-select: none;
      background: var(--card);
      color: var(--text);
      transition: all 0.12s;
    }
    .chip.selected {
      background: var(--accent-soft);
      border-color: var(--accent);
      font-weight: 600;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
    #chart { width: 100%; height: 560px; }
    .section-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
    }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    th {
      background: var(--th-bg);
      font-weight: 600;
      cursor: pointer;
      user-select: none;
      position: sticky;
      top: 0;
    }
    th:hover { background: var(--accent-soft); }
    th.sorted { color: var(--accent); }
    tr:hover td { background: var(--hover); }
    td.best { background: var(--best); color: var(--best-text); font-weight: 700; }
    .ci { color: var(--muted); font-size: 0.78rem; }
    td.best .ci { color: var(--best-text); opacity: 0.85; }
    .meta-line { font-size: 0.84rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>SRS Benchmark — Interactive Explorer</h1>
        <p class="subtitle" id="metaSubtitle"></p>
      </div>
      <button class="theme-btn" id="themeToggle" title="Toggle Light/Dark theme"></button>
    </header>

    <section class="card">
      <div class="controls-top">
        <div class="control-group">
          <span class="label">Mode</span>
          <div class="seg" id="modeToggle">
            <button data-mode="day" class="active">Day-level</button>
            <button data-mode="sec">Second-level</button>
          </div>
          <span class="label" style="margin-left: 10px;">Stage</span>
          <select id="stageSelect"></select>
        </div>
        <div class="control-group">
          <span class="label">Models</span>
          <button class="btn" id="btnAll">All</button>
          <button class="btn" id="btnTop10">Top 10</button>
          <button class="btn" id="btnFsrs">FSRS only</button>
          <button class="btn" id="btnNonFsrs">Non-FSRS</button>
          <button class="btn" id="btnClear">Clear</button>
        </div>
      </div>
      <div class="model-bar" id="modelBar"></div>
    </section>

    <section class="card">
      <div class="section-header">
        <div>
          <strong style="font-size: 1.02rem;">Scheduling Efficiency Curve</strong>
          <span class="meta-line" style="margin-left: 8px;">(Y-axis zoom/pan only; scroll or drag vertically, double-click to reset)</span>
        </div>
      </div>
      <div id="chart"></div>
    </section>

    <section class="card">
      <div class="section-header">
        <strong style="font-size: 1.02rem;">Leaderboard Table</strong>
        <div class="control-group">
          <span class="label">Sort by</span>
          <select id="sortSelect">
            <option value="log_loss">LogLoss ↓</option>
            <option value="scheduling_primary" id="optPrimaryDr">Scheduling@90% ↑</option>
            <option value="scheduling_secondary" id="optSecondaryDr">Scheduling@80% ↑</option>
            <option value="auc">AUC ↑</option>
            <option value="name">Algorithm (A–Z)</option>
          </select>
        </div>
      </div>
      <div class="table-wrap">
        <table id="leaderboard">
          <thead>
            <tr>
              <th data-key="name">Algorithm</th>
              <th data-key="scheduling_primary" id="thPrimaryDr">Scheduling@90% ↑</th>
              <th data-key="scheduling_secondary" id="thSecondaryDr">Scheduling@80% ↑</th>
              <th data-key="log_loss">LogLoss ↓</th>
              <th data-key="auc">AUC ↑</th>
              <th data-key="n">Users</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    const DATA = __PAYLOAD_JSON__;
    const PALETTE = [
      "#ef4444", "#3b82f6", "#22c55e", "#f97316", "#a855f7",
      "#eab308", "#06b6d4", "#ec4899", "#14b8a6", "#94a3b8",
      "#84cc16", "#f59e0b", "#6366f1", "#fb7185", "#38bdf8",
      "#10b981", "#fb923c", "#c084fc", "#64748b", "#f43f5e", "#2dd4bf"
    ];

    // Auto-detect system theme, fallback to dark if unsupported, allow manual toggle
    function detectInitialTheme() {
      const saved = localStorage.getItem("srs-bench-theme");
      if (saved === "dark" || saved === "light") return saved;
      if (window.matchMedia) {
        if (window.matchMedia("(prefers-color-scheme: light)").matches) return "light";
        if (window.matchMedia("(prefers-color-scheme: dark)").matches) return "dark";
      }
      return "dark";
    }
    let currentTheme = detectInitialTheme();

    function applyTheme(theme) {
      currentTheme = theme;
      document.documentElement.setAttribute("data-theme", theme);
      document.getElementById("themeToggle").textContent = theme === "dark" ? "☀ Light" : "☾ Dark";
    }

    const availableModes = Object.keys(DATA);
    let currentMode = availableModes.includes("day") ? "day" : availableModes[0];
    let currentStage = "all";
    let sortKey = "log_loss";
    let sortAsc = true;
    const allAlgos = Array.from(
      new Set(availableModes.flatMap(m => Object.keys(DATA[m].stages.all || {})))
    ).sort();
    const colorMap = Object.fromEntries(allAlgos.map((a, i) => [a, PALETTE[i % PALETTE.length]]));
    let selected = new Set(allAlgos);

    function currentSummary() { return DATA[currentMode]; }
    function stageData() { return currentSummary().stages[currentStage] || {}; }
    function primaryDr() {
      const meta = currentSummary().meta;
      const drs = (meta.target_drs || []).map(String);
      const p = String(meta.primary_dr ?? 90);
      return drs.includes(p) ? p : (drs[0] || p);
    }
    function secondaryDr() {
      const meta = currentSummary().meta;
      const drs = (meta.target_drs || []).map(String);
      const p = primaryDr();
      if (drs.includes("80") && p !== "80") return "80";
      return drs.find(d => d !== p) || p;
    }

    function populateStages() {
      const sel = document.getElementById("stageSelect");
      const stages = Object.keys(currentSummary().stages);
      sel.innerHTML = stages.map(s => `<option value="${s}">${s}</option>`).join("");
      if (!stages.includes(currentStage)) currentStage = stages[0];
      sel.value = currentStage;
    }

    function renderModelBar() {
      const bar = document.getElementById("modelBar");
      const algos = Object.keys(stageData()).sort();
      bar.innerHTML = algos.map(algo => `
        <span class="chip ${selected.has(algo) ? "selected" : ""}" data-algo="${algo}">
          <span class="dot" style="background:${colorMap[algo]}"></span>${algo}
        </span>
      `).join("");
      bar.querySelectorAll(".chip").forEach(el => {
        el.onclick = () => {
          const a = el.dataset.algo;
          if (selected.has(a)) selected.delete(a); else selected.add(a);
          renderAll();
        };
      });
    }

    function getRows() {
      const st = stageData();
      const pDr = primaryDr();
      const sDr = secondaryDr();
      return Object.keys(st)
        .filter(a => selected.has(a))
        .map(algo => {
          const d = st[algo];
          const drP = d.scheduling?.[pDr];
          const drS = d.scheduling?.[sDr];
          const nUsers = Math.max(
            0,
            d.log_loss?.n ?? 0,
            d.auc?.n ?? 0,
            ...Object.values(d.scheduling || {}).map(v => v?.n ?? 0),
          );
          return {
            name: algo,
            scheduling_primary: drP?.skill ?? null,
            scheduling_primary_ci: drP ? (drP.ci_high - drP.ci_low) / 2 : null,
            scheduling_secondary: drS?.skill ?? null,
            scheduling_secondary_ci: drS ? (drS.ci_high - drS.ci_low) / 2 : null,
            log_loss: d.log_loss.mean,
            log_loss_ci: (d.log_loss.ci_high - d.log_loss.ci_low) / 2,
            auc: d.auc.mean,
            auc_ci: (d.auc.ci_high - d.auc.ci_low) / 2,
            n: nUsers,
            raw: d,
          };
        });
    }

    function renderChart(rows) {
      const meta = currentSummary().meta;
      const drs = meta.target_drs;
      const modeTitle = currentMode === "day" ? "Day-level (No Same-Day)" : "Second-level (With Same-Day)";
      const isDark = currentTheme === "dark";
      const bg = isDark ? "#111827" : "#ffffff";
      const fg = isDark ? "#f1f5f9" : "#0f172a";
      const grid = isDark ? "#1f2937" : "#e2e8f0";
      const zero = isDark ? "#64748b" : "#94a3b8";

      const sorted = [...rows]
        .filter(r => drs.some(dr => r.raw.scheduling[String(dr)]?.skill != null))
        .sort((a, b) => (b.scheduling_primary ?? -Infinity) - (a.scheduling_primary ?? -Infinity));
      const traces = sorted.map(r => {
        const ys = drs.map(dr => r.raw.scheduling[String(dr)].skill);
        const ci = drs.map(dr => {
          const x = r.raw.scheduling[String(dr)];
          return (x.ci_high - x.ci_low) / 2;
        });
        return {
          name: r.name,
          x: drs.map(dr => `${dr}%`),
          y: ys,
          customdata: ci,
          mode: "lines+markers",
          line: { color: colorMap[r.name], width: 2.2 },
          marker: { size: 6.5 },
          hovertemplate: `<b>${r.name}</b><br>DR: %{x}<br>Scheduling: %{y:+.4f} ± %{customdata:.4f}<extra></extra>`,
        };
      });

      const allYs = traces.flatMap(t => t.y);
      const topY = Math.max(0.38, (allYs.length ? Math.max(...allYs) : 0.35) + 0.04);

      Plotly.react("chart", traces, {
        paper_bgcolor: bg,
        plot_bgcolor: bg,
        font: { color: fg },
        dragmode: "pan",
        title: { text: `Scheduling Efficiency — ${modeTitle} (${meta.split}, stage=${currentStage})`, font: { size: 15, color: fg } },
        xaxis: {
          title: "Desired Retention (DR = 1 − τ)",
          fixedrange: true,
          gridcolor: grid,
        },
        yaxis: {
          title: "Scheduling Score (↑ Higher is Better)",
          range: [-0.05, topY],
          fixedrange: false,
          gridcolor: grid,
          zeroline: true,
          zerolinecolor: zero,
          zerolinewidth: 1.2,
        },
        hovermode: "closest",
        legend: { orientation: "v", x: 1.02, y: 1, font: { color: fg } },
        margin: { l: 64, r: 260, t: 48, b: 52 },
      }, { responsive: true, scrollZoom: true, displaylogo: false });
    }

    function renderTable(rows) {
      const numVal = (v) => (v == null || Number.isNaN(v)) ? null : v;
      const sorted = [...rows].sort((a, b) => {
        if (sortKey === "name") return sortAsc ? a.name.localeCompare(b.name) : b.name.localeCompare(a.name);
        const av = numVal(a[sortKey]), bv = numVal(b[sortKey]);
        if (av === null && bv === null) return 0;
        if (av === null) return 1;
        if (bv === null) return -1;
        return sortAsc ? av - bv : bv - av;
      });
      const finite = (key) => rows.map(r => numVal(r[key])).filter(v => v !== null);
      const bestP = Math.max(...finite("scheduling_primary"));
      const bestS = Math.max(...finite("scheduling_secondary"));
      const bestLl = Math.min(...finite("log_loss"));
      const bestAuc = Math.max(...finite("auc"));
      const fmt = (v, ci, signed) => {
        if (v == null || Number.isNaN(v)) return "—";
        const s = (signed && v >= 0 ? "+" : "") + v.toFixed(4);
        return ci == null || Number.isNaN(ci) ? s : `${s} <span class="ci">± ${ci.toFixed(4)}</span>`;
      };

      const tbody = document.querySelector("#leaderboard tbody");
      tbody.innerHTML = sorted.map(r => `
        <tr>
          <td><span class="dot" style="background:${colorMap[r.name]};margin-right:7px;"></span><code>${r.name}</code></td>
          <td class="${r.scheduling_primary === bestP ? "best" : ""}">${fmt(r.scheduling_primary, r.scheduling_primary_ci, true)}</td>
          <td class="${r.scheduling_secondary === bestS ? "best" : ""}">${fmt(r.scheduling_secondary, r.scheduling_secondary_ci, true)}</td>
          <td class="${r.log_loss === bestLl ? "best" : ""}">${fmt(r.log_loss, r.log_loss_ci, false)}</td>
          <td class="${r.auc === bestAuc ? "best" : ""}">${fmt(r.auc, r.auc_ci, false)}</td>
          <td>${r.n}</td>
        </tr>
      `).join("");

      document.querySelectorAll("#leaderboard th").forEach(th => {
        th.classList.toggle("sorted", th.dataset.key === sortKey);
      });
    }

    function renderAll() {
      const meta = currentSummary().meta;
      const pDr = primaryDr();
      const sDr = secondaryDr();
      document.getElementById("optPrimaryDr").textContent = `Scheduling@${pDr}% ↑`;
      document.getElementById("optSecondaryDr").textContent = `Scheduling@${sDr}% ↑`;
      document.getElementById("thPrimaryDr").textContent = `Scheduling@${pDr}% ↑`;
      document.getElementById("thSecondaryDr").textContent = `Scheduling@${sDr}% ↑`;
      document.getElementById("metaSubtitle").textContent =
        `Split: ${meta.split} · Mode: ${currentMode} · ${meta.n_users_evaluated} users · ${meta.total_test_reviews.toLocaleString()} evaluated reviews · propensity=${meta.propensity}`;
      renderModelBar();
      const rows = getRows();
      renderChart(rows);
      renderTable(rows);
    }

    document.getElementById("themeToggle").onclick = () => {
      const next = currentTheme === "dark" ? "light" : "dark";
      localStorage.setItem("srs-bench-theme", next);
      applyTheme(next);
      renderChart(getRows());
    };
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", e => {
        if (!localStorage.getItem("srs-bench-theme")) {
          applyTheme(e.matches ? "dark" : "light");
          renderChart(getRows());
        }
      });
    }
    document.querySelectorAll("#modeToggle button").forEach(btn => {
      if (!availableModes.includes(btn.dataset.mode)) btn.disabled = true;
      btn.onclick = () => {
        currentMode = btn.dataset.mode;
        document.querySelectorAll("#modeToggle button").forEach(b => b.classList.toggle("active", b === btn));
        populateStages();
        renderAll();
      };
    });
    document.getElementById("stageSelect").onchange = e => { currentStage = e.target.value; renderAll(); };
    document.getElementById("sortSelect").onchange = e => {
      sortKey = e.target.value;
      sortAsc = (sortKey === "log_loss" || sortKey === "name");
      renderTable(getRows());
    };
    document.querySelectorAll("#leaderboard th").forEach(th => {
      th.onclick = () => {
        const key = th.dataset.key;
        if (sortKey === key) sortAsc = !sortAsc;
        else { sortKey = key; sortAsc = (key === "log_loss" || key === "name"); }
        document.getElementById("sortSelect").value = ["log_loss", "scheduling_primary", "scheduling_secondary", "auc", "name"].includes(sortKey) ? sortKey : "log_loss";
        renderTable(getRows());
      };
    });
    document.getElementById("btnAll").onclick = () => { selected = new Set(Object.keys(stageData())); renderAll(); };
    document.getElementById("btnClear").onclick = () => { selected = new Set(); renderAll(); };
    document.getElementById("btnFsrs").onclick = () => { selected = new Set(Object.keys(stageData()).filter(a => a.startsWith("fsrs_"))); renderAll(); };
    document.getElementById("btnNonFsrs").onclick = () => { selected = new Set(Object.keys(stageData()).filter(a => !a.startsWith("fsrs_"))); renderAll(); };
    document.getElementById("btnTop10").onclick = () => {
      const st = stageData();
      const top = Object.keys(st)
        .sort((a, b) => (st[a].log_loss.mean ?? Infinity) - (st[b].log_loss.mean ?? Infinity))
        .slice(0, 10);
      selected = new Set(top);
      renderAll();
    };

    applyTheme(currentTheme);
    populateStages();
    renderAll();
  </script>
</body>
</html>
"""


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def build_webpage(
    summaries: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    split: str,
) -> Path:
    html = HTML_TEMPLATE.replace("__SPLIT__", split).replace(
        "__PAYLOAD_JSON__", json.dumps(_sanitize_json(summaries), separators=(",", ":"), allow_nan=False)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate interactive results webpage at resources/index.html")
    parser.add_argument("--dev", action="store_true", help="Use dev split instead of eval split")
    parser.add_argument("--propensity", required=True, help="Propensity run name (e.g. mdn, resmlp_hist)")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "artifacts" / "results")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    split = "dev" if args.dev else "eval"
    summaries: dict[str, dict[str, Any]] = {}
    for mode in ("day", "sec"):
        summary_path = args.results_dir / mode / split / f"summary_{args.propensity}.json"
        if summary_path.exists():
            summaries[mode] = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            print(f"[skip] Missing {summary_path}")

    if not summaries:
        raise FileNotFoundError(f"No summary JSON found for split={split!r}, propensity={args.propensity!r}")

    out = build_webpage(summaries, args.out, split=split)
    print(f"Saved interactive webpage ({split}, modes={list(summaries)}) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
