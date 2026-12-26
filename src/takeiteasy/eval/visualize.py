"""Visualisation of agent performance: score distributions and training curves.

Two output formats share one data-collection path:

* a static multi-panel **matplotlib** report -- per-round score distributions, the
  score CDF, a box plot, match-level (sum of ``rounds``) distributions, a
  head-to-head win-rate matrix and a summary table;
* a single self-contained **HTML** file with the same charts, interactive
  (zoom, hover, legend toggles), plus the training-progress curves.

Nothing here imports matplotlib at package import time: the static report needs
the optional ``viz`` extra, the HTML path needs nothing at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..baselines.base import Agent
from .benchmark import BenchmarkResult, confidence_interval, make_sequences, run_benchmark
from .match import match_totals

__all__ = [
    "PerformanceData",
    "collect_performance",
    "load_history",
    "score_stats",
    "win_matrix",
    "summary_rows",
    "plot_report",
    "plot_history",
    "save_report",
    "write_html",
    "html_payload",
]

#: Qualitative palette (matplotlib ``tab10`` order) reused by both backends.
_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


@dataclass
class PerformanceData:
    """Per-round scores of several agents measured on one shared draw set."""

    results: dict[str, BenchmarkResult]
    rounds: int = 4
    seed: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return list(self.results)

    @property
    def scores(self) -> dict[str, np.ndarray]:
        return {name: result.scores for name, result in self.results.items()}


def collect_performance(
    agents: dict[str, Agent],
    episodes: int = 200,
    seed: int = 0,
    rounds: int = 4,
    progress: bool = False,
) -> PerformanceData:
    """Play every agent on the *same* ``episodes`` draw sequences.

    Because all agents see identical draws, differences between their score
    distributions reflect skill, not luck -- the whole point of the shared-draw
    design (see :mod:`takeiteasy.eval.benchmark`).
    """
    sequences = make_sequences(episodes, seed=seed)
    results: dict[str, BenchmarkResult] = {}
    for name, agent in agents.items():
        if progress:
            print(f"  playing {name} ...", flush=True)
        results[name] = run_benchmark(agent, sequences, name=name)
    return PerformanceData(results=results, rounds=int(rounds), seed=int(seed))


def load_history(path: str | Path) -> list[dict]:
    """Read a trainer ``history.json`` (``train`` or ``evolve`` format)."""
    return json.loads(Path(path).read_text())


def score_stats(scores: np.ndarray) -> dict[str, float]:
    """Mean/std/percentiles/CI of a per-round score array."""
    scores = np.asarray(scores, dtype=np.float64)
    lo, hi = confidence_interval(scores)
    return {
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "p10": float(np.percentile(scores, 10)),
        "median": float(np.percentile(scores, 50)),
        "p90": float(np.percentile(scores, 90)),
        "max": float(scores.max()),
        "min": float(scores.min()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(scores.size),
    }


def win_matrix(results: dict[str, BenchmarkResult]) -> tuple[list[str], np.ndarray]:
    """Pairwise win rate ``(i, j)`` = fraction of draws where agent ``i`` beats ``j``."""
    names = list(results)
    matrix = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                matrix[i, j] = 0.5
                continue
            diff = results[a].scores - results[b].scores
            matrix[i, j] = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
    return names, matrix


def summary_rows(data: PerformanceData) -> list[dict]:
    """One stats row per agent (per-round plus match-level totals)."""
    rows = []
    for name, result in data.results.items():
        row = {"name": name, **score_stats(result.scores)}
        row["games_per_min"] = 60.0 * len(result.scores) / max(result.seconds, 1e-9)
        if data.rounds > 1 and result.scores.size >= data.rounds:
            totals = match_totals(result.scores, data.rounds)
            row["match_mean"] = float(totals.mean())
            row["match_std"] = float(totals.std())
            row["match_worst"] = float(totals.min())
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# static matplotlib report
# ---------------------------------------------------------------------------
def _color(index: int) -> str:
    return _PALETTE[index % len(_PALETTE)]


def plot_report(data: PerformanceData, title: str | None = None):
    """Multi-panel matplotlib figure of the agent comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = data.names
    colors = {name: _color(i) for i, name in enumerate(names)}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold")

    # 1. per-round score distribution -------------------------------------
    ax = axes[0, 0]
    bins = np.arange(0, 315, 15)
    for name in names:
        ax.hist(
            data.results[name].scores,
            bins=bins,
            histtype="step",
            linewidth=2,
            density=True,
            color=colors[name],
            label=name,
        )
    ax.set_title("Per-round score distribution")
    ax.set_xlabel("points/round")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    # 2. CDF ---------------------------------------------------------------
    ax = axes[0, 1]
    for name in names:
        s = np.sort(data.results[name].scores)
        cdf = np.arange(1, s.size + 1) / s.size
        ax.step(s, cdf, where="post", linewidth=2, color=colors[name], label=name)
    ax.axhline(0.1, color="grey", linestyle=":", linewidth=1)
    ax.text(5, 0.105, "p10", color="grey", fontsize=8)
    ax.set_title("Score CDF (higher/left is better)")
    ax.set_xlabel("points/round")
    ax.set_ylabel("cumulative probability")
    ax.grid(alpha=0.3)

    # 3. box plot with jittered points ------------------------------------
    ax = axes[0, 2]
    arrays = [data.results[name].scores for name in names]
    bp = ax.boxplot(arrays, tick_labels=names, showmeans=True, patch_artist=True)
    for patch, name in zip(bp["boxes"], names, strict=False):
        patch.set_facecolor(colors[name])
        patch.set_alpha(0.4)
    for i, (name, arr) in enumerate(zip(names, arrays, strict=False), start=1):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=arr.size)
        ax.scatter(i + jitter, arr, s=6, color=colors[name], alpha=0.4, zorder=3)
    ax.set_title("Spread (box = IQR, dot = round)")
    ax.set_ylabel("points/round")
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(alpha=0.3, axis="y")

    # 4. match-level distributions ----------------------------------------
    ax = axes[1, 0]
    if data.rounds > 1:
        for name in names:
            totals = match_totals(data.results[name].scores, data.rounds)
            ax.hist(
                totals,
                bins=20,
                histtype="step",
                linewidth=2,
                density=True,
                color=colors[name],
                label=f"{name} (mean {totals.mean():.0f})",
            )
        ax.set_title(f"Match totals ({data.rounds} rounds summed)")
        ax.set_xlabel(f"points per {data.rounds}-round match")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "set rounds > 1 for match view", ha="center", va="center")

    # 5. head-to-head win-rate matrix -------------------------------------
    ax = axes[1, 1]
    mnames, matrix = win_matrix(data.results)
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(mnames)), mnames, rotation=45, ha="right")
    ax.set_yticks(range(len(mnames)), mnames)
    for i in range(len(mnames)):
        for j in range(len(mnames)):
            ax.text(
                j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="black" if 0.25 < matrix[i, j] < 0.75 else "white",
            )
    ax.set_title("Win rate: row beats column")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 6. summary table -----------------------------------------------------
    ax = axes[1, 2]
    ax.axis("off")
    rows = summary_rows(data)
    has_match = data.rounds > 1 and "match_mean" in rows[0]
    header = ["agent", "mean", "std", "p10", "med", "p90", "max"]
    if has_match:
        header += ["m.mean", "m.worst"]
    cells = []
    for row in rows:
        line = [
            row["name"],
            f"{row['mean']:.1f}",
            f"{row['std']:.1f}",
            f"{row['p10']:.0f}",
            f"{row['median']:.0f}",
            f"{row['p90']:.0f}",
            f"{row['max']:.0f}",
        ]
        if has_match:
            line += [f"{row['match_mean']:.0f}", f"{row['match_worst']:.0f}"]
        cells.append(line)
    table = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    ax.set_title(f"Summary ({data.rounds}-round matches)", fontsize=12)

    fig.tight_layout(rect=(0, 0, 1, 0.96) if title else None)
    return fig


def plot_history(histories: dict[str, list[dict]], title: str | None = None):
    """Learning curves from one or more trainer histories (``train`` or ``evolve``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    ax_mean, ax_loss = axes
    has_loss = False

    for i, (label, history) in enumerate(histories.items()):
        color = _color(i)
        if not history:
            continue
        if "iteration" in history[0]:
            x = [r["iteration"] for r in history]
            mean = np.array([r.get("eval_mean", np.nan) for r in history], dtype=float)
            p10 = np.array([r.get("eval_p10", np.nan) for r in history], dtype=float)
            p90 = np.array([r.get("eval_p90", np.nan) for r in history], dtype=float)
            ax_mean.plot(x, mean, "-o", ms=3, color=color, label=label)
            ax_mean.fill_between(x, p10, p90, color=color, alpha=0.15)
            if "loss_policy" in history[0]:
                ax_loss.plot(x, [r["loss_policy"] for r in history], "-", color=color,
                             label=f"{label} policy")
                ax_loss.plot(x, [r["loss_value"] for r in history], "--", color=color,
                             label=f"{label} value")
                has_loss = True
        elif "generation" in history[0]:
            x = [r["generation"] for r in history]
            ax_mean.plot(x, [r.get("best_fitness", np.nan) for r in history], "-o", ms=3,
                         color=color, label=f"{label} best")
            ax_mean.plot(x, [r.get("mean_fitness", np.nan) for r in history], "--", color=color,
                         label=f"{label} mean")

    ax_mean.set_title("Score vs training progress")
    ax_mean.set_xlabel("iteration / generation")
    ax_mean.set_ylabel("eval mean (band = p10..p90)")
    ax_mean.grid(alpha=0.3)
    ax_mean.legend(fontsize=8)

    ax_loss.set_title("Training loss")
    ax_loss.set_xlabel("iteration")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(alpha=0.3)
    if has_loss:
        ax_loss.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94) if title else None)
    return fig


def save_report(
    data: PerformanceData,
    out_path: str | Path,
    title: str | None = None,
    histories: dict[str, list[dict]] | None = None,
    history_path: str | Path | None = None,
    dpi: int = 140,
) -> dict[str, Path]:
    """Save the static report (and optional history figure) to ``out_path``.

    The extension of ``out_path`` chooses the raster/vector format (png, pdf,
    svg, ...).  The history figure gets a ``_history`` suffix.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    fig = plot_report(data, title=title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    _close(fig)
    written["report"] = out
    if histories:
        hpath = (
            Path(history_path)
            if history_path
            else out.with_name(out.stem + "_history" + out.suffix)
        )
        hfig = plot_history(histories, title="Training progress")
        hfig.savefig(hpath, dpi=dpi, bbox_inches="tight")
        _close(hfig)
        written["history"] = hpath
    return written


def _close(fig) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


# ---------------------------------------------------------------------------
# interactive HTML
# ---------------------------------------------------------------------------
def html_payload(
    data: PerformanceData,
    histories: dict[str, list[dict]] | None = None,
) -> dict:
    """JSON-serialisable bundle of everything the HTML page renders."""
    names = data.names
    payload = {
        "rounds": data.rounds,
        "seed": data.seed,
        "names": names,
        "colors": {name: _color(i) for i, name in enumerate(names)},
        "scores": {name: list(map(float, data.results[name].scores)) for name in names},
        "matches": {},
        "stats": summary_rows(data),
        "history": histories or {},
    }
    if data.rounds > 1:
        for name in names:
            totals = match_totals(data.results[name].scores, data.rounds)
            payload["matches"][name] = list(map(float, totals))
    mnames, matrix = win_matrix(data.results)
    payload["win_matrix"] = {"names": mnames, "matrix": matrix.tolist()}
    return payload


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root { color-scheme: light dark; }
  body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 0; padding: 24px; background: #0f1117; color: #e6e6e6; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 16px; margin: 28px 0 8px; color: #9fb4d0; }
  .sub { color: #8892a6; font-size: 13px; margin-bottom: 16px; }
  .card { background: #171a23; border: 1px solid #262b38; border-radius: 10px;
          padding: 8px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .plot { width: 100%; height: 420px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { border-bottom: 1px solid #262b38; padding: 6px 10px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: #9fb4d0; font-weight: 600; }
</style>
</head>
<body>
  <h1>__TITLE__</h1>
  <div class="sub">__SUBTITLE__</div>

  <h2>Summary</h2>
  <div class="card"><table id="summary"></table></div>

  <div class="grid">
    <div class="card"><div id="dist" class="plot"></div></div>
    <div class="card"><div id="cdf" class="plot"></div></div>
    <div class="card"><div id="box" class="plot"></div></div>
    <div class="card"><div id="match" class="plot"></div></div>
  </div>

  <h2>Head-to-head</h2>
  <div class="card"><div id="heat" class="plot" style="height:__HEIGHT__px"></div></div>

  <h2>Training progress</h2>
  <div class="grid">
    <div class="card"><div id="curve" class="plot"></div></div>
    <div class="card"><div id="loss" class="plot"></div></div>
  </div>

<script>
const DATA = __DATA__;
const LAYOUT = { paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
  font: { color: '#e6e6e6' }, margin: { t: 40, l: 50, r: 20, b: 45 },
  legend: { orientation: 'h', y: -0.2 }, xaxis: { gridcolor: '#262b38' },
  yaxis: { gridcolor: '#262b38' } };
const CONFIG = { responsive: true, displaylogo: false };

function layout(title) { return Object.assign({}, LAYOUT, { title: { text: title } }); }

function renderSummary() {
  const rows = DATA.stats;
  const hasMatch = rows.length && 'match_mean' in rows[0];
  const cols = [['name','agent'],['mean','mean'],['std','std'],['p10','p10'],
    ['median','median'],['p90','p90'],['max','max']];
  if (hasMatch) cols.push(['match_mean','match mean'], ['match_worst','match worst']);
  let html = '<tr>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>';
  for (const r of rows) {
    html += '<tr>' + cols.map(c => {
      const v = r[c[0]];
      const s = (c[0] === 'name') ? v : (Number.isInteger(v) ? v : v.toFixed(1));
      return `<td>${s}</td>`;
    }).join('') + '</tr>';
  }
  document.getElementById('summary').innerHTML = html;
}

function renderDist() {
  const traces = DATA.names.map(name => ({
    x: DATA.scores[name], type: 'histogram', name, opacity: 0.55,
    histnorm: 'probability density', marker: { color: DATA.colors[name] },
  }));
  Plotly.newPlot('dist', traces, layout('Per-round score distribution'), CONFIG);
}

function renderCdf() {
  const traces = DATA.names.map(name => {
    const s = DATA.scores[name].slice().sort((a,b)=>a-b);
    const y = s.map((_, i) => (i+1)/s.length);
    return { x: s, y, mode: 'lines', name, line: { color: DATA.colors[name], width: 3 } };
  });
  const l = layout('Score CDF (higher/left is better)');
  l.xaxis.title = 'points/round'; l.yaxis.title = 'cumulative probability';
  Plotly.newPlot('cdf', traces, l, CONFIG);
}

function renderBox() {
  const traces = DATA.names.map(name => ({
    y: DATA.scores[name], type: 'box', name, boxmean: true, boxpoints: 'outliers',
    marker: { color: DATA.colors[name] },
  }));
  Plotly.newPlot('box', traces, layout('Spread (box = IQR, dot = round)'), CONFIG);
}

function renderMatch() {
  if (!DATA.matches || !Object.keys(DATA.matches).length) {
    document.getElementById('match').innerHTML =
      '<div style="padding:40px;color:#8892a6">set rounds &gt; 1 for match view</div>';
    return;
  }
  const traces = DATA.names.map(name => ({
    x: DATA.matches[name], type: 'histogram', name, opacity: 0.55,
    histnorm: 'probability density', marker: { color: DATA.colors[name] },
  }));
  Plotly.newPlot('match', traces, layout(`Match totals (${DATA.rounds} rounds summed)`), CONFIG);
}

function renderHeat() {
  const w = DATA.win_matrix;
  const trace = { z: w.matrix, x: w.names, y: w.names, type: 'heatmap',
    colorscale: 'RdYlGn', zmin: 0, zmax: 1,
    text: w.matrix.map(row => row.map(v => v.toFixed(2))), texttemplate: '%{text}',
    showscale: true };
  Plotly.newPlot('heat', [trace], layout('Win rate: row beats column'), CONFIG);
}

function renderHistory() {
  const hist = DATA.history;
  const labels = Object.keys(hist);
  if (!labels.length) {
    document.getElementById('curve').innerHTML =
      '<div style="padding:40px;color:#8892a6">no history.json supplied</div>';
    document.getElementById('loss').innerHTML = '';
    return;
  }
  const curve = [], loss = [];
  labels.forEach((label, i) => {
    const h = hist[label];
    if (!h.length) return;
    const color = Object.values(DATA.colors)[i % 10] || '#888';
    if ('iteration' in h[0]) {
      const x = h.map(r => r.iteration);
      curve.push({ x, y: h.map(r => r.eval_mean), mode: 'lines+markers', name: label,
        line: { color } });
      curve.push({ x, y: h.map(r => r.eval_p90), mode: 'lines', name: label+' p90',
        line: { color, dash: 'dot' }, showlegend: false });
      curve.push({ x, y: h.map(r => r.eval_p10), mode: 'lines', name: label+' p10',
        line: { color, dash: 'dot' }, fill: 'tonexty', fillcolor: 'rgba(128,128,128,0.12)',
        showlegend: false });
      loss.push({ x, y: h.map(r => r.loss_policy), mode: 'lines', name: label+' policy',
        line: { color } });
      loss.push({ x, y: h.map(r => r.loss_value), mode: 'lines', name: label+' value',
        line: { color, dash: 'dash' } });
    } else if ('generation' in h[0]) {
      const x = h.map(r => r.generation);
      curve.push({ x, y: h.map(r => r.best_fitness), mode: 'lines+markers', name: label+' best',
        line: { color } });
      curve.push({ x, y: h.map(r => r.mean_fitness), mode: 'lines', name: label+' mean',
        line: { color, dash: 'dash' } });
    }
  });
  Plotly.newPlot('curve', curve, layout('Score vs training progress'), CONFIG);
  if (loss.length) Plotly.newPlot('loss', loss, layout('Training loss'), CONFIG);
}

renderSummary(); renderDist(); renderCdf(); renderBox();
renderMatch(); renderHeat(); renderHistory();
</script>
</body>
</html>
"""


def write_html(
    data: PerformanceData,
    out_path: str | Path,
    title: str = "Take It Easy — agent performance",
    histories: dict[str, list[dict]] | None = None,
) -> Path:
    """Write a single self-contained interactive HTML report."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = html_payload(data, histories=histories)
    subtitle = (
        f"{len(data.names)} agents · {data.rounds}-round matches · "
        f"seed {data.seed} · {data.results[data.names[0]].scores.size} rounds each"
    )
    height = 180 + 40 * len(data.names)
    html = (
        _HTML_TEMPLATE.replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__HEIGHT__", str(height))
        .replace("__DATA__", json.dumps(payload))
    )
    out.write_text(html)
    return out
