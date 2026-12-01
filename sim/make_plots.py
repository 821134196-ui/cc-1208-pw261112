"""Generate static PNG figures from results/*.csv (matplotlib).

Figures (results/figs/):
  fig1_latency_scenarios.png  p50/p95/p99 grouped bars, baseline vs stress
  fig2_memory_breakdown.png   touched-peak stacked bars, stress scenario
  fig3_load_sweep_p99.png     p99 latency vs arrival rate
  fig4_load_sweep_memory.png  touched-peak memory vs arrival rate
Colours follow the validated categorical order; the negative-control policy is
rendered in red and hatched so it is never read as a normal series.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import STEM_W_BYTES, HEAD_W_BYTES

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)

COLORS = {
    "retain": "#2a78d6",      # slot 1 blue
    "offload": "#eb6834",     # slot 2 orange
    "recompute": "#1baf7a",   # slot 3 aqua
    "overwrite": "#e34948",   # red, negative control only
}
POLICIES = ("retain", "offload", "recompute")
LABELS = {"retain": "retain (keep on S)",
          "offload": "offload (S->host->H)",
          "recompute": "recompute (re-run stem)"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "axes.grid": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfb",
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def fig1_latency(rows):
    data = [r for r in rows if r["policy"] in POLICIES]
    scenarios = ("baseline", "stress")
    metrics = ("p50_latency", "p95_latency", "p99_latency")
    metric_labels = ("p50", "p95", "p99")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = 0.25
    for ax, scen in zip(axes, scenarios):
        sub = {r["policy"]: r for r in data if r["scenario"] == scen}
        x = range(len(metrics))
        for i, p in enumerate(POLICIES):
            vals = [float(sub[p][m]) for m in metrics]
            bars = ax.bar([xi + (i - 1) * width for xi in x], vals, width,
                          label=LABELS[p], color=COLORS[p],
                          edgecolor="white", linewidth=1.2, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3,
                        f"{v:.1f}", ha="center", va="bottom",
                        fontsize=8, color="#0b0b0b")
        ax.set_xticks(list(x))
        ax.set_xticklabels(metric_labels)
        ax.set_title(scen, fontsize=11, color="#0b0b0b")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("latency (ticks)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Tail latency by policy (80 requests, head FIFO queues)",
                 fontsize=12, color="#0b0b0b", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_latency_scenarios.png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)


def fig2_memory(rows):
    sub = [r for r in rows if r["scenario"] == "stress"
           and r["policy"] in POLICIES]
    # static weights + activation-region peaks per location (from CSV columns;
    # static part is reconstructed from known constants in engine.py)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = range(len(sub))
    s_act, h_act, host = [], [], []
    s_weight, h_weight = [], []
    for r in sub:
        s_act.append(int(r["stem_peak_act_bytes"]))
        h_act.append(int(r["head_peak_act_bytes"]))
        host.append(int(r["host_peak_bytes"]))
        if r["policy"] == "recompute":
            s_weight.append(0)  # S untouched -> not charged
            h_weight.append(2 * (HEAD_W_BYTES + STEM_W_BYTES))
        else:
            s_weight.append(STEM_W_BYTES)
            h_weight.append(2 * HEAD_W_BYTES)
    stacks = [
        ("S weights (resident)", s_weight, "#9ec5f4"),
        ("H weights (resident)", h_weight, "#f3b48f"),
        ("S activation peak", s_act, COLORS["retain"]),
        ("H activation peak", h_act, COLORS["recompute"]),
        ("host staging peak", host, "#6250d6"),
    ]
    bottom = [0] * len(sub)
    for label, vals, color in stacks:
        ax.bar(x, vals, 0.55, bottom=bottom, label=label, color=color,
               edgecolor="white", linewidth=1.2, zorder=3)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for xi, total in zip(x, bottom):
        ax.text(xi, total + 120, f"{total} B", ha="center", fontsize=9,
                color="#0b0b0b")
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[r["policy"]] for r in sub])
    ax.set_ylabel("touched-peak memory (bytes)")
    ax.set_title("Peak memory actually touched per policy (stress scenario)",
                 fontsize=12, color="#0b0b0b")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_memory_breakdown.png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)


def fig3_sweep(sweep):
    rates = sorted({float(r["arrival_rate"]) for r in sweep})
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for p in POLICIES:
        xs, ys = [], []
        for rate in rates:
            row = next(r for r in sweep
                       if r["policy"] == p
                       and abs(float(r["arrival_rate"]) - rate) < 1e-9)
            xs.append(rate)
            ys.append(float(row["p99_latency"]))
        ax.plot(xs, ys, marker="o", markersize=7, linewidth=2,
                color=COLORS[p], label=LABELS[p], zorder=3)
    ax.set_xlabel("arrival rate (requests / tick)")
    ax.set_ylabel("p99 latency (ticks)")
    ax.set_title("p99 latency vs offered load (stress: ACK loss + S degraded "
                 "window)", fontsize=11.5, color="#0b0b0b")
    ax.legend(frameon=False, fontsize=9)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_load_sweep_p99.png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)


def fig4_sweep_mem(sweep):
    rates = sorted({float(r["arrival_rate"]) for r in sweep})
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for p in POLICIES:
        xs, ys = [], []
        for rate in rates:
            row = next(r for r in sweep
                       if r["policy"] == p
                       and abs(float(r["arrival_rate"]) - rate) < 1e-9)
            xs.append(rate)
            ys.append(int(row["touched_peak_bytes"]))
        ax.plot(xs, ys, marker="s", markersize=7, linewidth=2,
                color=COLORS[p], label=LABELS[p], zorder=3)
    ax.set_xlabel("arrival rate (requests / tick)")
    ax.set_ylabel("touched-peak memory (bytes)")
    ax.set_title("Peak touched memory vs offered load",
                 fontsize=11.5, color="#0b0b0b")
    ax.legend(frameon=False, fontsize=9)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_load_sweep_memory.png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)


def main():
    rows = load("metrics.csv")
    sweep = load("load_sweep.csv")
    fig1_latency(rows)
    fig2_memory(rows)
    fig3_sweep(sweep)
    fig4_sweep_mem(sweep)
    print("wrote", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
