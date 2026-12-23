#!/usr/bin/env python3
"""Generate paper-style MovieLens-1M benchmark figure for README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "movielens_1m_sweep.jsonl"
OUT = ROOT / "images" / "movielens_1m_ablation.png"

rows = {r["name"]: r for r in [json.loads(l) for l in RES.read_text().splitlines() if l.strip()]}

order = [
    ("ce_raw",            "ce_raw\n(dot)"),
    ("ce_l2",             "ce_l2\n(q=1.0)"),
    ("tsallis_q0.5",      "tsallis\nq=0.5"),
    ("tsallis_q0.0",      "tsallis\nq=0.0"),
    ("logq",              "logQ\n(q=1.0)"),
    ("logq_tsallis_q0.5", "logQ +\nq=0.5"),
    ("ips_a0.5",          "pop-IPS\nα=0.5"),
    ("ips_a1.0",          "pop-IPS\nα=1.0"),
]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "font.family": "DejaVu Sans",
    "grid.color": "#e2e8f0",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25})

# Panel A: Overall R@20, Head R@20, Tail R@20
labels = [lbl for _, lbl in order]
x = np.arange(len(order))
w = 0.26
overall = [rows[k]["test"]["R@20"] for k, _ in order]
head = [rows[k]["test"]["Head_R@20"] for k, _ in order]
tail = [rows[k]["test"]["Tail_R@20"] for k, _ in order]

ax1.bar(x - w, overall, width=w, color="#0f766e", edgecolor="white", label="Overall R@20")
ax1.bar(x, head, width=w, color="#2563eb", edgecolor="white", label="Head R@20 (top 20% items)")
ax1.bar(x + w, tail, width=w, color="#d97706", edgecolor="white", label="Tail R@20 (bottom 80% items)")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.0)
ax1.set_ylabel("Full-Corpus Recall@20 (%)")
ax1.set_title("A.  Head vs Tail Recall@20 Across Losses")
ax1.set_ylim(0, 25.5)
ax1.grid(True, axis="y", alpha=0.9)
ax1.legend(loc="upper left", fontsize=8.0)

# Panel B: Head-Tail Pareto scatter (marker size ~ Coverage@20)
for key, lbl in order:
    t = rows[key]["test"]
    col = "#dc2626" if "ips" in key else ("#0f766e" if "logq" in key else "#2563eb")
    sz = max(40.0, t["Coverage@20"] * 2.2)
    ax2.scatter(t["Tail_R@20"], t["Head_R@20"], s=sz, color=col, alpha=0.85, edgecolors="white", linewidth=1.2)
    clean_lbl = key.replace("logq_tsallis_q0.5", "logQ+q=0.5").replace("tsallis_", "").replace("ips_", "pop-IPS ")
    dx, dy = 0.25, 0.35
    if key == "tsallis_q1.0":
        continue
    if key == "ce_l2":
        dx, dy = 0.22, 0.35
    elif key == "ce_raw":
        dx, dy = 0.22, 0.35
    elif key == "tsallis_q0.5":
        dx, dy = 0.25, -0.85
    elif key == "ips_a0.5":
        dx, dy = -0.30, -1.65
    elif key == "ips_a1.0":
        dx, dy = 0.28, -0.60
    elif key == "logq_tsallis_q0.5":
        dx, dy = 0.28, 0.35
    ax2.text(t["Tail_R@20"] + dx, t["Head_R@20"] + dy, clean_lbl, fontsize=7.6, color="#0f172a")

ax2.set_xlabel("Tail Recall@20 (%)  — bottom 80% items")
ax2.set_ylabel("Head Recall@20 (%)  — top 20% items")
ax2.set_title("B.  Head–Tail Trade-off (size = Coverage@20)")
ax2.set_xlim(1.5, 12.2)
ax2.set_ylim(0, 24.5)
ax2.grid(True, alpha=0.9)

fig.suptitle(
    "MovieLens-1M Two-Tower Retrieval Ablation (Full-Corpus Leave-Two-Out, Unseen Items Only)",
    fontsize=12.4, fontweight="bold", color="#0f172a", y=0.955,
)
fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.18)
fig.savefig(OUT, dpi=220, facecolor="#ffffff")
plt.close(fig)
print(f"Wrote {OUT}")
