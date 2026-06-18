"""
analyze_results.py — Summarise and visualise experiment results.

Reads results.csv, prints a summary table grouped by typo level,
and saves five charts to the charts/ folder.

Usage:
    python analyze_results.py
    python analyze_results.py --input results.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib / numpy not installed. Charts will be skipped.")
    print("         Run:  pip install matplotlib numpy")

TYPO_LEVELS = ["clean", "light", "moderate", "heavy"]
CATEGORIES  = ["factual", "instruction", "reasoning"]
LEVEL_COLORS = ["#2ecc71", "#f39c12", "#e67e22", "#e74c3c"]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_results(path: str = "results.csv") -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "prompt_id":          int(row["prompt_id"]),
                "typo_level":         row["typo_level"],
                "category":           row["category"],
                "input_tokens":       int(row["input_tokens"]),
                "output_tokens":      int(row["output_tokens"]),
                "total_tokens":       int(row["total_tokens"]),
                "latency_seconds":    float(row["latency_seconds"]),
                "estimated_cost_usd": float(row["estimated_cost_usd"]),
            })
    return rows


def _mean(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


def group_by(rows: list[dict], key: str) -> dict:
    groups: dict = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary_table(rows: list[dict]) -> None:
    by_level = group_by(rows, "typo_level")
    present  = [l for l in TYPO_LEVELS if l in by_level]

    header = f"{'Level':<12}  {'Avg In Tok':>10}  {'Avg Out Tok':>11}  " \
             f"{'Avg Total':>10}  {'Avg Lat (s)':>11}  {'Avg Cost ($)':>13}"
    sep = "─" * len(header)

    print(f"\n{'─'*60}")
    print("Summary by Typo Level")
    print(f"{'─'*60}")
    print(header)
    print(sep)

    for level in present:
        g = by_level[level]
        print(
            f"{level:<12}  "
            f"{_mean([r['input_tokens']  for r in g]):>10.1f}  "
            f"{_mean([r['output_tokens'] for r in g]):>11.1f}  "
            f"{_mean([r['total_tokens']  for r in g]):>10.1f}  "
            f"{_mean([r['latency_seconds'] for r in g]):>11.3f}  "
            f"{_mean([r['estimated_cost_usd'] for r in g]):>13.8f}"
        )
    print()


# ── Chart helpers ─────────────────────────────────────────────────────────────

def _label_bars(ax, bars, fmt: str) -> None:
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.01,
            fmt.format(h),
            ha="center", va="bottom", fontsize=9,
        )


def save_simple_bar(
    levels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    outfile: str,
    fmt: str = "{:.1f}",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = LEVEL_COLORS[: len(levels)]
    bars = ax.bar(levels, values, color=colors, edgecolor="white", linewidth=0.8)
    _label_bars(ax, bars, fmt)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Typo Level", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, max(values) * 1.18 if values else 1)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()
    print(f"  Saved {outfile}")


def save_grouped_bar(rows: list[dict], outfile: str) -> None:
    """4-panel grouped bar: each metric broken down by category × typo level."""
    by_cat   = group_by(rows, "category")
    by_level = group_by(rows, "typo_level")

    cats   = [c for c in CATEGORIES  if c in by_cat]
    levels = [l for l in TYPO_LEVELS if l in by_level]
    colors = LEVEL_COLORS[: len(levels)]

    metrics = [
        ("input_tokens",       "Avg Input Tokens",   "{:.1f}"),
        ("output_tokens",      "Avg Output Tokens",  "{:.1f}"),
        ("latency_seconds",    "Avg Latency (s)",    "{:.2f}"),
        ("estimated_cost_usd", "Avg Cost (USD)",     "{:.7f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()
    x = np.arange(len(cats))
    width = 0.8 / len(levels)

    for ax, (metric, label, _) in zip(axes, metrics):
        for j, (level, color) in enumerate(zip(levels, colors)):
            vals = [
                _mean([r[metric] for r in rows if r["category"] == cat and r["typo_level"] == level])
                for cat in cats
            ]
            offset = (j - len(levels) / 2 + 0.5) * width
            ax.bar(x + offset, vals, width * 0.9, label=level, color=color, edgecolor="white")

        ax.set_title(f"{label} — by category × typo level", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=10)
        ax.set_ylabel(label, fontsize=9)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("All Metrics by Prompt Category × Typo Level", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {outfile}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse typo experiment results.")
    parser.add_argument("--input", default="results.csv", metavar="FILE",
                        help="Path to results CSV (default: results.csv)")
    args = parser.parse_args()

    print(f"Loading {args.input} …")
    rows = load_results(args.input)
    print(f"  {len(rows)} rows loaded.")

    print_summary_table(rows)

    if not HAS_MATPLOTLIB:
        return

    Path("charts").mkdir(exist_ok=True)

    by_level = group_by(rows, "typo_level")
    levels   = [l for l in TYPO_LEVELS if l in by_level]

    def means(metric: str) -> list[float]:
        return [_mean([r[metric] for r in by_level[l]]) for l in levels]

    print("Generating charts …")
    save_simple_bar(levels, means("input_tokens"),
                    "Average Input Tokens by Typo Level",
                    "Tokens", "charts/input_tokens.png")

    save_simple_bar(levels, means("output_tokens"),
                    "Average Output Tokens by Typo Level",
                    "Tokens", "charts/output_tokens.png")

    save_simple_bar(levels, means("latency_seconds"),
                    "Average Latency by Typo Level",
                    "Seconds", "charts/latency.png", fmt="{:.3f}")

    save_simple_bar(levels, means("estimated_cost_usd"),
                    "Average Estimated Cost by Typo Level",
                    "USD", "charts/cost.png", fmt="{:.7f}")

    save_grouped_bar(rows, "charts/grouped_metrics.png")

    print("\nAll charts saved to charts/")


if __name__ == "__main__":
    main()
