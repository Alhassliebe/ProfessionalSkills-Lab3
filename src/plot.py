"""
Stage 5 — plot.py
──────────────────
Task: Plot PER as a function of SNR for each language and the cross-language mean.

Produces:
  - figures/per_vs_snr_{lang}.png  — one curve per language
  - figures/per_vs_snr_all.png     — all languages + cross-language mean

Usage:
    python src/plot.py
"""

# ── Section 1: Imports & CLI ──────────────────────────────────────────────────
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
import yaml


# ── Section 2: Load metrics ───────────────────────────────────────────────────

def load_all_metrics(metrics_path: Path) -> dict:
    """Load combined metrics from metrics/per_all.json."""
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


def extract_curve(lang_results: dict) -> tuple[list, list]:
    """
    Extract (snr_values, per_values) for one language.
    The 'clean' tag is represented as snr=None and placed at the right end
    of the x-axis for visual clarity.
    """
    points = []
    for tag, info in lang_results.items():
        snr = info["snr_db"]
        per = info["per"]
        points.append((snr, per))

    # Sort by SNR: numeric first (ascending), then None (clean) last
    points_noisy = sorted(
        [(s, p) for s, p in points if s is not None], key=lambda x: x[0]
    )
    points_clean = [(s, p) for s, p in points if s is None]

    ordered = points_noisy + points_clean
    snrs = [p[0] if p[0] is not None else float("inf") for p in ordered]
    pers = [p[1] for p in ordered]
    return snrs, pers


# ── Section 3: Plot helpers ───────────────────────────────────────────────────

def _snr_ticks(snrs: list[float]) -> tuple[list, list]:
    """Return (positions, labels) for x-axis ticks. inf → 'clean'."""
    labels = ["clean" if s == float("inf") else str(int(s)) for s in snrs]
    positions = list(range(len(snrs)))
    return positions, labels


def plot_language(lang: str, snrs: list, pers: list, out_path: Path) -> None:
    """Plot and save a single-language PER vs SNR figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    positions, labels = _snr_ticks(snrs)

    ax.plot(positions, pers, marker="o", linewidth=2, color="steelblue", label=lang)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PER")
    ax.set_title(f"Phoneme Error Rate vs SNR — {lang}")
    ax.set_ylim(0, max(pers) * 1.15 + 0.05)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Figure saved → {out_path}")


def plot_all(lang_curves: dict[str, tuple], out_path: Path) -> None:
    """
    Plot all languages on one figure plus cross-language mean curve.
    lang_curves: {lang: (snrs, pers)}
    """
    colors = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(10, 6))

    all_pers_by_pos: dict[int, list] = {}
    ref_snrs = None

    for idx, (lang, (snrs, pers)) in enumerate(lang_curves.items()):
        positions, labels = _snr_ticks(snrs)
        ax.plot(positions, pers, marker="o", linewidth=1.5,
                color=colors[idx % len(colors)], label=lang, alpha=0.8)
        if ref_snrs is None:
            ref_snrs = (snrs, labels)
        for pos, p in zip(positions, pers):
            all_pers_by_pos.setdefault(pos, []).append(p)

    # Cross-language mean
    if all_pers_by_pos:
        mean_positions = sorted(all_pers_by_pos.keys())
        mean_pers = [np.mean(all_pers_by_pos[pos]) for pos in mean_positions]
        ax.plot(mean_positions, mean_pers, marker="D", linewidth=2.5,
                color="black", linestyle="--", label="mean", zorder=5)

    if ref_snrs:
        positions_ticks = list(range(len(ref_snrs[0])))
        ax.set_xticks(positions_ticks)
        ax.set_xticklabels(ref_snrs[1])

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PER")
    ax.set_title("Phoneme Error Rate vs SNR — all languages")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Figure saved → {out_path}")


# ── Section 4: Main ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Plot PER vs SNR")
    parser.add_argument("--params", default="params.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)

    metrics_dir = Path(params["metrics_dir"])
    figures_dir = Path(params["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_metrics_path = metrics_dir / "per_all.json"
    if not all_metrics_path.exists():
        raise FileNotFoundError(f"Combined metrics not found: {all_metrics_path}")

    all_metrics = load_all_metrics(all_metrics_path)
    lang_curves = {}

    for lang, lang_results in all_metrics.items():
        if not lang_results:
            continue
        snrs, pers = extract_curve(lang_results)
        lang_curves[lang] = (snrs, pers)

        # Per-language figure
        out_fig = figures_dir / f"per_vs_snr_{lang}.png"
        plot_language(lang, snrs, pers, out_fig)

    # Combined figure
    if lang_curves:
        plot_all(lang_curves, figures_dir / "per_vs_snr_all.png")

    print("[INFO] All figures generated.")


if __name__ == "__main__":
    main()
