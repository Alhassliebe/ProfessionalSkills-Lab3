"""
Stage 4 — evaluate.py
──────────────────────
Task: Compute the Phoneme Error Rate (PER) for every prediction manifest.

PER = (S + D + I) / N
  where S = substitutions, D = deletions, I = insertions,
        N = number of phonemes in the reference.

PER is equivalent to CER when each phoneme is treated as a single character.
We therefore tokenise phoneme sequences into individual tokens before running
the standard edit-distance computation.

Output: metrics/per_{lang}.json   (one file per language, created atomically)
        metrics/per_all.json      (combined, updated after each language)

Usage:
    python src/evaluate.py --lang en
    python src/evaluate.py          # all languages in params.yaml
"""

# ── Section 1: Imports & CLI ──────────────────────────────────────────────────
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml


# ── Section 2: Phoneme tokenisation ──────────────────────────────────────────

def tokenise(phon_str: str) -> list[str]:
    """
    Split a phoneme string into a list of tokens.

    espeak-ng output separates phonemes with spaces:
      "pliːz kɔːl miː" → ["pliːz", "kɔːl", "miː"]

    We split on whitespace to get one token per phoneme symbol.
    """
    return phon_str.strip().split()


# ── Section 3: Edit distance (Wagner-Fischer) ─────────────────────────────────

def edit_distance(ref: list, hyp: list) -> tuple[int, int, int, int]:
    """
    Compute token-level edit distance.
    Returns (distance, substitutions, deletions, insertions).
    Uses standard dynamic programming (O(|ref| × |hyp|) time).
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],  # substitution
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                )

    # Back-trace to count S / D / I
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            S += 1; i -= 1; j -= 1      # substitution
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            D += 1; i -= 1              # deletion
        else:
            I += 1; j -= 1              # insertion

    return int(dp[n][m]), S, D, I


def per(ref_phon: str, hyp_phon: str) -> float:
    """
    Phoneme Error Rate for a single utterance.
    Returns a float in [0, ∞) (can exceed 1.0 with many insertions).
    """
    ref_tokens = tokenise(ref_phon)
    hyp_tokens = tokenise(hyp_phon)
    if len(ref_tokens) == 0:
        return 0.0
    dist, _, _, _ = edit_distance(ref_tokens, hyp_tokens)
    return dist / len(ref_tokens)


# ── Section 4: Evaluate one prediction manifest ───────────────────────────────

def evaluate_manifest(manifest_path: Path) -> dict:
    """
    Read a prediction manifest and compute corpus-level PER.
    Returns a dict with per-utterance and aggregate stats.
    """
    total_dist = 0
    total_ref_len = 0
    per_utt = []

    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            ref_tokens = tokenise(rec.get("ref_phon", ""))
            hyp_tokens = tokenise(rec.get("hyp_phon", ""))

            dist, S, D, I = edit_distance(ref_tokens, hyp_tokens)
            n = len(ref_tokens)
            utt_per = dist / n if n > 0 else 0.0

            total_dist += dist
            total_ref_len += n
            per_utt.append({
                "utt_id": rec["utt_id"],
                "snr_db": rec.get("snr_db"),
                "per": round(utt_per, 4),
                "S": S, "D": D, "I": I, "N": n,
            })

    corpus_per = total_dist / total_ref_len if total_ref_len > 0 else 0.0
    return {
        "corpus_per": round(corpus_per, 4),
        "total_distance": total_dist,
        "total_ref_tokens": total_ref_len,
        "n_utterances": len(per_utt),
        "per_utterance": per_utt,
    }


# ── Section 5: Atomic JSON write ──────────────────────────────────────────────

def write_json_atomic(data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_path.parent, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    except Exception:
        os.unlink(tmp_path)
        raise


# ── Section 6: Main ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PER for all prediction manifests")
    parser.add_argument("--lang", help="Language code (omit to run all languages)")
    parser.add_argument("--params", default="params.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)

    langs = [args.lang] if args.lang else params["languages"]
    snr_levels = params["snr_levels"]
    manifest_dir = Path(params["manifest_dir"])
    metrics_dir = Path(params["metrics_dir"])

    # Tags to evaluate: clean + all noisy
    tags = ["clean"] + [
        f"snr{int(s):+d}" for s in snr_levels if s is not None
    ]

    all_results = {}

    for lang in langs:
        lang_results = {}

        for tag in tags:
            pred_path = manifest_dir / lang / f"pred_{tag}.jsonl"
            if not pred_path.exists():
                print(f"[WARN] Missing: {pred_path}", file=sys.stderr)
                continue

            result = evaluate_manifest(pred_path)
            # SNR value for the tag
            snr_val = None if tag == "clean" else int(tag.replace("snr", ""))
            lang_results[tag] = {
                "snr_db": snr_val,
                "per": result["corpus_per"],
                "details": result,
            }
            print(f"[INFO] {lang}/{tag}: PER = {result['corpus_per']:.4f}")

        # Write per-language metrics
        out_path = metrics_dir / f"per_{lang}.json"
        write_json_atomic(lang_results, out_path)
        print(f"[INFO] Metrics saved → {out_path}")

        all_results[lang] = lang_results

    # Write combined metrics
    out_all = metrics_dir / "per_all.json"
    write_json_atomic(all_results, out_all)
    print(f"[INFO] Combined metrics saved → {out_all}")


if __name__ == "__main__":
    main()
