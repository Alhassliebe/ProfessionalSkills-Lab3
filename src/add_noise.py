"""
Stage 2 — add_noise.py
──────────────────────
Task: Create noisy versions of all utterances in a clean manifest
      at every SNR level defined in params.yaml.

For each SNR level the script:
  1. Reads the clean manifest.
  2. Generates a noisy WAV file for each utterance (reproducible via fixed seed).
  3. Writes a new manifest pointing to the noisy WAVs.

All noisy manifests are written atomically.

Usage:
    python src/add_noise.py --lang en
"""

# ── Section 1: Imports & CLI ──────────────────────────────────────────────────
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml


# ── Section 2: Core signal-processing functions (from assignment) ─────────────
# Deliberately split into pure function + I/O wrapper for testability.

def add_noise(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Pure function: add white Gaussian noise to `signal` at `snr_db` dB SNR.
    Uses an explicit RNG for reproducibility.
    """
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = rng.normal(loc=0.0, scale=np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def add_noise_to_file(
    input_wav: str,
    output_wav: str,
    snr_db: float,
    seed: int | None = None,
) -> None:
    """I/O wrapper: read, add noise, write. Only mono audio supported."""
    signal, sr = sf.read(input_wav)
    if signal.ndim != 1:
        raise ValueError("Only mono audio is supported")
    rng = np.random.default_rng(seed)
    noisy_signal = add_noise(signal, snr_db, rng)
    sf.write(output_wav, noisy_signal, sr)


# ── Section 3: Load / iterate manifest ───────────────────────────────────────

def iter_manifest(manifest_path: str):
    """Yield parsed records from a .jsonl manifest (one JSON object per line)."""
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ── Section 4: Process one SNR level ─────────────────────────────────────────

def process_snr(
    records: list[dict],
    snr_db: float | None,
    lang: str,
    noisy_dir: Path,
    manifest_dir: Path,
    seed: int,
) -> None:
    """
    For a given SNR level:
      - If snr_db is None → copy clean manifest as-is (no noise added).
      - Otherwise → generate noisy WAVs and write a new manifest.
    Both outputs are created atomically.
    """
    tag = "clean" if snr_db is None else f"snr{int(snr_db):+d}"
    out_manifest = manifest_dir / lang / f"{tag}.jsonl"

    # Skip if already up-to-date (DVC handles this, but harmless to check)
    if snr_db is None:
        # Clean manifest already exists from Stage 1 — nothing to do
        return

    wav_out_dir = noisy_dir / lang / tag
    wav_out_dir.mkdir(parents=True, exist_ok=True)

    new_records = []
    for rec in records:
        input_wav = rec["wav_path"]
        stem = Path(input_wav).stem
        output_wav = str(wav_out_dir / f"{stem}.wav")

        # Deterministic seed per utterance: combine global seed + utt hash
        utt_seed = seed ^ (hash(rec["utt_id"]) & 0xFFFFFFFF)
        add_noise_to_file(input_wav, output_wav, snr_db, seed=utt_seed)

        new_rec = dict(rec)
        new_rec["wav_path"] = output_wav
        new_rec["snr_db"] = snr_db
        new_records.append(new_rec)

    _write_atomic(new_records, out_manifest)
    print(f"[INFO] SNR={snr_db:+.0f} dB → {out_manifest}")


# ── Section 5: Atomic manifest write ─────────────────────────────────────────

def _write_atomic(records: list[dict], out_path: Path) -> None:
    """Write JSONL manifest atomically (temp file → rename)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_path.parent, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
    except Exception:
        os.unlink(tmp_path)
        raise


# ── Section 6: Main ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Add noise at multiple SNR levels")
    parser.add_argument("--lang", required=True)
    parser.add_argument("--params", default="params.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)

    lang = args.lang
    seed = params.get("noise_seed", 42)
    snr_levels = params["snr_levels"]          # list; None entries = clean
    manifest_dir = Path(params["manifest_dir"])
    noisy_dir = Path(params["noisy_dir"])

    clean_manifest = manifest_dir / lang / "clean.jsonl"
    if not clean_manifest.exists():
        sys.exit(f"[ERROR] Clean manifest not found: {clean_manifest}")

    records = list(iter_manifest(str(clean_manifest)))
    print(f"[INFO] Loaded {len(records)} records from {clean_manifest}")

    for snr_db in snr_levels:
        process_snr(records, snr_db, lang, noisy_dir, manifest_dir, seed)

    print(f"[INFO] Noise addition complete for lang='{lang}'")


if __name__ == "__main__":
    main()
