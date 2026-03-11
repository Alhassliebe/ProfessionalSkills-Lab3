"""
Stage 1 — prepare_manifest.py
─────────────────────────────
Task: Build the initial clean manifest for one language.

The script scans `data/raw/{lang}/wavs/` for .wav files, pairs them with
transcripts from `data/raw/{lang}/transcripts.tsv`, computes audio metadata
(sr, duration, md5), and phonemises the reference text with espeak-ng.

Output: data/manifests/{lang}/clean.jsonl  (created atomically)

Usage:
    python src/prepare_manifest.py --lang en
"""

# ── Section 1: Imports & CLI ──────────────────────────────────────────────────
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from phonemizer import phonemize
from phonemizer.backend import EspeakBackend


# ── Section 2: Helper utilities ───────────────────────────────────────────────

def md5_file(path: str) -> str:
    """Compute MD5 checksum of a file for traceability."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audio_metadata(wav_path: str, target_sr: int) -> dict:
    """Read audio metadata; raise if sample rate doesn't match target."""
    signal, sr = sf.read(wav_path)
    if sr != target_sr:
        raise ValueError(f"{wav_path}: expected {target_sr} Hz, got {sr} Hz")
    if signal.ndim != 1:
        raise ValueError(f"{wav_path}: only mono audio is supported")
    duration = len(signal) / sr
    return {"sr": sr, "duration_s": round(duration, 4)}


def phonemise_text(text: str, lang: str, backend: str = "espeak-ng") -> str:
    """Convert a text string to a phoneme sequence using espeak-ng."""
    phon = phonemize(
        text,
        backend=backend,
        language=lang,
        with_stress=True,
        strip=True,
    )
    return phon.strip()


# ── Section 3: Load transcripts ───────────────────────────────────────────────

def load_transcripts(raw_dir: Path, lang: str) -> dict[str, str]:
    """
    Load transcripts from `data/raw/{lang}/transcripts.tsv`.
    Format: <stem>\\t<text>
    Falls back to Common Voice `validated.tsv` if present.
    """
    tsv = raw_dir / lang / "transcripts.tsv"
    cv_tsv = raw_dir / lang / "validated.tsv"

    if tsv.exists():
        transcripts = {}
        with open(tsv) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    transcripts[parts[0]] = parts[1]
        return transcripts

    elif cv_tsv.exists():
        # Common Voice format: path\tsentence\t...
        import csv
        transcripts = {}
        with open(cv_tsv) as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                stem = Path(row["path"]).stem
                transcripts[stem] = row["sentence"]
        return transcripts

    else:
        raise FileNotFoundError(
            f"No transcripts file found for '{lang}'. "
            f"Expected: {tsv} or {cv_tsv}"
        )


# ── Section 4: Build manifest ─────────────────────────────────────────────────

def build_manifest(lang: str, params: dict) -> list[dict]:
    """
    Scan WAV directory, pair with transcripts, compute metadata,
    and phonemise each utterance.
    Returns a list of manifest records (dicts).
    """
    raw_dir = Path(params["raw_dir"])
    wav_dir = raw_dir / lang / "wavs"
    target_sr = params["target_sr"]
    max_utt = params.get("max_utterances")
    backend = params.get("espeak_backend", "espeak-ng")

    if not wav_dir.exists():
        raise FileNotFoundError(f"WAV directory not found: {wav_dir}")

    transcripts = load_transcripts(raw_dir, lang)
    wav_files = sorted(wav_dir.glob("*.wav"))

    if max_utt:
        wav_files = wav_files[:max_utt]

    records = []
    missing = []

    for wav_file in wav_files:
        stem = wav_file.stem
        if stem not in transcripts:
            missing.append(stem)
            continue

        ref_text = transcripts[stem]
        wav_path = str(wav_file)

        try:
            meta = audio_metadata(wav_path, target_sr)
        except ValueError as e:
            print(f"[WARN] Skipping {wav_file.name}: {e}", file=sys.stderr)
            continue

        ref_phon = phonemise_text(ref_text, lang, backend)
        checksum = md5_file(wav_path)

        records.append({
            "utt_id": f"{lang}_{stem}",
            "lang": lang,
            "wav_path": wav_path,
            "ref_text": ref_text,
            "ref_phon": ref_phon,
            "sr": meta["sr"],
            "duration_s": meta["duration_s"],
            "audio_md5": checksum,
            "snr_db": None,
        })

    if missing:
        print(f"[WARN] {len(missing)} WAV files had no transcript and were skipped.",
              file=sys.stderr)

    if not records:
        raise RuntimeError(f"No valid utterances found for lang='{lang}'")

    print(f"[INFO] Built {len(records)} utterances for lang='{lang}'")
    return records


# ── Section 5: Atomic manifest write ─────────────────────────────────────────

def write_manifest_atomic(records: list[dict], out_path: Path) -> None:
    """
    Write manifest to a temporary file, then rename atomically.
    This guarantees that a manifest either exists completely or not at all.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to temp file in same directory (ensures same filesystem → atomic rename)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_path.parent, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)   # atomic on POSIX and Windows (Python 3.3+)
    except Exception:
        os.unlink(tmp_path)
        raise

    print(f"[INFO] Manifest written → {out_path}")


# ── Section 6: Main ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare clean manifest for one language")
    parser.add_argument("--lang", required=True, help="Language code (e.g. en, fr)")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)

    records = build_manifest(args.lang, params)

    out_path = Path(params["manifest_dir"]) / args.lang / "clean.jsonl"
    write_manifest_atomic(records, out_path)


if __name__ == "__main__":
    main()
