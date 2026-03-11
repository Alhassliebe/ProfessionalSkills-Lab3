"""
download_data.py
────────────────
Download Multilingual LibriSpeech (MLS) from HuggingFace.
Dataset : facebook/multilingual_librispeech
Available languages : fr, de, nl, es, it, pt, pl

Usage:
    python download_data.py
    python download_data.py --langs fr de --max 50
"""

import argparse, io, os, re, sys
from pathlib import Path
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

MLS_LANGS = {
    "fr-fr": "french", "de": "german", "nl": "dutch",
    "es": "spanish", "it": "italian", "pt-pt": "portuguese", "pl": "polish",
}
TARGET_SR = 16000

# All known transcript field names across MLS versions
TEXT_FIELDS = ["transcript", "text", "sentence", "transcription", "utterance"]


def get_text(sample: dict) -> str:
    """Auto-detect and return the transcript field value."""
    for field in TEXT_FIELDS:
        if field in sample and sample[field]:
            return re.sub(r"\s+", " ", str(sample[field])).strip()
    # Last resort: print all keys so user can debug
    non_audio = {k: v for k, v in sample.items() if k != "audio"}
    print(f"  [WARN] No text field found. Sample keys: {list(non_audio.keys())}")
    print(f"         Values: {non_audio}")
    return ""


def resample(array, orig_sr, target_sr):
    if orig_sr == target_sr:
        return array
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(orig_sr, target_sr)
        return resample_poly(array, target_sr // g, orig_sr // g).astype(np.float32)
    except ImportError:
        new_len = int(len(array) * target_sr / orig_sr)
        idx = np.linspace(0, len(array) - 1, new_len)
        return np.interp(idx, np.arange(len(array)), array).astype(np.float32)


def to_mono(array):
    return array.mean(axis=1) if array.ndim == 2 else array


def decode_audio_bytes(raw_bytes):
    arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    return arr, sr


def download_lang(lang_code, hf_name, max_utt):
    print(f"\n{'='*55}")
    print(f"  Language : {lang_code}  ({hf_name})")
    print(f"  Max utts : {max_utt}")
    print(f"{'='*55}")

    wav_dir = Path(f"data/raw/{lang_code}/wavs")
    wav_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = Path(f"data/raw/{lang_code}/transcripts.tsv")

    ds = load_dataset(
        "facebook/multilingual_librispeech", hf_name,
        split="train", streaming=True,
    ).cast_column("audio", Audio(decode=False))

    # ── Peek at first sample to show actual field names ──────────────────────
    first = next(iter(ds))
    non_audio = {k: v for k, v in first.items() if k != "audio"}
    print(f"  Dataset fields: {list(non_audio.keys())}")
    detected = next((f for f in TEXT_FIELDS if f in first and first[f]), None)
    print(f"  Text field detected: {detected!r}")
    print()

    # Re-stream from the beginning
    ds = load_dataset(
        "facebook/multilingual_librispeech", hf_name,
        split="train", streaming=True,
    ).cast_column("audio", Audio(decode=False))

    lines = []
    for i, sample in enumerate(ds):
        if i >= max_utt:
            break

        stem = f"mls_{lang_code}_{i:05d}"
        wav_path = wav_dir / f"{stem}.wav"

        audio_info = sample["audio"]
        raw_bytes = audio_info.get("bytes") or open(audio_info["path"], "rb").read()
        arr, orig_sr = decode_audio_bytes(raw_bytes)
        arr = to_mono(arr)
        arr = resample(arr, orig_sr, TARGET_SR)
        sf.write(str(wav_path), arr, TARGET_SR, subtype="PCM_16")

        text = get_text(sample)
        lines.append(f"{stem}\t{text}")

        if (i + 1) % 10 == 0 or (i + 1) == max_utt:
            print(f"  [{i+1:>4}/{max_utt}]  {stem}.wav  |  {text[:60]}")

    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    empty = sum(1 for l in lines if not l.split("\t", 1)[-1].strip())
    print(f"\n  Saved {len(lines)} utterances ({empty} with empty text) → {wav_dir}")
    if empty == len(lines):
        print(f"  [ERROR] All transcripts empty! Run the debug command above to check field names.")


def verify(langs):
    print("\n" + "="*55 + "\n  Verification\n" + "="*55)
    for lang in langs:
        tsv = Path(f"data/raw/{lang}/transcripts.tsv")
        n_wav = len(list(Path(f"data/raw/{lang}/wavs").glob("*.wav")))
        lines = open(tsv).readlines() if tsv.exists() else []
        non_empty = sum(1 for l in lines if len(l.strip().split("\t")) == 2
                        and l.strip().split("\t")[1].strip())
        print(f"  {lang}: {n_wav} wavs | {non_empty}/{len(lines)} transcripts non-empty")
        if non_empty > 0:
            sample_line = next(l.strip() for l in lines if "\t" in l and l.split("\t")[1].strip())
            print(f"      Sample: {sample_line[:80]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", nargs="+", default=["fr-fr", "de"])
    p.add_argument("--max", type=int, default=50)
    args = p.parse_args()
    unknown = [l for l in args.langs if l not in MLS_LANGS]
    if unknown:
        sys.exit(f"Unknown: {unknown}. Available: {list(MLS_LANGS)}")
    os.system(f"{sys.executable} -m pip install datasets soundfile scipy -q")
    for lang in args.langs:
        download_lang(lang, MLS_LANGS[lang], args.max)
    verify(args.langs)

if __name__ == "__main__":
    main()
