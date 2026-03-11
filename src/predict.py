"""
Stage 3 — predict.py
─────────────────────
Task: Run the pre-trained phoneme recogniser (facebook/wav2vec2-lv-60-espeak-cv-ft)
      on every manifest produced by the add_noise stage.

The model:
  - Takes raw 16 kHz mono waveforms as input.
  - Outputs sequences of IPA phoneme tokens.

Output: data/manifests/{lang}/pred_{tag}.jsonl
        (same records as input + field `hyp_phon` with the predicted phonemes)

Usage:
    python src/predict.py --lang en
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
import torch
import yaml
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


# ── Section 2: Load model (once, shared across all manifests) ─────────────────

def load_model(model_id: str, device: str):
    """Load processor and model from HuggingFace hub."""
    print(f"[INFO] Loading model '{model_id}' on {device} …")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
    model.eval()
    print("[INFO] Model loaded.")
    return processor, model


# ── Section 3: Inference on a single waveform ─────────────────────────────────

def transcribe_wav(
    wav_path: str,
    target_sr: int,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2ForCTC,
    device: str,
) -> str:
    """
    Read a WAV file, run CTC decoding, return predicted phoneme string.
    The model requires 16 kHz mono input — enforced here.
    """
    signal, sr = sf.read(wav_path)

    if signal.ndim != 1:
        raise ValueError(f"Only mono audio supported: {wav_path}")
    if sr != target_sr:
        raise ValueError(f"Expected {target_sr} Hz, got {sr} Hz: {wav_path}")

    inputs = processor(
        signal,
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription.strip()


# ── Section 4: Process one manifest ──────────────────────────────────────────

def predict_manifest(
    manifest_path: Path,
    out_path: Path,
    processor,
    model,
    target_sr: int,
    device: str,
) -> None:
    """
    Add `hyp_phon` field to each record and write atomically.
    """
    records = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    new_records = []
    for i, rec in enumerate(records):
        try:
            hyp = transcribe_wav(rec["wav_path"], target_sr, processor, model, device)
        except Exception as e:
            print(f"[WARN] {rec['utt_id']}: {e}", file=sys.stderr)
            hyp = ""
        rec["hyp_phon"] = hyp
        new_records.append(rec)

        if (i + 1) % 10 == 0:
            print(f"[INFO]   {i+1}/{len(records)} done …")

    # Atomic write
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_path.parent, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            for rec in new_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
    except Exception:
        os.unlink(tmp_path)
        raise

    print(f"[INFO] Predictions written → {out_path}")


# ── Section 5: Main ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Run phoneme ASR inference")
    parser.add_argument("--lang", required=True)
    parser.add_argument("--params", default="params.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)

    lang = args.lang
    model_id = params["model_id"]
    target_sr = params["target_sr"]
    snr_levels = params["snr_levels"]
    manifest_dir = Path(params["manifest_dir"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_model(model_id, device)

    # Build list of manifest tags to process
    tags = ["clean"] + [
        f"snr{int(s):+d}" for s in snr_levels if s is not None
    ]

    for tag in tags:
        manifest_path = manifest_dir / lang / f"{tag}.jsonl"
        if not manifest_path.exists():
            print(f"[WARN] Manifest not found, skipping: {manifest_path}", file=sys.stderr)
            continue

        out_path = manifest_dir / lang / f"pred_{tag}.jsonl"
        print(f"\n[INFO] Processing {manifest_path.name} …")
        predict_manifest(manifest_path, out_path, processor, model, target_sr, device)

    print(f"\n[INFO] Prediction complete for lang='{lang}'")


if __name__ == "__main__":
    main()
