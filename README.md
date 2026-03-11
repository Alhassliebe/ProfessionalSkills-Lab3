# DVC Pipeline — Phoneme ASR Robustness to Noise

A fully reproducible DVC pipeline that measures how well a pre-trained phoneme
recogniser (`facebook/wav2vec2-lv-60-espeak-cv-ft`) degrades under additive
white Gaussian noise across multiple languages.

---

## Pipeline Overview

```
data/raw/{lang}/
      │
      ▼
[Stage 1: prepare]     → data/manifests/{lang}/clean.jsonl
      │                   (text → phonemes via espeak-ng, audio metadata)
      ▼
[Stage 2: add_noise]   → data/manifests/{lang}/snr{X}.jsonl
      │                   (noisy WAVs at ~10 SNR levels)
      ▼
[Stage 3: predict]     → data/manifests/{lang}/pred_{tag}.jsonl
      │                   (wav2vec2 phoneme hypotheses)
      ▼
[Stage 4: evaluate]    → metrics/per_{lang}.json, metrics/per_all.json
      │                   (Phoneme Error Rate = S+D+I / N)
      ▼
[Stage 5: plot]        → figures/per_vs_snr_{lang}.png
                          figures/per_vs_snr_all.png
```

---

## Repository Structure

```
asr_pipeline/
├── src/
│   ├── prepare_manifest.py   # Stage 1 – build clean manifest + phonemise
│   ├── add_noise.py          # Stage 2 – add Gaussian noise at multiple SNRs
│   ├── predict.py            # Stage 3 – wav2vec2 phoneme inference
│   ├── evaluate.py           # Stage 4 – compute PER
│   └── plot.py               # Stage 5 – PER vs SNR figures
├── tests/
│   └── test_pipeline.py      # Unit tests (pytest)
├── data/
│   └── raw/                  # Place your audio here (NOT versioned in Git)
│       ├── en/
│       │   ├── wavs/         # *.wav files (16 kHz, mono)
│       │   └── transcripts.tsv  # stem\ttext
│       └── fr/
│           ├── wavs/
│           └── transcripts.tsv
├── dvc.yaml                  # DVC stage definitions
├── params.yaml               # All pipeline parameters
├── requirements.txt
└── .gitignore
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/<you>/asr_pipeline.git
cd asr_pipeline
pip install -r requirements.txt
# Also install espeak-ng:
# Ubuntu/Debian: sudo apt install espeak-ng
# macOS:         brew install espeak-ng
```

### 2. Prepare your data

Place audio in `data/raw/{lang}/wavs/*.wav` (16 kHz mono) and create
`data/raw/{lang}/transcripts.tsv`:

```
commonvoice_000001	I can hardly believe it.
commonvoice_000002	Please call me tomorrow.
```

The pipeline also supports Common Voice's `validated.tsv` format directly.

### 3. Configure the pipeline

Edit `params.yaml` to set your languages and SNR levels:

```yaml
languages:
  - en      # already configured
  - fr      # add a second language — no code change needed

snr_levels: [-5, 0, 5, 10, 15, 20, 25, 30, 40, null]
max_utterances: 50   # set to null to use all utterances
```

### 4. Initialise DVC

```bash
git init
dvc init
git add .
git commit -m "init pipeline"
```

### 5. Run the full pipeline

```bash
dvc repro
```

DVC will automatically skip stages whose inputs have not changed.

### 6. Add a new language (no code changes!)

```yaml
# params.yaml
languages:
  - en
  - fr
  - de      # ← new
```

```bash
dvc repro   # only the new-language stages will run
```

### 7. View metrics & figures

```bash
dvc metrics show
# figures saved to figures/per_vs_snr_*.png
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Manifest-driven pipeline** | Each stage reads/writes `.jsonl` manifests; no folder scanning downstream |
| **Atomic manifest writes** | `tempfile` + `os.replace()` — prevents corrupt partial outputs |
| **Parameterised `foreach` stages** | Adding a language = editing `params.yaml` only |
| **Fixed noise seeds** | Per-utterance seed = `global_seed XOR hash(utt_id)` — reproducible across platforms |
| **Pure `add_noise` function** | Isolated from I/O for easy unit testing |

---

## System Requirements

- Python ≥ 3.10
- `espeak-ng` (system package)
- GPU recommended for inference stage (CPU fallback works)
- ~2 GB disk per 100 utterances per SNR level
