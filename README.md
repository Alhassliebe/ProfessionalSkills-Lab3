# DVC Pipeline — Phoneme ASR Robustness to Noise

A fully reproducible DVC pipeline that measures how a pre-trained phoneme recogniser
(`facebook/wav2vec2-lv-60-espeak-cv-ft`) degrades under additive white Gaussian noise,
across languages (German and French so far) and 10 noise levels from -5 dB SNR to clean audio.
Phoneme references come from espeak-ng via `phonemizer`; the metric is phoneme error rate (PER).

Lab for the NLP Practicum, Université Paris Cité, February 2026. Full write-up: [`pipeline_report.pdf`](pipeline_report.pdf).

Design choices worth noting: noise generation is a pure function with a deterministic per-utterance seed,
manifests are written atomically, and adding a language is a one-line change in `params.yaml`.

---

## Repository Structure

```
asr_pipeline/
├── src/
│   ├── prepare_manifest.py   # Stage 1 – build clean manifest + phonemise
│   ├── add_noise.py          # Stage 2 – add Gaussian noise at multiple SNRs
│   ├── predict.py            # Stage 3 – wav2vec2 phoneme inference
│   ├── evaluate.py           # Stage 4 – compute PER
│   ├── plot.py               # Stage 5 – PER vs SNR figures
│   └── test_pipeline.py      # Unit tests (pytest)
├── data/
│   └── raw/                  
│       ├── de/
│       │   ├── wavs/         
│       │   └── transcripts.tsv  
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

### 1. Configure the pipeline

Edit `params.yaml` to set languages and SNR levels:

```yaml
languages:
  - de      # already configured
  - fr-fr   # add a second language — no code change needed

snr_levels: [-5, 0, 5, 10, 15, 20, 25, 30, 40, null]
max_utterances: 50   # set to null to use all utterances
```

### 2. Initialise DVC

```bash
git init
dvc init
git add .
git commit -m "init pipeline"
```

### 3. Run the full pipeline

```bash
dvc repro
```

DVC will automatically skip stages whose inputs have not changed.

### 4. Add a new language (no code changes!)

```yaml
# params.yaml
languages:
  - de
  - fr-fr
  - es      # ← new
```

```bash
dvc repro   # only the new-language stages will run
```

### 5. View metrics & figures

```bash
dvc metrics show
# figures saved to figures/per_vs_snr_*.png
```

---

## Running Tests

```bash
pytest src/test_pipeline.py -v
```
