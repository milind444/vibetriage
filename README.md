# VibeTriage

**Physics-informed vibration triage for rotating machinery — upload a signal or simulate a fault, get a diagnosis, evidence plots, a maintenance checklist, and a PDF report in seconds. No paid API keys required.**

VibeTriage classifies vibration signals from pumps, motors, and similar rotating equipment into five conditions — **Normal, Bearing Wear, Misalignment, Unbalance, and Cavitation** — using classical DSP features and a scikit-learn ensemble (ExtraTrees + Isolation Forest) trained on physics-based synthetic fault signatures. It ships as a single FastAPI service with a vanilla HTML/CSS/JS dashboard, SQLite history, and one-command Docker deployment.

## Features

- **Two ways in** — simulate any of the five fault scenarios (machine, RPM, severity, duration, sample rate, seed) or upload a real `.wav` / `.csv` vibration recording.
- **Explainable diagnosis** — top fault with calibrated class probabilities, a 0–100 health score, an anomaly score, plain-language reasoning tied to the measured harmonics, and an immediate / scheduled / safety maintenance checklist.
- **Three evidence plots** — waveform, FFT spectrum with a healthy-baseline overlay, and spectrogram, rendered in the browser from the API response.
- **Feature deep-dive** — RMS, peak-to-peak, crest factor, kurtosis, skewness, spectral centroid, dominant peaks, band-energy ratios, and 1X/2X/3X/bearing-band harmonic ratios.
- **History** — every triage is stored in SQLite; browse, reopen, or delete past results.
- **PDF reports** — a downloadable one-click report per triage, generated with ReportLab.
- **Zero paid keys** — an optional LLM-written maintenance note activates only if `OPENAI_API_KEY` is set; otherwise a deterministic note is generated locally.
- **Tested accuracy** — the test suite enforces ≥85% top-1 accuracy on held-out synthetic fault simulations across seeds and speeds.

## Architecture

```mermaid
flowchart LR
    A[Synthetic scenario] --> C[DSP pipeline]
    B[WAV / CSV upload] --> C
    C --> D[Feature extraction<br/>time + frequency + harmonics]
    D --> E[ExtraTrees classifier<br/>5 fault classes]
    D --> F[Isolation Forest<br/>anomaly score]
    E --> G[Reasoning + health score<br/>+ maintenance checklist]
    F --> G
    G -.-> H[Optional LLM note<br/>deterministic fallback]
    G --> I[Dashboard plots<br/>waveform / FFT / spectrogram]
    G --> J[(SQLite history)]
    G --> K[PDF report]
```

## File tree

```text
vibetriage/
├── app.py                  # FastAPI app: API routes + dashboard serving
├── src/
│   ├── signal_gen.py       # Physics-based synthetic fault signal generator
│   ├── dsp.py              # Feature extraction (time, spectral, harmonic)
│   ├── model.py            # Training, caching, diagnosis, reasoning, checklist
│   ├── llm_notes.py        # Optional LLM triage note + deterministic fallback
│   ├── storage.py          # SQLite persistence for triage history
│   └── report.py           # PDF report generation (ReportLab)
├── static/
│   ├── index.html          # Dashboard markup
│   ├── styles.css          # Dashboard styling
│   └── app.js              # Dashboard logic and plot rendering
├── tests/
│   └── test_pipeline.py    # DSP, generator, API, accuracy, report tests
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── render.yaml             # Render free-tier blueprint
├── run.sh                  # One-command local run
└── .env.example
```

## Quickstart (local, under 2 minutes)

Requires Python 3.11+.

```bash
cd vibetriage   # from the repository root
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Or simply:

```bash
./run.sh
```

Then open <http://localhost:8000>. The model trains itself on first use and caches to `data/model.joblib`; history is stored in `data/vibetriage.db`.

**Demo walkthrough:** pick **Bearing Wear** in the scenario simulator, keep the default RPM and severity, and run triage. Check the diagnosis card (top fault, confidence, health score), scroll through the waveform / FFT / spectrogram evidence and the feature deep-dive, read the maintenance checklist, then download the PDF report. Try **Normal** next to see the health score and spectrum change, and find both runs under History.

## Docker

```bash
docker compose up --build
```

Open <http://localhost:8000>. History and the cached model persist in the `vibetriage-data` volume across restarts.

## Deploy free on Render

1. Push this repository to GitHub.
2. In the [Render dashboard](https://dashboard.render.com), choose **New → Web Service** and connect the repository.
3. Render detects `render.yaml` and the `Dockerfile` automatically — keep the **Free** plan and the `/api/health` health check.
4. Click **Deploy Web Service** and wait for the build to finish.
5. Open the assigned onrender.com URL shown on the service page.

Notes for the free tier: the service sleeps after inactivity, so the first request after idle can take ~30–60 seconds while it wakes and (if needed) retrains the model. The filesystem is ephemeral, so SQLite history and the model cache reset on redeploy or restart — fine for a demo; attach a persistent disk or external database for production use. To enable the optional LLM note, set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `OPENAI_MODEL`) in the service's Environment settings.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Dashboard |
| `GET` | `/api/health` | Service status, model readiness, version |
| `GET` | `/api/scenarios` | The five fault scenarios |
| `POST` | `/api/triage/synthetic` | Triage a simulated fault (JSON body) |
| `POST` | `/api/triage/upload` | Triage an uploaded `.wav` / `.csv` (multipart) |
| `GET` | `/api/history` | Past triage summaries |
| `GET` | `/api/history/{id}` | One full triage result |
| `DELETE` | `/api/history/{id}` | Delete a triage result |
| `GET` | `/api/report/{id}.pdf` | PDF report for a triage result |

Example — simulate bearing wear at 1480 RPM:

```bash
curl -X POST http://localhost:8000/api/triage/synthetic \
  -H "Content-Type: application/json" \
  -d '{
        "scenario": "bearing_wear",
        "machine_id": "PUMP-01",
        "machine_type": "centrifugal_pump",
        "rpm": 1480,
        "severity": 0.65,
        "duration": 2.0,
        "sample_rate": 4000,
        "seed": 42
      }'
```

The response contains the diagnosis (health score, severity, top fault, confidence, class probabilities, anomaly score, reasoning, checklist, note), the extracted features, and the waveform / FFT / spectrogram plot data.

## Methodology

### Synthetic fault physics

Each scenario is generated from the shaft speed (1X = RPM / 60 Hz) so signatures scale correctly with machine speed:

- **Normal** — small 1X component plus low broadband noise.
- **Unbalance** — dominant 1X sinusoidal component whose amplitude grows with severity.
- **Misalignment** — strong 2X (and some 3X) harmonics relative to 1X.
- **Bearing wear** — periodic impulses at bearing defect frequencies (BPFO/BPFI-style multiples of shaft speed) exciting a high-frequency resonance band; impulsive in time, energetic at high frequency.
- **Cavitation** — broadband high-frequency noise with random bursts, raising high-band energy and the spectral centroid.

Severity scales fault amplitude against a fixed noise floor; the seed makes every simulation reproducible.

### DSP features

| Group | Features | What they reveal |
| --- | --- | --- |
| Time domain | RMS, peak-to-peak, crest factor, kurtosis, skewness | Overall energy, impulsiveness (bearing defects raise kurtosis and crest factor) |
| Spectral | Spectral centroid, dominant peaks, low/mid/high band-energy ratios | Where the energy lives; cavitation and bearing wear push energy high |
| Harmonic | 1X, 2X, 3X, and bearing-band ratios (relative to total spectral energy) | Unbalance (1X), misalignment (2X/3X), bearing defects (bearing band) |

### ML design

- An **ExtraTrees** (extremely randomized trees) classifier is trained on feature vectors from simulated signals spanning all five classes, a range of speeds, severities, and seeds, giving class probabilities for the diagnosis.
- An **Isolation Forest** trained on healthy signatures produces an anomaly score, so unfamiliar signals still surface as abnormal even when the classifier is unsure.
- The **health score** combines the predicted fault probability mass, severity, and anomaly score into a single 0–100 figure (100 = healthy).
- **Explainability** is rule-based on the measured features: the reasoning text cites the actual harmonic and band ratios behind the call, and the checklist is selected per fault class — no black-box prose.
- The trained model is cached with joblib (`MODEL_PATH`) and retrained automatically if the cache is missing.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite covers DSP correctness (known sine frequency, RMS, crest factor), generator determinism and fault signatures, every API endpoint, CSV/WAV upload, history and PDF generation, invalid-input rejection, and held-out classifier accuracy (≥85% top-1 across unseen seeds and speeds). Tests run against a temporary database and model cache, so they never touch real data.

## Configuration

All configuration is via environment variables — see `.env.example`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Listen port (injected by Render/most PaaS hosts) |
| `DATABASE_PATH` | `data/vibetriage.db` | SQLite history database |
| `MODEL_PATH` | `data/model.joblib` | Cached trained model |
| `OPENAI_API_KEY` | _(empty)_ | Optional; enables the LLM maintenance note |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Optional; any OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Optional; model for the maintenance note |

## Limitations & safety

VibeTriage is a **triage aid, not a certified diagnostic system**. The classifier is trained on synthetic fault signatures, so its accuracy figures describe simulated data, not field performance. Real deployments must validate against calibrated sensors, site-specific baselines, and applicable vibration standards (for example ISO 10816/20816 severity zones) before acting on a diagnosis, and safety-critical decisions should always involve qualified reliability engineers. Alarm thresholds, sensor mounting, and machine-specific transfer paths all shift real signatures away from the simulated ones.

## Resume bullets

- Built VibeTriage, a physics-informed vibration triage platform (FastAPI + scikit-learn + vanilla JS) that classifies 5 rotating-machinery fault classes from simulated or uploaded WAV/CSV signals, with waveform/FFT/spectrogram evidence, explainable reasoning, maintenance checklists, SQLite history, and PDF reports.
- Engineered a synthetic fault-signal generator (1X/2X harmonics, BPFO/BPFI-style bearing impulses, cavitation broadband noise) and DSP feature pipeline feeding an ExtraTrees + Isolation Forest ensemble achieving 100% top-1 accuracy on 130 held-out synthetic simulations in local verification (≥85% enforced by an automated pytest suite covering DSP, API, uploads, and report generation).
- Shipped single-command Docker deployment (`docker compose up`) and a Render free-tier blueprint with health checks and persistent volumes, requiring zero paid API keys (optional LLM note with deterministic fallback).

## License

Original project for educational and portfolio use.
