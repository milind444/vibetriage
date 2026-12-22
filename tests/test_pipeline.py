"""End-to-end and unit tests for VibeTriage.

Covers the DSP layer, the synthetic signal generator, the HTTP API
(synthetic triage, CSV/WAV upload, history, PDF report), held-out
classifier accuracy, and invalid-input handling.

Isolation: DATABASE_PATH and MODEL_PATH are pointed at a fresh temp
directory before the app is imported, so tests never touch real data.
The first request may train the model, hence the module-scoped client.
"""

import io
import os
import sys
import tempfile
import wave

import numpy as np
import pytest

# --- Isolate storage/model cache BEFORE importing the app -------------------
_TMPDIR = tempfile.mkdtemp(prefix="vibetriage-tests-")
os.environ["DATABASE_PATH"] = os.path.join(_TMPDIR, "vibetriage.db")
os.environ["MODEL_PATH"] = os.path.join(_TMPDIR, "model.joblib")
os.environ.pop("OPENAI_API_KEY", None)  # force deterministic note fallback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from src.dsp import extract_features, feature_vector  # noqa: E402
from src.signal_gen import generate_signal  # noqa: E402

CLASSES = ["normal", "bearing_wear", "misalignment", "unbalance", "cavitation"]
SAMPLE_RATE = 4000
DURATION = 2.0


@pytest.fixture(scope="module")
def client():
    from app import app

    with TestClient(app) as test_client:
        yield test_client


def synthetic_payload(scenario, rpm=1480, severity=0.65, seed=42):
    return {
        "scenario": scenario,
        "machine_id": "PUMP-01",
        "machine_type": "centrifugal_pump",
        "rpm": rpm,
        "severity": severity,
        "duration": DURATION,
        "sample_rate": SAMPLE_RATE,
        "seed": seed,
    }


def post_synthetic(client, scenario, **kwargs):
    response = client.post(
        "/api/triage/synthetic", json=synthetic_payload(scenario, **kwargs)
    )
    assert response.status_code == 200, response.text
    return response.json()


def probability_total(probabilities):
    if isinstance(probabilities, dict):
        return sum(float(v) for v in probabilities.values())
    return float(sum(probabilities))


def peak_frequencies(dominant_peaks):
    """Extract frequencies from dominant_peaks regardless of exact shape."""
    frequencies = []
    for peak in dominant_peaks:
        if isinstance(peak, dict):
            for key in ("frequency_hz", "freq_hz", "frequency", "freq"):
                if key in peak:
                    frequencies.append(float(peak[key]))
                    break
        elif isinstance(peak, (list, tuple)):
            frequencies.append(float(peak[0]))
        else:
            frequencies.append(float(peak))
    return frequencies


# --- DSP unit tests ----------------------------------------------------------

def test_dsp_sine_wave_known_frequency():
    sample_rate = 2000
    amplitude = 2.0
    frequency = 50.0
    t = np.arange(0, 2.0, 1.0 / sample_rate)
    x = amplitude * np.sin(2 * np.pi * frequency * t)

    features = extract_features(x, sample_rate, rpm=3000)

    assert features["rms"] == pytest.approx(amplitude / np.sqrt(2), rel=0.02)
    assert features["crest_factor"] == pytest.approx(np.sqrt(2), rel=0.02)
    assert features["peak_to_peak"] == pytest.approx(2 * amplitude, rel=0.02)

    peaks = peak_frequencies(features["dominant_peaks"])
    assert peaks, "expected at least one dominant peak"
    assert min(abs(p - frequency) for p in peaks) < 2.0


def test_dsp_feature_keys_and_band_ratios():
    _, x = generate_signal("unbalance", DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    features = extract_features(x, SAMPLE_RATE, rpm=1480)

    for key in (
        "rms",
        "peak_to_peak",
        "crest_factor",
        "kurtosis",
        "skewness",
        "spectral_centroid_hz",
        "dominant_peaks",
        "band_energy_ratios",
        "harmonic_ratios",
    ):
        assert key in features, f"missing feature: {key}"

    bands = features["band_energy_ratios"]
    assert set(bands) == {"low", "mid", "high"}
    assert sum(bands.values()) == pytest.approx(1.0, abs=0.02)

    harmonics = features["harmonic_ratios"]
    for key in ("one_x", "two_x", "three_x", "bearing_band"):
        assert key in harmonics
        assert np.isfinite(harmonics[key])


def test_feature_vector_shape_and_names():
    _, x = generate_signal("misalignment", DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    vector, names = feature_vector(x, SAMPLE_RATE, rpm=1480)

    vector = np.asarray(vector, dtype=float)
    assert vector.ndim == 1
    assert len(vector) == len(names)
    assert len(names) >= 8
    assert np.all(np.isfinite(vector))


# --- Signal generator tests --------------------------------------------------

def test_generator_determinism_and_shape():
    t1, x1 = generate_signal("bearing_wear", DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    t2, x2 = generate_signal("bearing_wear", DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    _, x3 = generate_signal("bearing_wear", DURATION, SAMPLE_RATE, 1480, 0.65, 43)

    assert len(x1) == int(DURATION * SAMPLE_RATE)
    assert len(t1) == len(x1)
    np.testing.assert_array_equal(x1, x2)
    assert not np.array_equal(x1, x3)


@pytest.mark.parametrize("scenario", CLASSES)
def test_generator_each_scenario_finite_nonzero(scenario):
    _, x = generate_signal(scenario, DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    x = np.asarray(x, dtype=float)
    assert np.all(np.isfinite(x))
    assert np.sqrt(np.mean(x**2)) > 0


def test_generator_fault_signatures_differ_from_normal():
    _, normal = generate_signal("normal", DURATION, SAMPLE_RATE, 1480, 0.65, 42)
    _, cavitation = generate_signal(
        "cavitation", DURATION, SAMPLE_RATE, 1480, 0.65, 42
    )
    _, bearing = generate_signal(
        "bearing_wear", DURATION, SAMPLE_RATE, 1480, 0.65, 42
    )

    normal_f = extract_features(normal, SAMPLE_RATE, rpm=1480)
    cavitation_f = extract_features(cavitation, SAMPLE_RATE, rpm=1480)
    bearing_f = extract_features(bearing, SAMPLE_RATE, rpm=1480)

    # Cavitation is broadband high-frequency energy; bearing wear is
    # impulsive, which raises kurtosis. At least one signature must show.
    assert (
        cavitation_f["band_energy_ratios"]["high"]
        > normal_f["band_energy_ratios"]["high"]
        or bearing_f["kurtosis"] > normal_f["kurtosis"]
    )


# --- API tests ---------------------------------------------------------------

def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_ready"], bool)
    assert body["version"] == "1.0.0"


def test_scenarios(client):
    response = client.get("/api/scenarios")
    assert response.status_code == 200
    scenarios = response.json()["scenarios"]
    assert len(scenarios) == 5
    assert {s["id"] for s in scenarios} == set(CLASSES)
    for scenario in scenarios:
        assert scenario["label"]
        assert scenario["description"]


def test_dashboard(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "VibeTriage" in response.text


@pytest.mark.parametrize("scenario", CLASSES)
def test_synthetic_each_scenario(client, scenario):
    result = post_synthetic(client, scenario)

    assert result["id"]
    assert result["machine_id"] == "PUMP-01"
    assert result["scenario"] == scenario

    diagnosis = result["diagnosis"]
    assert diagnosis["top_fault"] == scenario
    assert diagnosis["top_label"]
    assert 0.0 <= float(diagnosis["confidence"]) <= 1.0
    assert 0.0 <= float(diagnosis["health_score"]) <= 100.0
    assert probability_total(diagnosis["probabilities"]) == pytest.approx(
        1.0, abs=0.02
    )
    assert diagnosis["reasoning"]
    assert diagnosis["note"]
    for key in ("immediate", "scheduled", "safety"):
        assert key in diagnosis["checklist"]

    features = result["features"]
    assert features["rms"] > 0
    assert sum(features["band_energy_ratios"].values()) == pytest.approx(
        1.0, abs=0.02
    )

    plots = result["plots"]
    assert len(plots["waveform"]["t"]) > 0
    assert len(plots["waveform"]["y"]) == len(plots["waveform"]["t"])
    assert len(plots["fft"]["frequency_hz"]) > 0
    assert len(plots["fft"]["magnitude_db"]) == len(plots["fft"]["frequency_hz"])
    assert len(plots["spectrogram"]["time_s"]) > 0
    assert len(plots["spectrogram"]["frequency_hz"]) > 0
    assert len(plots["spectrogram"]["magnitude_db"]) == len(
        plots["spectrogram"]["frequency_hz"]
    )


def test_normal_healthier_than_bearing_wear(client):
    normal = post_synthetic(client, "normal")
    bearing = post_synthetic(client, "bearing_wear")
    assert (
        float(normal["diagnosis"]["health_score"])
        > float(bearing["diagnosis"]["health_score"])
    )


def test_held_out_accuracy(client):
    correct = 0
    total = 0
    for scenario in CLASSES:
        for seed in (7, 123, 2024):
            for rpm in (1200, 2400):
                result = post_synthetic(
                    client, scenario, rpm=rpm, severity=0.7, seed=seed
                )
                total += 1
                if result["diagnosis"]["top_fault"] == scenario:
                    correct += 1
    accuracy = correct / total
    assert accuracy >= 0.85, f"held-out accuracy {accuracy:.2f} ({correct}/{total})"


# --- Upload tests ------------------------------------------------------------

def upload(client, filename, content, content_type, rpm=1480):
    return client.post(
        "/api/triage/upload",
        files={"file": (filename, content, content_type)},
        data={
            "machine_id": "PUMP-01",
            "machine_type": "centrifugal_pump",
            "rpm": str(rpm),
            "sample_rate": str(SAMPLE_RATE),
        },
    )


def test_upload_csv_unbalance(client):
    _, x = generate_signal("unbalance", DURATION, SAMPLE_RATE, 1480, 0.7, 99)
    csv_text = "value\n" + "\n".join(f"{v:.6f}" for v in x) + "\n"

    response = upload(client, "unbalance.csv", csv_text.encode(), "text/csv")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["id"]
    assert result["diagnosis"]["top_fault"] == "unbalance"


def test_upload_wav_bearing(client):
    _, x = generate_signal("bearing_wear", DURATION, SAMPLE_RATE, 1480, 0.7, 99)
    x = np.asarray(x, dtype=float)
    peak = np.max(np.abs(x)) or 1.0
    pcm = np.clip(x / peak * 0.9, -1.0, 1.0)
    frames = (pcm * 32767).astype("<i2").tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(frames)

    response = upload(client, "bearing.wav", buffer.getvalue(), "audio/wav")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["id"]
    assert result["diagnosis"]["top_fault"] in CLASSES


# --- History and report tests ------------------------------------------------

def test_history_list_and_get(client):
    created = post_synthetic(client, "misalignment", seed=555)

    response = client.get("/api/history")
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) > 0
    assert created["id"] in {item["id"] for item in items}

    response = client.get(f"/api/history/{created['id']}")
    assert response.status_code == 200
    fetched = response.json()
    assert fetched["id"] == created["id"]
    assert fetched["diagnosis"]["top_fault"] == "misalignment"


def test_history_delete_then_404(client):
    created = post_synthetic(client, "cavitation", seed=777)

    response = client.delete(f"/api/history/{created['id']}")
    assert response.status_code in (200, 204)

    response = client.get(f"/api/history/{created['id']}")
    assert response.status_code == 404


def test_pdf_report(client):
    created = post_synthetic(client, "bearing_wear", seed=888)

    response = client.get(f"/api/report/{created['id']}.pdf")
    assert response.status_code == 200
    assert "pdf" in response.headers["content-type"].lower()
    assert response.content.startswith(b"%PDF")
    assert len(response.content) > 1000


# --- Invalid input tests -----------------------------------------------------

def test_upload_txt_rejected(client):
    response = upload(client, "notes.txt", b"not a signal", "text/plain")
    assert response.status_code == 400


def test_upload_empty_csv_rejected(client):
    response = upload(client, "empty.csv", b"", "text/csv")
    assert response.status_code == 400


def test_synthetic_bad_scenario_rejected(client):
    response = client.post(
        "/api/triage/synthetic", json=synthetic_payload("broken_gearbox")
    )
    assert response.status_code == 400
