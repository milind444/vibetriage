"""VibeTriage FastAPI entrypoint.

Run directly (``python app.py``) to serve with uvicorn on ``PORT``
(default 8000), or import ``app`` for ASGI servers / tests.

Endpoints:
    GET    /                        frontend (static/index.html)
    GET    /api/health              liveness + model readiness
    GET    /api/scenarios           synthetic fault scenarios
    POST   /api/triage/synthetic    triage a generated signal (JSON body)
    POST   /api/triage/upload       triage an uploaded .wav / .csv (multipart)
    GET    /api/history             newest-first result summaries
    GET    /api/history/{id}        full stored result
    DELETE /api/history/{id}        delete a stored result
    GET    /api/report/{id}.pdf     PDF report for a stored result

Invalid input is rejected with HTTP 400 and a ``{"detail": msg}`` body.
"""

from __future__ import annotations

import math
import os
import struct
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src import llm_notes, model, report, storage
from src.dsp import analyze, plot_data
from src.signal_gen import SCENARIOS, SCENARIO_IDS, generate_signal

VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm (train or load) the model at startup so the first triage request
    # is fast; /api/health itself never triggers training.
    model.warm_model()
    yield


app = FastAPI(title="VibeTriage", version=VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Validation helpers (all raise HTTP 400 with a clear message)
# ---------------------------------------------------------------------------

def _bad(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise _bad(f"'{name}' must be a number.")
    try:
        number = float(value)  # accepts numeric strings from form data
    except (TypeError, ValueError):
        raise _bad(f"'{name}' must be a number, got {value!r}.")
    if not math.isfinite(number):
        raise _bad(f"'{name}' must be finite.")
    return number


def _as_int(value: object, name: str) -> int:
    number = _as_float(value, name)
    if number != int(number):
        raise _bad(f"'{name}' must be an integer, got {value!r}.")
    return int(number)


def _as_text(value: object, name: str, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        raise _bad(f"'{name}' must not be empty.")
    if len(text) > 100:
        raise _bad(f"'{name}' is too long (max 100 characters).")
    return text


def _validate_common(rpm: float, sample_rate: int) -> None:
    if not 60.0 <= rpm <= 60000.0:
        raise _bad("'rpm' must be between 60 and 60000.")
    if not 500 <= sample_rate <= 96000:
        raise _bad("'sample_rate' must be between 500 and 96000 Hz.")


def _validate_signal(x: np.ndarray, sample_rate: int) -> float:
    """Validate a decoded signal; returns its duration in seconds."""
    if x.size < 256:
        raise _bad(f"Signal too short: {x.size} samples (minimum 256).")
    if not np.all(np.isfinite(x)):
        raise _bad("Signal contains non-finite values (NaN or infinity).")
    duration = x.size / float(sample_rate)
    if duration < 0.25:
        raise _bad(f"Signal too short: {duration:.3f}s (minimum 0.25s).")
    if duration > 30.0:
        raise _bad(f"Signal too long: {duration:.1f}s (maximum 30s).")
    return duration


# ---------------------------------------------------------------------------
# Upload decoding: WAV (PCM 8/16/24/32-bit + IEEE float) and CSV
# ---------------------------------------------------------------------------

def _parse_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Parse a RIFF/WAVE file manually; returns (mono signal, sample_rate)."""
    if len(data) < 44 or data[0:4] not in (b"RIFF", b"RIFX") or data[8:12] != b"WAVE":
        raise _bad("File is not a valid WAV (missing RIFF/WAVE header).")
    endian = "<" if data[0:4] == b"RIFF" else ">"
    fmt: bytes | None = None
    pcm: bytes | None = None
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from(endian + "I", data, offset + 4)[0]
        body_start = offset + 8
        body = data[body_start : body_start + chunk_size]
        if chunk_id == b"fmt ":
            fmt = body
        elif chunk_id == b"data":
            pcm = body
        offset = body_start + chunk_size + (chunk_size % 2)  # chunks are word-aligned
    if fmt is None or len(fmt) < 16:
        raise _bad("WAV file is missing its format chunk.")
    if pcm is None:
        raise _bad("WAV file is missing its data chunk.")

    audio_format, channels, sample_rate = struct.unpack_from(endian + "HHI", fmt, 0)
    bits_per_sample = struct.unpack_from(endian + "H", fmt, 14)[0]
    if audio_format == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE
        audio_format = struct.unpack_from(endian + "H", fmt, 24)[0]
    if channels < 1 or channels > 64:
        raise _bad(f"WAV channel count {channels} is not supported.")
    if sample_rate <= 0:
        raise _bad("WAV file has an invalid sample rate.")

    if audio_format == 1:  # PCM integer
        if bits_per_sample == 8:
            samples = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
            bytes_per_sample = 1
        elif bits_per_sample == 16:
            samples = np.frombuffer(pcm, dtype=np.dtype(endian + "i2")).astype(np.float64) / 32768.0
            bytes_per_sample = 2
        elif bits_per_sample == 24:
            raw = np.frombuffer(pcm, dtype=np.uint8)
            usable = (raw.size // 3) * 3
            triplets = raw[:usable].reshape(-1, 3).astype(np.int32)
            if endian == "<":
                values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
            else:
                values = (triplets[:, 0] << 16) | (triplets[:, 1] << 8) | triplets[:, 2]
            values = np.where(values >= 2**23, values - 2**24, values)
            samples = values.astype(np.float64) / 8388608.0
            bytes_per_sample = 3
        elif bits_per_sample == 32:
            samples = np.frombuffer(pcm, dtype=np.dtype(endian + "i4")).astype(np.float64) / 2147483648.0
            bytes_per_sample = 4
        else:
            raise _bad(f"Unsupported WAV PCM bit depth: {bits_per_sample}.")
    elif audio_format == 3:  # IEEE float
        if bits_per_sample == 32:
            samples = np.frombuffer(pcm, dtype=np.dtype(endian + "f4")).astype(np.float64)
            bytes_per_sample = 4
        elif bits_per_sample == 64:
            samples = np.frombuffer(pcm, dtype=np.dtype(endian + "f8")).astype(np.float64)
            bytes_per_sample = 8
        else:
            raise _bad(f"Unsupported WAV float bit depth: {bits_per_sample}.")
    else:
        raise _bad(f"Unsupported WAV audio format code: {audio_format}.")

    frames = samples.size // channels
    if frames == 0:
        raise _bad("WAV file contains no audio samples.")
    samples = samples[: frames * channels].reshape(frames, channels)
    mono = np.mean(samples, axis=1) if channels > 1 else samples[:, 0]
    return mono.astype(np.float64), int(sample_rate)


def _parse_csv(data: bytes) -> np.ndarray:
    """Parse a one-column or time,value CSV; tolerant of headers/delimiters."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise _bad("CSV file is empty.")

    sample_lines = lines[:10]
    counts = {
        delim: sum(line.count(delim) for line in sample_lines)
        for delim in (",", ";", "\t")
    }
    delimiter = max(counts, key=counts.get)
    if counts[delimiter] == 0:
        delimiter = None  # whitespace-separated or single column

    rows: list[list[float | None]] = []
    for line in lines:
        tokens = line.split(delimiter) if delimiter else line.split()
        row: list[float | None] = []
        for token in tokens:
            token = token.strip().strip('"').strip("'")
            try:
                value = float(token)
                row.append(value if math.isfinite(value) else None)
            except ValueError:
                row.append(None)
        if any(v is not None for v in row):
            rows.append(row)
    if not rows:
        raise _bad("CSV file contains no numeric values.")

    # Decide the value column from fully-numeric rows (headers already gone).
    full_rows = [r for r in rows if all(v is not None for v in r)]
    reference = full_rows or rows
    width = Counter(len(r) for r in reference).most_common(1)[0][0]
    if width >= 2:
        first_col = [r[0] for r in full_rows if len(r) == width and r[0] is not None]
        increasing = (
            len(first_col) > 1
            and sum(b > a for a, b in zip(first_col, first_col[1:]))
            >= 0.95 * (len(first_col) - 1)
        )
        # Monotonic first column => time,value; otherwise take the last column.
        value_index = 1 if increasing else width - 1
    else:
        value_index = 0

    values = [
        r[value_index]
        for r in rows
        if len(r) > value_index and r[value_index] is not None
    ]
    if not values:
        raise _bad("CSV file contains no numeric values in its value column.")
    return np.array(values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Shared triage pipeline
# ---------------------------------------------------------------------------

def _run_triage(
    x: np.ndarray,
    sample_rate: int,
    rpm: float,
    machine_id: str,
    machine_type: str,
    source: str,
    scenario: str | None,
    filename: str | None,
) -> dict:
    duration = _validate_signal(x, sample_rate)
    features, vector, _ = analyze(x, sample_rate, rpm)
    diagnosis = model.diagnose(features, vector, rpm=rpm)
    note, note_source = llm_notes.make_note(diagnosis, features, machine_type)
    diagnosis["note"] = note
    diagnosis["note_source"] = note_source
    result = {
        "id": 0,  # replaced with the stored id below
        "created_at": datetime.now(timezone.utc).isoformat(),
        "machine_id": machine_id,
        "machine_type": machine_type,
        "source": source,
        "scenario": scenario,
        "filename": filename,
        "rpm": float(rpm),
        "sample_rate": int(sample_rate),
        "duration_s": round(duration, 6),
        "diagnosis": diagnosis,
        "features": features,
        "plots": plot_data(x, sample_rate, rpm),
    }
    result["id"] = storage.save_result(result)
    return result


def _parse_id(raw: str) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail="Result not found.")
    if value <= 0:
        raise HTTPException(status_code=404, detail="Result not found.")
    return value


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file), media_type="text/html")
    return JSONResponse(
        {"name": "VibeTriage", "version": VERSION, "docs": "/docs",
         "health": "/api/health"}
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "model_ready": model.is_model_ready(), "version": VERSION}


@app.get("/api/scenarios")
async def scenarios():
    return {"scenarios": [dict(s) for s in SCENARIOS]}


@app.post("/api/triage/synthetic")
async def triage_synthetic(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise _bad("Request body must be valid JSON.")
    if not isinstance(body, dict):
        raise _bad("Request body must be a JSON object.")

    scenario = body.get("scenario")
    if scenario not in SCENARIO_IDS:
        raise _bad(
            f"'scenario' must be one of {SCENARIO_IDS}, got {scenario!r}."
        )
    machine_id = _as_text(body.get("machine_id", "M-001"), "machine_id", "M-001")
    machine_type = _as_text(body.get("machine_type", "Motor"), "machine_type", "Motor")
    rpm = _as_float(body.get("rpm", 1480), "rpm")
    severity = _as_float(body.get("severity", 0.65), "severity")
    duration = _as_float(body.get("duration", 2.0), "duration")
    sample_rate = _as_int(body.get("sample_rate", 8000), "sample_rate")
    seed = _as_int(body.get("seed", 42), "seed")
    _validate_common(rpm, sample_rate)
    if not 0.0 <= severity <= 1.0:
        raise _bad("'severity' must be between 0 and 1.")
    if not 0.25 <= duration <= 30.0:
        raise _bad("'duration' must be between 0.25 and 30 seconds.")

    _, x = generate_signal(
        scenario, duration=duration, sample_rate=sample_rate, rpm=rpm,
        severity=severity, seed=seed,
    )
    try:
        return _run_triage(
            x, sample_rate, rpm, machine_id, machine_type,
            source="synthetic", scenario=scenario, filename=None,
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Triage failed: {exc}")


@app.post("/api/triage/upload")
async def triage_upload(request: Request):
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read") or not getattr(upload, "filename", None):
        raise _bad("Multipart form must include a 'file' upload (.wav or .csv).")
    filename = str(upload.filename)
    extension = Path(filename).suffix.lower()
    if extension not in (".wav", ".csv"):
        raise _bad(
            f"Unsupported file type '{extension or filename}'; upload a .wav or .csv file."
        )
    machine_id = _as_text(form.get("machine_id", "M-001"), "machine_id", "M-001")
    machine_type = _as_text(form.get("machine_type", "Motor"), "machine_type", "Motor")
    rpm = _as_float(form.get("rpm", 1480), "rpm")
    form_sample_rate = _as_int(form.get("sample_rate", 8000), "sample_rate")
    _validate_common(rpm, form_sample_rate)

    data = await upload.read()
    if not data:
        raise _bad("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise _bad(
            f"Uploaded file is {len(data) / (1024 * 1024):.1f} MB; maximum is 20 MB."
        )

    if extension == ".wav":
        x, sample_rate = _parse_wav(data)
        if not 500 <= sample_rate <= 96000:
            raise _bad(
                f"WAV sample rate {sample_rate} Hz is outside the supported "
                "500-96000 Hz range."
            )
    else:
        x = _parse_csv(data)
        sample_rate = form_sample_rate

    try:
        return _run_triage(
            x, sample_rate, rpm, machine_id, machine_type,
            source="upload", scenario=None, filename=filename,
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Triage failed: {exc}")


@app.get("/api/history")
async def history(limit: str = "100"):
    try:
        limit_value = int(limit)
    except ValueError:
        raise _bad("'limit' must be an integer.")
    limit_value = max(1, min(limit_value, 500))
    return {"items": storage.list_history(limit=limit_value)}


@app.get("/api/history/{result_id}")
async def history_item(result_id: str):
    result = storage.get_result(_parse_id(result_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found.")
    return result


@app.delete("/api/history/{result_id}")
async def history_delete(result_id: str):
    if not storage.delete_result(_parse_id(result_id)):
        raise HTTPException(status_code=404, detail="Result not found.")
    return {"deleted": True}


@app.get("/api/report/{result_id}.pdf")
async def report_pdf(result_id: str):
    result = storage.get_result(_parse_id(result_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found.")
    pdf = report.build_pdf(result)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="vibetriage-{result["id"]}.pdf"'
        },
    )


if __name__ == "__main__":
    import uvicorn

    try:
        port = int(os.environ.get("PORT", "8000"))
    except ValueError:
        port = 8000
    uvicorn.run(app, host="0.0.0.0", port=port)
