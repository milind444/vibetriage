"""PDF triage report generation with reportlab (no matplotlib).

:func:`build_pdf` renders a stored result object into a self-contained PDF:
header, health summary, fault probabilities, DSP metrics, reasoning,
inspection checklist, and small waveform/FFT line charts drawn with
reportlab.graphics from the result's plot arrays. Text is kept ASCII-safe
for reliable encoding in the standard PDF fonts.
"""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_SEVERITY_COLORS = {
    "Healthy": colors.HexColor("#1e7d32"),
    "Advisory": colors.HexColor("#b58900"),
    "Warning": colors.HexColor("#e65100"),
    "Critical": colors.HexColor("#b71c1c"),
}

_DISCLAIMER = (
    "Disclaimer: VibeTriage is a triage aid only and not a certified "
    "diagnosis. Confirm findings with qualified vibration analysis before "
    "acting on safety-critical equipment."
)


def _ascii(text: object) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def _p(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(_ascii(text)), style)


def _downsample(xs: list, ys: list, max_points: int = 400) -> list[tuple[float, float]]:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)]
    if len(pairs) <= max_points:
        return pairs
    step = len(pairs) / max_points
    return [pairs[int(i * step)] for i in range(max_points)]


def _line_chart(
    series: list[list[tuple[float, float]]],
    stroke_colors: list,
    width: float = 170 * mm,
    height: float = 52 * mm,
) -> Drawing:
    drawing = Drawing(width, height)
    plot = LinePlot()
    plot.x = 14 * mm
    plot.y = 8 * mm
    plot.width = width - 18 * mm
    plot.height = height - 14 * mm
    plot.data = [s for s in series if len(s) >= 2] or [[(0.0, 0.0), (1.0, 0.0)]]
    all_x = [x for s in plot.data for x, _ in s]
    all_y = [y for s in plot.data for _, y in s]
    x_lo, x_hi = min(all_x), max(all_x)
    y_lo, y_hi = min(all_y), max(all_y)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0
    y_pad = 0.08 * (y_hi - y_lo)
    plot.xValueAxis.valueMin = x_lo
    plot.xValueAxis.valueMax = x_hi
    plot.yValueAxis.valueMin = y_lo - y_pad
    plot.yValueAxis.valueMax = y_hi + y_pad
    plot.xValueAxis.labels.fontSize = 7
    plot.yValueAxis.labels.fontSize = 7
    plot.xValueAxis.strokeColor = colors.HexColor("#888888")
    plot.yValueAxis.strokeColor = colors.HexColor("#888888")
    for i, color in enumerate(stroke_colors[: len(plot.data)]):
        plot.lines[i].strokeColor = color
        plot.lines[i].strokeWidth = 1.0
    drawing.add(plot)
    return drawing


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(15 * mm, 12 * mm, _DISCLAIMER)
    canvas.drawRightString(A4[0] - 15 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(result: dict) -> bytes:
    """Render a triage result object to PDF bytes."""
    diagnosis = result.get("diagnosis", {})
    features = result.get("features", {})
    plots = result.get("plots", {})

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VibeTitle", parent=styles["Title"], fontSize=20, spaceAfter=2 * mm
    )
    heading = ParagraphStyle(
        "VibeHeading", parent=styles["Heading2"], fontSize=13,
        spaceBefore=6 * mm, spaceAfter=2 * mm,
    )
    body = ParagraphStyle("VibeBody", parent=styles["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("VibeSmall", parent=body, fontSize=9, leading=12)
    bullet = ParagraphStyle(
        "VibeBullet", parent=body, leftIndent=6 * mm, bulletIndent=2 * mm,
        spaceAfter=1.2 * mm,
    )

    story: list = []
    story.append(_p("VibeTriage Report", title_style))
    source_line = result.get("source", "")
    if result.get("scenario"):
        source_line += f" / {result['scenario']}"
    if result.get("filename"):
        source_line += f" / {result['filename']}"
    meta = [
        ["Machine ID", _ascii(result.get("machine_id", "-"))],
        ["Machine type", _ascii(result.get("machine_type", "-"))],
        ["Timestamp (UTC)", _ascii(result.get("created_at", "-"))],
        ["Source", _ascii(source_line or "-")],
        ["Shaft speed", f"{float(result.get('rpm', 0)):.0f} rpm"],
        ["Sample rate", f"{int(result.get('sample_rate', 0))} Hz"],
        ["Duration", f"{float(result.get('duration_s', 0)):.2f} s"],
    ]
    meta_table = Table(meta, colWidths=[42 * mm, 128 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#dddddd")),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 4 * mm))

    severity = diagnosis.get("severity", "-")
    health = float(diagnosis.get("health_score", 0.0))
    summary = Table(
        [
            [
                _p(f"Health score: {health:.1f} / 100", body),
                _p(f"Severity: {severity}", body),
            ],
            [
                _p(
                    f"Top fault: {diagnosis.get('top_label', diagnosis.get('top_fault', '-'))}",
                    body,
                ),
                _p(
                    f"Confidence: {float(diagnosis.get('confidence', 0.0)) * 100:.1f}%  |  "
                    f"Anomaly score: {float(diagnosis.get('anomaly_score', 0.0)):.2f}",
                    body,
                ),
            ],
        ],
        colWidths=[85 * mm, 85 * mm],
    )
    summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f6f8")),
                ("BOX", (0, 0), (-1, -1), 0.8, _SEVERITY_COLORS.get(severity, colors.grey)),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary)

    if diagnosis.get("note"):
        story.append(_p("Triage note", heading))
        story.append(_p(diagnosis["note"], body))

    story.append(_p("Fault probabilities", heading))
    probabilities = diagnosis.get("probabilities", {})
    prob_rows = [["Fault class", "Probability"]]
    for fault, prob in sorted(probabilities.items(), key=lambda kv: -kv[1]):
        prob_rows.append([_ascii(fault), f"{float(prob) * 100:.2f}%"])
    prob_table = Table(prob_rows, colWidths=[85 * mm, 85 * mm])
    prob_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf2")),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(prob_table)

    story.append(_p("DSP metrics", heading))
    bands = features.get("band_energy_ratios", {})
    harm = features.get("harmonic_ratios", {})
    peaks = features.get("dominant_peaks", [])
    peak_text = ", ".join(
        f"{float(p.get('frequency_hz', 0)):.1f} Hz ({float(p.get('magnitude', 0)):.3f})"
        for p in peaks[:5]
    ) or "-"
    metric_rows = [
        ["Metric", "Value"],
        ["RMS", f"{float(features.get('rms', 0)):.4f}"],
        ["Peak-to-peak", f"{float(features.get('peak_to_peak', 0)):.4f}"],
        ["Crest factor", f"{float(features.get('crest_factor', 0)):.3f}"],
        ["Kurtosis", f"{float(features.get('kurtosis', 0)):.3f}"],
        ["Skewness", f"{float(features.get('skewness', 0)):.3f}"],
        ["Spectral centroid", f"{float(features.get('spectral_centroid_hz', 0)):.1f} Hz"],
        [
            "Band energy (low/mid/high)",
            f"{float(bands.get('low', 0)) * 100:.1f}% / "
            f"{float(bands.get('mid', 0)) * 100:.1f}% / "
            f"{float(bands.get('high', 0)) * 100:.1f}%",
        ],
        [
            "Harmonic energy (1X/2X/3X/bearing band)",
            f"{float(harm.get('one_x', 0)) * 100:.1f}% / "
            f"{float(harm.get('two_x', 0)) * 100:.1f}% / "
            f"{float(harm.get('three_x', 0)) * 100:.1f}% / "
            f"{float(harm.get('bearing_band', 0)) * 100:.1f}%",
        ],
        ["Dominant peaks", peak_text],
    ]
    metric_table = Table(metric_rows, colWidths=[70 * mm, 100 * mm])
    metric_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf2")),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(metric_table)

    story.append(_p("Reasoning", heading))
    for line in diagnosis.get("reasoning", []):
        story.append(Paragraph(escape(_ascii(line)), bullet, bulletText="-"))

    story.append(_p("Inspection checklist", heading))
    checklist = diagnosis.get("checklist", {})
    for key, label in (
        ("immediate", "Immediate"),
        ("scheduled", "Scheduled"),
        ("safety", "Safety"),
    ):
        items = checklist.get(key, [])
        if not items:
            continue
        story.append(_p(label, ParagraphStyle("VibeSub", parent=body, fontName="Helvetica-Bold")))
        for item in items:
            story.append(Paragraph(escape(_ascii(item)), bullet, bulletText="-"))

    waveform = plots.get("waveform", {})
    if waveform.get("t") and waveform.get("y"):
        story.append(_p("Waveform (time vs amplitude)", heading))
        story.append(
            _line_chart(
                [_downsample(waveform["t"], waveform["y"])],
                [colors.HexColor("#1565c0")],
            )
        )
    fft = plots.get("fft", {})
    if fft.get("frequency_hz") and fft.get("magnitude_db"):
        story.append(_p("FFT magnitude (dB) vs healthy baseline (grey)", heading))
        series = [_downsample(fft["frequency_hz"], fft["magnitude_db"])]
        chart_colors = [colors.HexColor("#c62828")]
        if fft.get("baseline_magnitude_db"):
            series.append(
                _downsample(fft["frequency_hz"], fft["baseline_magnitude_db"])
            )
            chart_colors.append(colors.HexColor("#9e9e9e"))
        story.append(_line_chart(series, chart_colors))

    story.append(Spacer(1, 6 * mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#bbbbbb")))
    story.append(_p(_DISCLAIMER, small))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=18 * mm,
        title=f"VibeTriage report - {result.get('machine_id', '')}",
        author="VibeTriage",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
