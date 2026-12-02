"""Visual building blocks for the language-identification app.

Everything here returns an HTML/SVG string (or a PIL image) and has no model code,
so it can be tested on its own. Colours that must work in light and dark themes use
`currentColor` or translucent greys.
"""
from __future__ import annotations

import html
import math

import numpy as np


def H(s: str) -> str:
    """Collapse whitespace so Markdown never reads indented HTML as a code block."""
    return " ".join(s.split())


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ------------------------------------------------------------------ header pieces
EQ_BARS = "".join(
    f'<span style="--h:{int(20 + 62 * abs(math.sin(i * 0.9 + 0.4)) * (0.55 + 0.45 * math.sin(i * 0.37 + 1)) ** 2)}px;'
    f'--d:-{i * 0.13:.2f}s"></span>' for i in range(30))


def stat_tiles_html(tiles: list) -> str:
    """tiles: list of (big text, small label)."""
    inner = "".join(f'<div class="tile"><b>{html.escape(a)}</b><span>{html.escape(b)}</span></div>' for a, b in tiles)
    return H(f'<div class="tiles">{inner}</div>')


def stepper_html(stage: int) -> str:
    """Four-step tracker. stage 1..4 is the current step; 5 means everything is done."""
    labels = ["Give speech", "Your recording", "Result", "In English"]
    parts = []
    for n, label in enumerate(labels, start=1):
        state = "done" if n < stage else "current" if n == stage else "todo"
        mark = "✓" if state == "done" else str(n)
        parts.append(f'<div class="step {state}"><i>{mark}</i><span>{label}</span></div>')
        if n < len(labels):
            parts.append(f'<div class="step-line {"done" if n < stage else ""}"></div>')
    return H(f'<div class="steps" role="list" aria-label="Progress">{"".join(parts)}</div>')


def script_strip_html(native: list, english: list, colors: list, active: set) -> str:
    """The five scripts as pills. Identified language(s) light up, the rest fade."""
    pills = "".join(
        f'<div class="sp {"on" if i in active else ""}" style="--c:{colors[i]}">{native[i]}<small>{english[i]}</small></div>'
        for i in range(len(native)))
    return H(f'<div class="sstrip">{pills}</div>')


def empty_state_html(native: list, english: list, colors: list) -> str:
    bars = "".join(f'<rect x="{i * 9}" y="{30 - h / 2:.1f}" width="5" height="{h}" rx="2.5"/>'
                   for i, h in enumerate([8, 14, 24, 36, 18, 44, 30, 12, 40, 22, 48, 28, 10, 34, 20, 8, 26, 14]))
    svg = (f'<svg viewBox="0 0 160 60" width="190" height="72" fill="#5B6CFF" opacity=".75" aria-hidden="true">{bars}</svg>')
    return H(f'<div class="empty">{svg}<p><b>Record or upload speech to begin.</b><br>'
             f'Three seconds or more of one language works best.</p>'
             f'{script_strip_html(native, english, colors, set())}</div>')


# ------------------------------------------------------------------ result visuals
def ring_svg(value: float, color: str, label: str = "confidence") -> str:
    """Circular confidence gauge that draws itself once."""
    r = 52
    c = 2 * math.pi * r
    value = max(0.0, min(1.0, float(value)))
    return H(f'''<svg class="ring" viewBox="0 0 140 140" width="132" height="132" role="img"
        aria-label="{value * 100:.0f} percent {label}">
      <circle cx="70" cy="70" r="{r}" fill="none" stroke="rgba(120,130,170,.25)" stroke-width="12"/>
      <circle class="ring-fg" cx="70" cy="70" r="{r}" fill="none" stroke="{color}" stroke-width="12"
        stroke-linecap="round" stroke-dasharray="{c:.1f}" stroke-dashoffset="{c * (1 - value):.1f}"
        transform="rotate(-90 70 70)" style="--c:{c:.1f}"/>
      <text x="70" y="75" text-anchor="middle" font-size="30" font-weight="800" fill="currentColor">{value * 100:.0f}%</text>
      <text x="70" y="96" text-anchor="middle" font-size="11" fill="currentColor" opacity=".65">{label}</text>
    </svg>''')


def radar_svg(probs, native: list, english: list, colors: list, active: set) -> str:
    """Five-corner 'fingerprint' of the probabilities, one corner per language."""
    n = len(native)
    cx, cy, R = 160, 148, 92

    def pt(i, frac):
        a = math.radians(-90 + i * 360 / n)
        return cx + R * frac * math.cos(a), cy + R * frac * math.sin(a)

    grid = ""
    for f in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, f) for i in range(n)))
        grid += f'<polygon points="{pts}" fill="none" stroke="rgba(120,130,170,.28)" stroke-width="1"/>'
    for i in range(n):
        x, y = pt(i, 1)
        grid += f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="rgba(120,130,170,.22)"/>'

    top = int(np.argmax(probs))
    main = colors[top]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, max(float(probs[i]), 0.015)) for i in range(n)))
    shape = (f'<polygon points="{poly}" fill="{_rgba(main, .28)}" stroke="{main}" stroke-width="2.5" stroke-linejoin="round"/>')

    marks = labels = ""
    for i in range(n):
        x, y = pt(i, max(float(probs[i]), 0.015))
        marks += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 if i in active else 4}" fill="{colors[i]}" stroke="#fff" stroke-width="1.5"/>'
        lx, ly = pt(i, 1.27)
        cos = math.cos(math.radians(-90 + i * 360 / n))
        anchor = "start" if cos > 0.3 else "end" if cos < -0.3 else "middle"
        weight, op = ("800", "1") if i in active else ("600", ".6")
        labels += (f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="16" font-weight="{weight}" '
                   f'fill="{colors[i]}" opacity="{op}">{native[i]}</text>'
                   f'<text x="{lx:.1f}" y="{ly + 14:.1f}" text-anchor="{anchor}" font-size="11" fill="currentColor" '
                   f'opacity="{.8 if i in active else .5}">{english[i]} {float(probs[i]) * 100:.0f}%</text>')
    return H(f'<svg viewBox="-45 0 410 292" width="100%" style="max-width:400px;display:block;margin:auto" role="img" '
             f'aria-label="Probability of each language">{grid}{shape}{marks}{labels}</svg>')


def window_strip_html(windows: list, probs, native: list, english: list, colors: list) -> str:
    """One block per analysed window, coloured by the language it sounds like."""
    segs = ""
    for (a, b), p in zip(windows, probs):
        k = int(np.argmax(p))
        op = 0.35 + 0.65 * float(p[k])
        segs += (f'<div class="wseg" style="background:{colors[k]};opacity:{op:.2f}" '
                 f'title="{a:.1f}s to {b:.1f}s: {english[k]} {float(p[k]) * 100:.0f}%"></div>')
    end = windows[-1][1] if windows else 0
    legend = "".join(f'<span><i style="background:{colors[i]}"></i>{english[i]}</span>' for i in range(len(native)))
    return H(f'<div class="wstrip">{segs}</div><div class="wlegend"><span>0 s</span><span>{end:.1f} s</span></div>'
             f'<div class="dots">{legend}</div>')


# ------------------------------------------------------------------ spectrogram
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COLORS = np.array([[14, 19, 48], [43, 58, 154], [122, 79, 214], [224, 88, 154], [255, 217, 160]], dtype=np.float32)


def _mel_filterbank(n_fft: int, sr: int, n_mels: int, fmax: float = 8000.0) -> np.ndarray:
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(50), hz2mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


def spectrogram_image(x: np.ndarray, sr: int = 16000, n_mels: int = 64, size=(900, 190)):
    """Mel spectrogram as a PIL image. Time runs left to right, low pitch at the bottom."""
    from PIL import Image
    x = np.asarray(x, dtype=np.float32)
    frame, n_fft = 400, 512
    hop = max(160, len(x) // 1200)
    if len(x) < frame + hop:
        x = np.pad(x, (0, frame + hop - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop] * np.hanning(frame).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel = 10 * np.log10(power @ _mel_filterbank(n_fft, sr, n_mels).T + 1e-10)
    lo, hi = np.percentile(mel, 5), np.percentile(mel, 99.5)
    z = np.clip((mel - lo) / max(hi - lo, 1e-6), 0, 1).T[::-1]              # (mels, time), low pitch at bottom
    rgb = np.stack([np.interp(z, _STOPS, _COLORS[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb).resize(size, Image.BILINEAR)
