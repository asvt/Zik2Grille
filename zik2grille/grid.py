"""Construction de la grille (mesures, répétitions xN) et rendu PDF / SVG / texte.

Le rendu PDF reprend le format de la grille fournie en exemple (Meredith Brooks -
Bitch) : titre, tonalité, tempo, puis une grille de cases (4 par ligne) contenant
les accords de chaque mesure, avec les répétitions « x2 » etc.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Bar:
    chords: list = field(default_factory=list)   # ex: ["A", "E", "F#m"]
    repeats: int = 1
    number: int = 0


def _dt(t, times):
    idx = int(np.searchsorted(times, t))
    return float(times[idx + 1] - times[idx]) if idx + 1 < len(times) else 0.1


def _build_bars_raw(chords, times, beat_times, beats_per_bar, min_chord_frac):
    t0, t1 = float(beat_times[0]), float(beat_times[-1])
    bar_len = (t1 - t0) / max(1, len(beat_times) - 1) * beats_per_bar
    n_bars = int((t1 - t0) // bar_len) + 1

    bars = []
    for b in range(n_bars):
        start, end = t0 + b * bar_len, t0 + (b + 1) * bar_len
        seq, cur, cur_len = [], None, 0.0
        for c, t in zip(chords, times):
            if start <= t < end:
                if c == cur:
                    cur_len += _dt(t, times)
                else:
                    if cur is not None:
                        seq.append((cur, cur_len))
                    cur, cur_len = c, _dt(t, times)
        if cur is not None:
            seq.append((cur, cur_len))
        if not seq:
            bars.append(Bar())
            continue
        total = sum(d for _, d in seq) or 1.0
        kept = [c for c, d in seq if d / total >= min_chord_frac]
        bars.append(Bar(chords=kept or [seq[0][0]]))
    return bars, bar_len


def trim_silence(bars, times, energy, threshold_ratio=0.15):
    """ retire les mesures d'intro/outro quasi silencieuses (RMS médian faible)."""
    if energy is None:
        return bars
    ref = float(np.median(energy))
    if ref <= 0:
        return bars
    thr = ref * threshold_ratio

    def bar_rms(bar_index_time_start):
        pass

    # énergie par mesure via les frames
    def median_energy(start, end):
        m = (times >= start) & (times < end)
        return float(np.median(energy[m])) if m.any() else 0.0

    t_start = 0.0
    # on repart de t0 : rebuild des bornes
    return bars  # remplacé par trim_silence2 ci-dessous (version complète)


def trim_silence2(bars, bar_len, t0, energy, times, threshold_ratio=0.15):
    if energy is None:
        return bars
    energy = np.asarray(energy, dtype=float)
    times = np.asarray(times, dtype=float)
    ref = float(np.median(energy))
    if ref <= 0:
        return bars
    thr = ref * threshold_ratio

    def med(i):
        s, e = t0 + i * bar_len, t0 + (i + 1) * bar_len
        m = (times >= s) & (times < e)
        return float(np.median(energy[m])) if m.any() else 0.0

    i, j = 0, len(bars) - 1
    while i < len(bars) and med(i) < thr:
        i += 1
    while j > i and med(j) < thr:
        j -= 1
    return bars[i:j + 1]


def build_bars(chords, times, beat_times, beats_per_bar=4,
               energy=None, energy_times=None, min_chord_frac=0.25):
    """Regroupe les accords en mesures alignées sur le tempo, gère intro/outro
    silencieuses et compresse les mesures répétées (x2, x3...)."""
    if len(beat_times) < 2:
        raise ValueError("Beat tracking échoué (aucun tempo détecté).")
    t0 = float(beat_times[0])
    bars, bar_len = _build_bars_raw(chords, times, beat_times, beats_per_bar, min_chord_frac)
    if energy_times is None:
        energy_times = times
    bars = trim_silence2(bars, bar_len, t0, energy, energy_times)
    bars = _compress_repeats(bars)
    for k, bar in enumerate(bars, 1):
        bar.number = k
    return bars


def _compress_repeats(bars):
    out = []
    for bar in bars:
        if out and bar.chords and bar.chords == out[-1].chords:
            out[-1].repeats += 1
        else:
            out.append(Bar(chords=list(bar.chords), number=bar.number))
    return out


def bars_to_text(bars) -> str:
    lines = []
    for bar in bars:
        s = "  ".join(bar.chords) if bar.chords else "·"
        if bar.repeats > 1:
            s += f"  (x{bar.repeats})"
        lines.append(s)
    return "\n".join(lines)


# ------------------------------------------------------------------ rendu PDF
def render_pdf(bars, title, key_info, bpm, out_path, cols=4):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    page_w, page_h = A4
    c = canvas.Canvas(out_path, pagesize=A4)
    margin = 12 * mm
    box_w = (page_w - 2 * margin - (cols - 1) * 4 * mm) / cols
    box_h = 24 * mm

    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(page_w / 2, page_h - margin - 8 * mm, title)
    c.setFont("Helvetica", 11)
    sub = f"Tonalité : {key_info['name']}  ({key_info['camelot']} Camelot)   ·   {bpm:.0f} BPM"
    c.drawCentredString(page_w / 2, page_h - margin - 15 * mm, sub)

    y = page_h - margin - 25 * mm
    for i, bar in enumerate(bars):
        col = i % cols
        x = margin + col * (box_w + 4 * mm)
        if y < margin + box_h:
            c.showPage()
            y = page_h - margin - box_h
        c.rect(x, y, box_w, box_h)
        text = "  ".join(bar.chords) if bar.chords else ""
        c.setFont("Helvetica-Bold", 14 if len(bar.chords) <= 3 else 11)
        if text:
            c.drawCentredString(x + box_w / 2, y + box_h / 2 - 4, text)
        if bar.repeats > 1:
            c.setFont("Helvetica-Bold", 10)
            c.drawRightString(x + box_w - 2 * mm, y + box_h - 5 * mm, f"x{bar.repeats}")
        c.setFont("Helvetica", 7)
        c.drawString(x + 1.5 * mm, y + 1.5 * mm, str(bar.number))
        y -= box_h + 4 * mm

    c.showPage()
    c.save()


# ------------------------------------------------------------------ rendu SVG
def render_svg(bars, title, key_info, bpm, out_path, cols=4,
               box_w=45.5, box_h=24.4, gap=0.5):
    """SVG au format A4 (210x297 mm), réutilisable dans Inkscape."""
    margin = 11.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
        f'viewBox="0 0 210 297" version="1.1">',
        '<rect width="210" height="297" fill="#ffffff"/>',
        f'<text x="105" y="18" font-family="Arial" font-size="7" '
        f'text-anchor="middle" font-weight="bold">{_esc(title)}</text>',
        f'<text x="105" y="24" font-family="Arial" font-size="3.5" '
        f'text-anchor="middle">Tonalité : {_esc(key_info["name"])} '
        f'({_esc(key_info["camelot"])}) — {bpm:.0f} BPM</text>',
    ]
    y0 = 30.0
    for i, bar in enumerate(bars):
        col, row = i % cols, i // cols
        x = margin + col * (box_w + gap)
        y = y0 + row * (box_h + gap)
        if y + box_h > 290:
            break
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{box_w}" height="{box_h}" '
            f'fill="none" stroke="#231f20" stroke-width="0.26"/>'
        )
        text = "  ".join(bar.chords)
        if text:
            parts.append(
                f'<text x="{x + box_w/2:.2f}" y="{y + box_h/2 + 1.5:.2f}" '
                f'font-family="Arial" font-size="{5 if len(bar.chords)<=3 else 4}" '
                f'text-anchor="middle" font-weight="bold">{_esc(text)}</text>'
            )
        if bar.repeats > 1:
            parts.append(
                f'<text x="{x + box_w - 1.5:.2f}" y="{y + 4:.2f}" '
                f'font-family="Arial" font-size="3.2" text-anchor="end" '
                f'font-weight="bold">x{bar.repeats}</text>'
            )
        parts.append(
            f'<text x="{x + 1.2:.2f}" y="{y + box_h - 1.2:.2f}" '
            f'font-family="Arial" font-size="2.2">{bar.number}</text>'
        )
    parts.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
