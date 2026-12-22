# -*- coding: utf-8 -*-
"""Mise en page + rendu SVG/PDF d'une grille d'accords (A4, multi-pages).

Gabarit calque sur les modeles Inkscape de l'utilisateur :
  page 210 x 297 mm, cases 45.466 x 24.4168 mm, 4 colonnes.
Le PDF est ecrit a la main (multi-pages, aucune dependance externe).
"""
from dataclasses import dataclass, field
import html

PAGE_W, PAGE_H = 210.0, 297.0
CELL_W, CELL_H = 45.466, 24.4168
COLS = 4
X0, Y0 = 11.86, 38.0
MARGIN_BOT = 14.0
ROWS_PER_PAGE = int((PAGE_H - MARGIN_BOT - Y0) // CELL_H)   # 10


@dataclass
class Bar:
    number: int = 0
    chords: list = field(default_factory=list)   # ex ["Bm"], ["D", "A"]
    beats: float = 4.0
    repeats: int = 1
    start: float = 0.0

    note: str = ""

    @property
    def label(self):
        return "  ".join(self.chords) if self.chords else ""


def build_bars(chords, times, beat_times, *, beats_per_bar=4,
               energy=None, energy_times=None, min_chord_frac=0.25):
    """chords: liste de noms (1 par frame/beat), times: temps associes.

    Quantifie sur la grille de temps, regroupe par mesure, detecte les
    repeats et les doubles accords par mesure.
    """
    chords = [c for c in chords]
    times = list(times)
    n = min(len(chords), len(times))
    chords, times = chords[:n], times[:n]
    beat_times = [float(b) for b in beat_times] if beat_times is not None else []

    if not chords:
        return []

    # --- 1. seq par beat : pour chaque beat, accord dominant sur sa duree ---
    if len(beat_times) >= 2:
        edges = beat_times + [times[-1] + 1.0]
    else:
        dur = (times[-1] - times[0] + 1e-6) / max(1, n)
        edges = [times[0] + i * dur for i in range(n + 1)]

    beat_seq = []
    for i in range(len(edges) - 1):
        t0, t1 = edges[i], edges[i + 1]
        if t1 <= times[0] or t0 > times[-1]:
            continue
        votes = {}
        for c, t in zip(chords, times):
            if t0 <= t < t1 and c:
                votes[c] = votes.get(c, 0.0) + 1
        if not votes:
            beat_seq.append(None)
            continue
        # pondere par la duree reelle de presence
        best = max(sorted(votes), key=lambda c: votes[c])
        beat_seq.append((best, votes.get(best, 0), sum(votes.values())))

    if not beat_seq:
        return []

    # --- 2. regroupement par mesure ---
    bars, i = [], 0
    while i < len(beat_seq):
        chunk = beat_seq[i:i + beats_per_bar]
        i += beats_per_bar
        counts, order = {}, []
        for item in chunk:
            if item is None:
                continue
            c = item[0]
            if c not in counts:
                counts[c] = 0.0
                order.append(c)
            counts[c] += 1
        if not counts:
            continue
        total = sum(counts.values())
        dominant = max(counts, key=lambda c: counts[c])
        second = None
        for c in order:
            if c != dominant and counts[c] / total >= 0.30:
                second = c
                break
        # ordre chronologique si 2 accords dans la mesure
        pair = [dominant] if second is None else None
        if second is not None:
            first_idx = next(k for k, it in enumerate(chunk) if it and it[0] == dominant)
            sec_idx = next(k for k, it in enumerate(chunk) if it and it[0] == second)
            pair = [dominant, second] if sec_idx > first_idx else [second, dominant]
        bars.append(Bar(number=len(bars) + 1, chords=pair,
                        beats=len(chunk), start=float(edges[i - len(chunk)])
                        if i - len(chunk) < len(edges) else 0.0))

    # --- 3. repeats ---
    out, prev = [], None
    for b in bars:
        if prev is not None and b.chords == prev.chords and b.beats == prev.beats:
            prev.repeats += 1
            continue
        out.append(b)
        prev = b
    return out


def bars_to_text(bars, cols=COLS):
    lines = []
    row = []
    for b in bars:
        txt = b.label
        if b.repeats > 1:
            txt += "  (x%d)" % b.repeats
        row.append(txt.ljust(14))
        if len(row) == cols:
            lines.append("".join(row))
            row = []
    if row:
        lines.append("".join(row))
    return "\n".join(lines)


def _cells(bars, cols=COLS):
    """[(page, row, col, bar)] avec pagination automatique."""
    out = []
    for idx, b in enumerate(bars):
        page, k = divmod(idx, cols * ROWS_PER_PAGE)
        r, c = divmod(k, cols)
        out.append((page, r, c, b))
    return out


def n_pages(bars, cols=COLS):
    return max(1, (len(bars) + cols * ROWS_PER_PAGE - 1) // (cols * ROWS_PER_PAGE))


def _text_w(s, size, factor=0.60):
    """Largeur approximee d'une chaine (Verdana ~0.60 em, Helvetica ~0.50 em)."""
    return len(s) * size * factor


def _header_lines(title, artist, key_info, bpm, npages, page, factor=0.60):
    """En-tete sur 2 lignes maximum, pour laisser la grille intacte.

    Ligne 1 : TITRE (gras) et, si la place le permet, le NOM DU GROUPE a sa droite.
    Ligne 2 : Tonalite - BPM (le groupe y est reporte si le titre est trop long).

    Retourne [[(texte, taille, gras), ...], ...] : une liste de lignes, chacune
    contenant une ou plusieurs suites de caracteres ("runs") a dessiner a la suite.
    """
    sub = (key_info or {}).get("name", "") or ""
    if sub:
        sub += " - "
    sub += "%.0f BPM" % float(bpm)
    if npages > 1:
        sub += "   (page %d/%d)" % (page + 1, npages)

    title = (title or "").strip()
    artist = (artist or "").strip()
    avail = PAGE_W - X0 - 6.0

    size = 18.0
    if title:
        w = _text_w(title, size, factor)
        if w > avail:
            size = max(11.0, size * avail / max(1.0, w))

    line1 = []
    if title:
        line1.append((title, size, True))
    if artist:
        used = _text_w(title, size, factor) + (5.0 if title else 0.0)
        if used + _text_w(artist, 12.0, factor) <= avail:
            if title:
                line1.append((artist, 12.0, False))
            else:
                line1.append((artist, 16.0, True))
        else:
            sub = (artist + "  -  " + sub) if sub else artist
    if not line1:
        return [[(sub, 10.0, False)]]
    return [line1, [(sub, 10.0, False)]]


def _footer_note(bars, note=""):
    """Note de bas de page (ex. « boucle de 4 accords - 92 mesures »)."""
    parts = [note] if note else []
    for b in bars:
        n = getattr(b, "note", "") or ""
        if n and n not in parts:
            parts.append(n)
    return "    ".join(parts)

# ------------------------------------------------------------------ SVG
def render_svg(bars, title, key_info, bpm, path, cols=COLS, note="",
               artist=None, chords=None):
    pages = []
    npages = n_pages(bars, cols)
    for p in range(npages):
        sub = bars[p * cols * ROWS_PER_PAGE:(p + 1) * cols * ROWS_PER_PAGE]
        pages.append(_svg_page(sub, title, key_info, bpm, p, npages, cols, note,
                               artist=artist))
    body = "\n".join(
        '<g id="page%d">%s</g>' % (i + 1, pg) for i, pg in enumerate(pages))
    svg = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" '
        'viewBox="0 0 210 297" version="1.1">\n'
        '<rect width="210" height="297" fill="#ffffff"/>\n%s\n</svg>\n' % body)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return path


def _svg_page(bars, title, key_info, bpm, page, npages, cols, note, artist=None):
    o = []
    y = 22.0
    for line in _header_lines(title, artist, key_info, bpm, npages, page,
                              factor=0.60):
        x = X0
        for txt, size, bold in line:
            o.append('<text x="%.3f" y="%.3f" font-family="Verdana" '
                     'font-size="%.2f" font-weight="%s" fill="#000">%s</text>'
                     % (x, y, size, 'bold' if bold else 'normal',
                        html.escape(txt)))
            x += _text_w(txt, size, 0.60) + 5.0
        y += 9.5
    for idx, b in enumerate(bars):
        r, c = divmod(idx, cols)
        x = X0 + c * CELL_W
        y = Y0 + r * CELL_H
        o.append('<path d="m %.3f,%.3f h %.3f v %.3f H %.3f Z" fill="none" '
                 'stroke="#231f20" stroke-width="0.264583"/>' % (x, y, CELL_W, CELL_H, x))
        if not b.label:
            continue
        size = 12.0 if len(b.label) > 5 else (15.0 if len(b.label) > 3 else 19.0)
        o.append('<text x="%.3f" y="%.3f" font-family="Verdana" font-size="%.2f" '
                 'fill="#000">%s</text>' % (x + 4, y + 16, size, html.escape(b.label)))
        if b.repeats > 1:
            o.append('<text x="%.3f" y="%.3f" font-family="Verdana" font-size="7" '
                     'fill="#000">x%d</text>' % (x + CELL_W - 10, y + 22, b.repeats))

    foot = _footer_note(bars)
    if foot:
        o.append('<text x="%.3f" y="%.3f" font-family="Verdana" font-size="9" '
                 'fill="#333">%s</text>'
                 % (X0, Y0 + len(bars) / float(cols) * CELL_H + 8.0,
                    html.escape(foot)))
    return "\n".join(o)


# ------------------------------------------------------------------ PDF
_ACC = {0x266F: 'f', 0x266D: 'b', 0x2013: '-', 0x2014: '-', 0x2026: '...',
        0x00B7: '-', 0x2022: '-', 0x2192: '->',
        0x00E9: 'e', 0x00E8: 'e', 0x00EA: 'e', 0x00EB: 'e', 0x00E0: 'a',
        0x00F9: 'u', 0x00FB: 'u', 0x00F4: 'o', 0x00EE: 'i', 0x00EF: 'i',
        0x00F2: 'o', 0x00F9: 'u', 0x2019: "'", 0x00B0: 'o'}


def _pdf_text(s):
    return ''.join(_ACC.get(ord(ch), '-' if ord(ch) > 127 else ch) for ch in s)


def _esc(s):
    return s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')


def _page_content(bars, title, key_info, bpm, page, npages, cols, note, artist=None):
    sx = 72.0 / 25.4
    c = []
    y = PAGE_H - 22.0
    for line in _header_lines(title, artist, key_info, bpm, npages, page,
                              factor=0.50):
        x = X0
        for txt, size, bold in line:
            c.append('BT /%s %.2f Tf %.3f %.3f Td (%s) Tj ET' %
                     ('F2' if bold else 'F1', size * sx, x * sx, y,
                      _esc(_pdf_text(txt))))
            x += _text_w(txt, size, 0.50) + 5.0
        y -= 9.5
    for idx, b in enumerate(bars):
        r, col = divmod(idx, cols)
        x = X0 + col * CELL_W
        y = Y0 + r * CELL_H
        c.append('0.3 w %.3f %.3f %.3f %.3f re S' %
                 (x * sx, (PAGE_H - y - CELL_H) * sx, CELL_W * sx, CELL_H * sx))
        if not b.label:
            continue
        size = 12.0 if len(b.label) > 5 else (15.0 if len(b.label) > 3 else 19.0)
        c.append('BT /F1 %.2f Tf %.3f %.3f Td (%s) Tj ET' %
                 (size * sx, (x + 4) * sx, (PAGE_H - (y + 16)) * sx,
                  _esc(_pdf_text(b.label))))
        if b.repeats > 1:
            c.append('BT /F1 %.2f Tf %.3f %.3f Td (x%d) Tj ET' %
                     (7 * sx, (x + CELL_W - 10) * sx, (PAGE_H - (y + 22)) * sx,
                      b.repeats))

    foot = _footer_note(bars)
    if foot:
        c.append('BT /F1 %.2f Tf %.3f %.3f Td (%s) Tj ET' %
                 (9 * sx, X0 * sx,
                  (PAGE_H - (Y0 + len(bars) / float(cols) * CELL_H + 8.0)) * sx,
                  _esc(_pdf_text(foot))))
    return "\n".join(c).encode('latin-1', 'replace')


def render_pdf(bars, title, key_info, bpm, path, cols=COLS, note="",
               artist=None, chords=None):
    """PDF A4 multi-pages ecrit a la main (aucune dependance)."""
    sx = 72.0 / 25.4
    pages = []
    npages = n_pages(bars, cols)
    for p in range(npages):
        sub = bars[p * cols * ROWS_PER_PAGE:(p + 1) * cols * ROWS_PER_PAGE]
        pages.append(_page_content(sub, title, key_info, bpm, p, npages, cols, note,
                                   artist=artist))

    # 1 catalog, 2 pages, 3 police, 4 police grasse, puis (page, contenu) x N
    total = 4 + 2 * npages
    objs = [''] * total
    objs[0] = '<< /Type /Catalog /Pages 2 0 R >>'
    objs[2] = ('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica '
               '/Encoding /WinAnsiEncoding >>')
    objs[3] = ('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold '
               '/Encoding /WinAnsiEncoding >>')
    kids = []
    for i in range(npages):
        page_obj = 5 + 2 * i      # numero 1-based de l'objet Page
        cont_obj = page_obj + 1
        kids.append('%d 0 R' % page_obj)
        objs[page_obj - 1] = ('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] '
                              '/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> '
                              '/Contents %d 0 R >>'
                              % (PAGE_W * sx, PAGE_H * sx, cont_obj))
        objs[cont_obj - 1] = 'STREAM:%d' % i
    objs[1] = '<< /Type /Pages /Kids [%s] /Count %d >>' % (' '.join(kids), npages)

    out = bytearray(b'%PDF-1.4\n')
    offsets = []
    for i in range(total):
        offsets.append(len(out))
        out += ('%d 0 obj\n' % (i + 1)).encode()
        body = objs[i] if i < len(objs) else ''
        if body.startswith('STREAM:'):
            stream = pages[int(body.split(':')[1])]
            out += ('<< /Length %d >>\nstream\n' % len(stream)).encode()
            out += stream + b'\nendstream'
        else:
            out += body.encode('latin-1', 'replace')
        out += b'\nendobj\n'
    xref = len(out)
    out += ('xref\n0 %d\n' % (total + 1)).encode()
    out += b'0000000000 65535 f \n'
    for off in offsets:
        out += ('%010d 00000 n \n' % off).encode()
    out += ('trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n'
            % (total + 1, xref)).encode()
    with open(path, 'wb') as fh:
        fh.write(bytes(out))
    return path
