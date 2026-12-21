# -*- coding: utf-8 -*-
"""Zik2Grille v2 : grille d'accords (SVG + PDF natif) avec recognition amelioree.

Usage:
    python -m zik2grille.grille_v2 morceau.mp3 -o grille.pdf
    python -m zik2grille.grille_v2 https://youtu.be/XXXX -o grille.pdf --bars 4
    python -m zik2grille.grille_v2 morceau.mp3 --sections "Intro:0-8,Couplet:8-16" --riffs "Refrain|Bm G D A"
"""
from __future__ import annotations
import argparse, math, os, re, sys, tempfile
import numpy as np

NOTES_SHARP = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
NOTES_FLAT  = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
FLAT_KEYS = {"F","Bb","Eb","Ab","Db","Gb","Cb","Dm","Gm","Cm","Gm","Am","Dm","Em","Bbm","Ebm","Abm","Cm","Fm"}

def _flat_key(key: str) -> bool:
    root = key[:-1] if key[-1] in "mM" else key
    return root in ("F","Bb","Eb","Ab","Db","Gb","Dm","Gm","Cm","Am","Em")

# ---------------------------------------------------------------------------
# 1. Modele de mise en page (commun au SVG et au PDF : meme sortie garantie)
# ---------------------------------------------------------------------------
PT = 72.0 / 25.4  # mm -> points

class Doc:
    """Petit canevas vectoriel : rectangles + texte, exporte en SVG et PDF natif."""
    def __init__(self, w_mm=210.0, h_mm=297.0):
        self.w, self.h = w_mm, h_mm
        self.items = []          # ("rect", x,y,w,h,lw) | ("text", x,y,s,size,bold)
    def rect(self, x, y, w, h, lw=0.26):
        self.items.append(("rect", x, y, w, h, lw))
    def text(self, x, y, s, size=10.0, bold=False):
        s = _sanitize(s)
        if s:
            self.items.append(("text", x, y, s, size, bold))
    # ---- SVG ----
    def save_svg(self, path):
        o = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}mm" height="{self.h}mm" '
             f'viewBox="0 0 {self.w} {self.h}">',
             f'<rect width="{self.w}" height="{self.h}" fill="white"/>']
        for it in self.items:
            if it[0] == "rect":
                _, x, y, w, h, lw = it
                o.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" '
                         f'fill="none" stroke="#000" stroke-width="{lw}"/>')
            else:
                _, x, y, s, size, bold = it
                fam = "Helvetica,Arial,sans-serif"
                fw = ' font-weight="bold"' if bold else ''
                o.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="{fam}" font-size="{size}"{fw} '
                         f'fill="#000" xml:space="preserve">{_esc_xml(s)}</text>')
        o.append("</svg>")
        open(path, "w", encoding="utf-8").write("\n".join(o))
    # ---- PDF (ecriture directe, aucune dependance) ----
    def save_pdf(self, path, title="Grille"):
        W, H = self.w * PT, self.h * PT
        content = []
        for it in self.items:
            if it[0] == "rect":
                _, x, y, w, h, lw = it
                x0, y0 = x * PT, H - (y + h) * PT
                content.append(f"{lw:.3f} w 1 J 0.05 G {x0:.2f} {y0:.2f} {w*PT:.2f} {h*PT:.2f} re S")
            else:
                _, x, y, s, size, bold = it
                yb = H - y * PT + size * 0.32      # y baseline depuis le bas
                f = "F2" if bold else "F1"
                content.append(f"BT /{f} {size:.2f} Tf 0.05 g {x*PT:.2f} {yb:.2f} Td "
                               f"({_esc_pdf(s)}) Tj ET")
        stream = "\n".join(content).encode("latin-1", "replace")
        objs = []
        objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objs.append(f"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".encode())
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.2f} {H:.2f}] "
                    f"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>".encode())
        objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, ob in enumerate(objs, start=1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + ob + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs)+1}\n".encode() + b"0000000000 65535 f \n"
        for off in offsets:
            out += f"{off:010d} 00000 n \n".encode()
        out += (f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R /Info << /Title ({_esc_pdf(title)}) >> >>\n"
                f"startxref\n{xref}\n%%EOF\n").encode()
        open(path, "wb").write(bytes(out))

TRANS = str.maketrans({"♭": "b", "♯": "#", "♮": "", "–": "-", "—": "-", "’": "'", "…": "..."})
def _sanitize(s): return s.translate(TRANS)
def _esc_xml(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def _esc_pdf(s):
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return s.encode("latin-1", "replace").decode("latin-1")


# ---------------------------------------------------------------------------
# 2. ANALYSE
# ---------------------------------------------------------------------------
import numpy as np

NOTES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
FLAT = {6:'Db',1:'Db',3:'Eb',8:'Eb',10:'Eb',1:'C#',0:'C'}
PREF = ['','m','dim','aug','sus4','7','m7','maj7','add9','6','m9','9','m6','sus2']

# qualite -> intervalles en demi-tons depuis la fondamentale
QUAL = {'':(0,4,7), 'm':(0,3,7), 'dim':(0,3,6), 'aug':(0,4,8), 'sus4':(0,5,7),
        'sus2':(0,2,7), '7':(0,4,7,10), 'm7':(0,3,7,10), 'maj7':(0,4,7,11),
        'add9':(0,4,7,2), '6':(0,4,7,9), 'm9':(0,3,7,10,2), '9':(0,4,7,10,2),
        'm6':(0,3,7,9)}

# profils de probabilite (Krumhansl-Kessler)
KK_MAJ = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KK_MIN = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])

# poids de salience des degres dans un accord (Fujishima) : 5e cordes ouvertes
W = {'':{0:1.0,4:0.7,7:0.5,2:0.25,10:0.2}, 'm':{0:1.0,3:0.7,7:0.5,3:0.7,10:0.2},
     'dim':{0:1.0,3:0.7,6:0.5}, 'aug':{0:1.0,4:0.7,8:0.5}, 'sus4':{0:1.0,5:0.7,7:0.5},
     'sus2':{0:1.0,2:0.7,7:0.5}, '7':{0:1.0,4:0.7,7:0.5,10:0.4},
     'm7':{0:1.0,3:0.7,7:0.5,10:0.4}, 'maj7':{0:1.0,4:0.7,7:0.5,11:0.35},
     'add9':{0:1.0,4:0.7,7:0.5,2:0.35}, '6':{0:1.0,4:0.7,7:0.5,9:0.35},
     'm9':{0:1.0,3:0.7,7:0.5,10:0.4,2:0.25}, '9':{0:1.0,4:0.7,7:0.5,10:0.4,2:0.35},
     'm6':{0:1.0,3:0.7,7:0.5,9:0.35}}

MINOR_QUALS = ['m','dim','m7','m9','m6']


def chord_pcs(name):
    """Renvoie (racine, ensemble de classes de hauteur) ou (None,None)."""
    s = name.strip()
    if not s:
        return None, None
    i = 1
    while i < len(s) and (s[i].isdigit() or s[i] in '#/'):
        i += 1
    root_s, qual = s[:i], s[i:]
    if root_s in ('N','n'):
        return None, None
    letters = 'CDEFGAB'
    if root_s[0] not in letters:
        return None, None
    pc = letters.index(root_s[0])
    j = 1
    while j < len(root_s):
        if root_s[j] == '#':
            pc += 1
        elif root_s[j] == 'b':
            pc -= 1
        j += 1
    # basse slashee
    bass = None
    if '/' in qual:
        qual, bs = qual.split('/', 1)
        if bs and bs[0] in letters:
            bass = letters.index(bs[0])
    iv = QUAL.get(qual)
    if iv is None:
        return None, None
    pcs = set((pc + k) % 12 for k in iv)
    if bass is not None:
        pcs.add(bass % 12)
    return pc % 12, pcs


def build_vocab(key_pc, is_minor):
    """Dictionnaire de cordes plausibles pour la tonalite donnee -> {nom: (pc,pcs,poids)}."""
    if is_minor:
        degs = [(0, ['m','dim','m7']), (2, ['dim','m7b5']), (3, ['m','m7']),
                (4, ['', 'maj7']), (5, ['', 'm', 'sus4']), (7, ['', '7', '9', 'add9', '6']),
                (8, ['', 'm7', 'm9']), (10, ['', 'maj7', 'm7', '7']),
                (7, ['']), (5, ['7'])]
        seen = {}
        for off, qs in degs:
            for q in qs:
                if q == 'm7b5':
                    continue
                nm = NOTES[(key_pc + off) % 12] + q
                if nm not in seen:
                    seen[nm] = 1.0
        # dominante du relatif majeur (V7) : tres courante dans les modes mineurs
        dom = NOTES[(key_pc + 7) % 12] + '7'
        seen.setdefault(dom, 0.8)
        rel = NOTES[(key_pc + 3) % 12]
        for q in ['', 'm', 'm7', '7']:
            seen.setdefault(rel + q, 0.55)
    else:
        degs = [(0, ['', 'maj7', '6', 'add9']), (2, ['m', 'm7']), (4, ['m', 'm7', 'dim']),
                (5, ['', '7', 'add9', 'sus4']), (7, ['', '7', '9', '13', '6']),
                (9, ['m', 'm7', 'm9']), (11, ['dim', 'm7b5', 'm7'])]
        seen = {}
        for off, qs in degs:
            for q in qs:
                if 'b5' in q:
                    continue
                nm = NOTES[(key_pc + off) % 12] + q
                if nm not in seen:
                    seen[nm] = 1.0
        sub = NOTES[(key_pc + 10) % 12]
        seen.setdefault(sub + '7', 0.7)
        seen.setdefault(sub + 'm7', 0.5)
    out = {}
    for nm, prior in seen.items():
        pc, pcs = chord_pcs(nm)
        if pc is None:
            continue
        out[nm] = (pc, pcs, prior)
    return out


def score_segment(chrom, names, weights_map):
    """Correlation centree entre le chroma du segment et chaque accord."""
    c = chrom - chrom.mean()
    if c.std() < 1e-9:
        c = np.zeros_like(c)
    c = c / (c.std() + 1e-9)
    scores = np.full(len(names), -1.0)
    for k, nm in enumerate(names):
        t = np.zeros(12)
        for iv in WEIGHTS.get(weights_map(nm), QUAL.get(weights_map(nm), (0, 4, 7))):
            t[iv] += 1.0
        t = t - t.mean()
        n = np.linalg.norm(t)
        if n > 1e-9:
            scores[k] = float((c @ (t / n)) / 12.0 * 12.0)
    return scores


def estimate_key(chrom_all):
    """Tonalite par corrélation aux profils de Krumhansl-Kessler."""
    m = chrom_all.mean(axis=1)
    m = m / (m.max() + 1e-9)
    best, bi, bm = -9, 0, False
    for off in range(12):
        r_maj = float(np.corrcoef(np.roll(KK_MAJ, off), m)[0, 1])
        r_min = float(np.corrcoef(np.roll(KK_MIN, off), m)[0, 1])
        if r_maj > best:
            best, bi, bm = r_maj, off, False
        if r_min > best:
            best, bi, bm = r_min, off, True
    return bi, bm, best


def beat_times(y, sr, bpb):
    """Temps des noeuds (librosa) avec tempo robuste."""
    import librosa
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    tempo = librosa.feature.rhythm.tempo(oenv, sr=sr, hop_length=512)[0]
    frames = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=512,
                                     trim=False)[1]
    t = librosa.frames_to_time(frames, sr=sr, hop_length=512)
    if len(t) < 4:                     # repli : tempo constant
        t = np.arange(0, librosa.get_duration(y=y, sr=sr), 60.0 / max(tempo, 40))
    return t, float(tempo)


def load_audio_mono(path, sr=22050, hpss=True, demucs=False, workdir=None):
    """Charge l'audio ; optionnellement separe la voix (demucs) et garde l'accompagnement."""
    import librosa
    y = None
    if demucs:
        try:
            import torch, demucs.separate as ds
            wd = workdir or os.path.join(tempfile.gettempdir(), 'z2g_demucs')
            out = ds.main(['-n', 'htdemucs', '--two-stems=vocals', '-o', wd,
                           '--filename', '{stem}.{ext}', path], return_paths=True)[0]
            p = os.path.join(wd, 'htdemucs', os.path.splitext(os.path.basename(path))[0], 'no_vocals.wav')
            if os.path.exists(p):
                y, _ = librosa.load(p, sr=sr, mono=True)
        except Exception:
            y = None
    if y is None:
        y, _ = librosa.load(path, sr=sr, mono=True)
    if hpss:
        try:
            import librosa
            y = librosa.effects.hpss(y)[0]        # part harmonique : on enleve la batterie
        except Exception:
            pass
    return y, sr


def analyze(path, beats_per_bar=4, demucs=False, hpss=True, transpose=0,
            min_len=2, verbose=False):
    """Analyse complete -> dict(beats, chroma, tempo, key, chords par temps)."""
    import librosa
    y, sr = load_audio_mono(path, demucs=demucs, hpss=hpss)
    t_beats, tempo = beat_times(y, sr, beats_per_bar)
    hop = 512
    chrom = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36,
                                       n_chroma=12, n_fft=8192)
    chrom = librosa.util.normalize(chrom, axis=0)
    times = librosa.frames_to_time(np.arange(chrom.shape[1]), sr=sr, hop_length=hop)

    # chroma moyen par intervalle de temps (entre deux noeuds)
    edges = np.concatenate([[0.0], t_beats, [librosa.get_duration(y=y, sr=sr)]])
    seg = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        m = (times >= a) & (times < b)
        if m.sum() == 0:
            seg.append(chrom.mean(axis=1))
        else:
            seg.append(chrom[:, m].mean(axis=1))
    seg = np.array(seg).T                      # 12 x nb_noeuds
    kpc, is_min, kr = estimate_key(seg)
    return dict(y=y, sr=sr, beats=t_beats, edges=edges, tempo=tempo, seg=seg,
                key_pc=kpc, is_minor=is_min, key_rel=kr, bpb=beats_per_bar,
                transpose=transpose, duration=float(len(y) / sr))
