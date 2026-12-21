# -*- coding: utf-8 -*-
"""Post-traitement harmonique : tonalite, boucle repetitive, nettoyage.

Trois etapes, toutes optionnelles mais actives par defaut :
  1. `key_from_chords`  : la tonalite est decidee a partir des ACCORDS
     detectes (et non du chromagramme brut, biaise par voix/basse), avec un
     bonus de "vocabulary" : les accords diatoniques gagnent, les autres
     perdent.
  2. `find_loop` / `apply_loop` : un morceau rock/pop repose souvent sur une
     progressions de 2 a 8 mesures qui tourne en boucle. On la detecte, puis
     on aligne toutes les mesures dessus. C'est le correctif le plus violent
     contre le bruit : un accord isole par 2 temps de pont ne resiste plus.
  3. `constrain_to_key` : tout accord hors tonalite est replace par son
     voisin diatonique le plus proche (et renommé avec la bonne spelling).
"""
import re
from collections import Counter

CHROMATIC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_MAP = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}

# profils de Krumhansl-Kessler
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# degres diatoniques (demi-tons depuis la fondamentale), majeur / mineur naturel
DEG_MAJ = [0, 2, 4, 5, 7, 9, 11]
DEG_MIN = [0, 2, 3, 5, 7, 8, 10]

_CHORD_RE = re.compile(r"^([A-G][#b]?)(m|maj|min|7|m7|dim|aug|sus2|sus4|add9|maj7)?([/].*)?$")


def parse(chord):
    """'F#m7' -> (6, 'm', 'm7'). Retourne (None, None, None) si illisible."""
    if not chord:
        return None, None, None
    m = _CHORD_RE.match(chord.strip())
    if not m:
        return None, None, None
    root = m.group(1)
    if len(root) == 2:
        root = root[0] + {"b": "#", "#": "#"}.get(root[1], root[1])
    pc = CHROMATIC.index(root[0] + "#") if len(root) == 1 else CHROMATIC.index(root)
    # normalisation mineure
    suf = (m.group(2) or "").lower()
    if suf in ("m", "min", "minor"):
        qual = "m"
    elif suf in ("7",):
        qual = "7"
    elif suf in ("m7", "min7"):
        qual = "m7"
    elif suf in ("maj7",):
        qual = "maj7"
    else:
        qual = ""
    return pc, qual, chord


def root_pc(chord):
    return parse(chord)[0]


def _spelling_table(tonic_pc, prefer_flat):
    """Noms de notes pour une tonalite donnee."""
    if prefer_flat:
        return {i: FLAT_MAP.get(n, n) for i, n in enumerate(CHROMATIC)}
    return {i: n for i, n in enumerate(CHROMATIC)}


def diatonic_pcs(tonic_pc, mode):
    degs = DEG_MAJ if mode == "major" else DEG_MIN
    return {(tonic_pc + d) % 12 for d in degs}


def _norm(v):
    v = [x - sum(v) / len(v) for x in v]
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else v


def _corr(a, b):
    a, b = _norm(a), _norm(b)
    return sum(x * y for x, y in zip(a, b))


def key_from_chords(chord_list, weights=None):
    """Tonalite la plus probable a partir d'une sequence d'accords.

    chord_list : liste de noms ("Bm", "G", ...), None/"" acceptes.
    weights    : meme longueur, energie/duree de chaque accord.
    Retourne dict pitch_class/mode/score/name/camelot (camelot optionnel).
    """
    hist = [0.0] * 12
    total = 0.0
    for i, ch in enumerate(chord_list):
        w = 1.0 if weights is None else float(weights[i])
        pc = root_pc(ch)
        if pc is None or w <= 0:
            continue
        # qualite : un accord majeur compte double si sa tiers est majeure
        hist[pc] += w * (1.25 if "m" not in (parse(ch)[1] or "") else 1.0)
        total += w
    if total <= 0:
        return None
    in_set = {}
    best = None
    for pc in range(12):
        for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            allowed = diatonic_pcs(pc, mode)
            vocab = sum(hist[i] for i in range(12) if i in allowed) / total
            score = _corr(hist, prof) + 0.9 * vocab
            if best is None or score > best[2]:
                best = (pc, mode, score)
            in_set[(pc, mode)] = vocab
    pc, mode, score = best
    return {"pitch_class": pc, "mode": mode, "score": score,
            "vocabulary": in_set[(pc, mode)]}


def find_loop(bars, min_period=2, max_period=16, min_reps=2.0, thresh=0.72):
    """Cherche une progression qui se repete.

    `bars` : liste d'objets avec .chords (liste de str) -> on prend le 1er.
    Retourne (period, pattern, match_rate, start) ou None.
    """
    seq = []
    for b in bars:
        ch = b.chords[0] if getattr(b, "chords", None) else None
        seq.append(ch or "")
    n = len(seq)
    if n < min_period * 2:
        return None
    best = None
    for p in range(min_period, max_period + 1):
        reps = n / float(p)
        if reps < min_reps:
            continue
        # meilleur decalage : le motif est lu a partir de l'index 0 de chaque tour
        hit = tot = 0
        for off in range(p):
            pattern = [seq[off + k] for k in range(p)]
            if all(x == "" for x in pattern):
                continue
            for start in range(off, n, p):
                for k in range(p):
                    i = start + k
                    if i >= n:
                        break
                    ref = pattern[k]
                    if ref == "":
                        continue
                    tot += 1
                    if seq[i] == ref:
                        hit += 1
        if tot == 0:
            continue
        rate = hit / float(tot)
        # legere preference pour un motif long (plus parlant) a score egal
        if rate >= thresh and (best is None or rate * p > best[2] * best[0]):
            pattern = [seq[k] for k in range(p)]
            best = (p, pattern, rate, 0)
    return best


def apply_loop(bars, loop):
    """Reecrit les mesures en suivant la boucle. Les cases vides sont
    remplies par le motif ; les accords existants sont conserves quand ils
    concordent deja."""
    period, pattern, rate, start = loop
    for i, b in enumerate(bars):
        ref = pattern[i % period]
        if not ref:
            continue
        cur = list(b.chords)
        if not cur:
            b.chords = [ref]
        elif ref not in cur and cur[0] != ref:
            # on garde un accord existant seulement s'il est compatible
            # (meme fondamentale ou meme qualite) ; sinon on aligne sur la boucle
            r1, q1 = root_pc(cur[0])
            r2, q2 = root_pc(ref)
            if r1 is not None and r1 == r2:
                continue
            b.chords = [ref]
    return bars


def _nearest_diatonic(pc, allowed):
    return min(allowed, key=lambda a: min((a - pc) % 12, (pc - a) % 12))


def constrain_to_key(bars, key_info, spell_flat=False):
    """Remplace les accords hors tonalite par leur voisin diatonique."""
    if not key_info:
        return bars
    tonic = int(key_info["pitch_class"])
    mode = key_info.get("mode", "major")
    allowed = sorted(diatonic_pcs(tonic, mode))
    names = _spelling_table(tonic, spell_flat)
    for b in bars:
        new = []
        for ch in b.chords:
            pc, qual, _ = parse(ch)
            if pc is None:
                new.append(ch)
                continue
            if pc in allowed:
                new.append(names[pc] + (qual or ""))
                continue
            tgt = _nearest_diatonic(pc, allowed)
            if tgt == pc:
                new.append(ch)
            else:
                new.append(names[tgt] + (qual if "m" in (qual or "") else ""))
        if len(set(new)) > 1 or new:
            b.chords = new
    return bars
