# -*- coding: utf-8 -*-
"""Detection de tonalite : chroma (Krumhansl-Schmuckler) + preuves de tonique.

Point cle pour la pop/rock : G majeur et E mineur partagent exactement les
memes accords diatoniques. La correlation de gamme seule ne peut donc pas
trancher ; c'est la *tonique* qui decide : l'accord de depart, l'accord le
plus frequent et l'accord final. Une tonalite dont l'accord tonique est
absent du morceau est tres fortement penalisee.
"""
from __future__ import annotations

import numpy as np

from .theory import NOTE_NAMES_SHARP, tonic_spelling

# Profils de gamme normalises (Krumhansl-Kessler), index = degré 0..11
MAJOR_PROFILE = np.array([1.00, 0.25, 0.50, 0.65, 0.80, 0.45, 0.35,
                          0.90, 0.30, 0.60, 0.20, 0.30])
MINOR_PROFILE = np.array([0.54, 0.87, 0.25, 0.74, 0.43, 0.40, 0.78,
                          0.30, 0.45, 0.58, 0.22, 0.35])

_CAMELOT = {("major", i): c for i, c in enumerate(
    ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"])}
_CAMELOT.update({("minor", i): c for i, c in enumerate(
    ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"])})

# Degré diatonique attendu (index = demi-tons au-dessus de la tonique)
_DEG_MAJ = {0: "", 2: "m", 4: "m", 5: "", 7: "", 9: "m", 11: "dim"}
_DEG_MIN = {0: "m", 2: "dim", 3: "", 5: "m", 7: "m", 8: "", 10: ""}
# Accords fréquents hors gamme, tolérés (V7, IVm, bVII, sus, ...)
_TOL_MAJ = {5: "7", 7: "7", 9: "7", 10: "", 2: "m7", 5: "7", 0: "sus2", 0: "sus4"}
_TOL_MIN = {5: "7", 7: "7", 10: "M", 8: "7", 3: "", 8: "maj7", 0: "", 5: ""}


def _note(pc: int, qual: str) -> str:
    """Nom d'accord lisible : pc 9 + 'm' -> 'Am', pc 6 + 'm' -> 'F#m'."""
    return NOTE_NAMES_SHARP[int(pc) % 12] + (qual or "")


def _root_qual(chord: str):
    """'Gmaj7' -> (7, 'maj7') ; 'Bm' -> (11, 'm') ; ('', ...) -> None."""
    s = str(chord or "").strip()
    if len(s) < 1 or s[0].upper() not in "ABCDEFG":
        return None
    root = s[0].upper() + (s[1] if len(s) > 1 and s[1] in "#b" else "")
    from .theory import _PITCH
    if root.upper() not in _PITCH:
        return None
    return _PITCH[root.upper()], s[len(root):]


def _chord_fit(pc: int, mode: str, chord: str) -> float:
    rq = _root_qual(chord)
    if rq is None:
        return 0.0
    root, qual = rq
    deg = (root - pc) % 12
    table = _DEG_MAJ if mode == "major" else _DEG_MIN
    tol = _TOL_MAJ if mode == "major" else _TOL_MIN
    want = table.get(deg, None)
    if want is not None and want == qual:
        return 1.0
    if want is not None and qual in ("7", "maj7", "m7", "sus2", "sus4", "9", "add9", "6"):
        return 0.85                      # accord de la gamme + extension
    if deg in tol and tol[deg] == qual:
        return 0.70                      # accord hors gamme courant
    if qual in ("", "m", "7"):
        return 0.05                      # accord vraiment étranger
    return 0.30


def _diatonic_fit(chords, durations, pc: int, mode: str) -> float:
    """Couverture diatonique du vocabulaire d'accords (0..1)."""
    tot = 0.0
    acc = 0.0
    for ch, d in zip(chords or [], np.asarray(durations, dtype=float) if durations is not None else []):
        if not ch:
            continue
        acc += _chord_fit(pc, mode, ch) * float(d)
        tot += float(d)
    return acc / tot if tot > 0 else 0.0


def _tonic_evidence(share_root, share_exact, first_root, last_root, pc, mode):
    """La tonique doit *entendre* comme telle : fréquente, au départ, à la fin."""
    tonic = _note(pc, "" if mode == "major" else "m")
    exact = float(share_exact.get(tonic, 0.0))
    root = float(share_root.get(pc, 0.0))
    s = 0.42 * min(1.0, root / 0.28)
    if exact >= root:
        s += 0.10 * min(1.0, exact / 0.25)      # accord tonique bien qualifié (G, Em...)
    if first_root is not None:
        s += 0.28 * (1.0 if first_root == pc else 0.0)
    if last_root is not None:
        s += 0.20 * (1.0 if last_root == pc else 0.0)
    return min(1.0, s)


def _root_from_pc(pitch_class: int, mode: str):
    """(index 0..11, suffixe '') pour compatéabilité avec l'ancien code."""
    spelling = tonic_spelling(pitch_class, "minor" if mode == "minor" else "major")
    idx = NOTE_NAMES_SHARP.index(spelling)
    return idx, ("" if mode == "major" else "m")


def as_chroma(x):
    """Ramene n'importe quelle entree a une matrice chroma (12 x temps).

    Accepte : un vecteur 12, une matrice (12 x temps), une matrice transpoees
    (temps x 12), ou None. Les matrices multi-canaux (les 12 canaux != classes
    de hauteur) sont refusees pour eviter un profil garbage de 144 valeurs.
    """
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return np.zeros((12, 0))
    if a.ndim == 1:
        if a.size < 12:
            a = np.resize(a, 12)
        return a[:12].reshape(12, 1)
    if a.ndim > 2:
        a = a.reshape(a.shape[0], -1)
    if a.shape[0] == 12 or a.shape[1] == 12:
        return a if a.shape[0] == 12 else a.T
    # matrice multi-canaux qui n'est pas un chroma : on l'aplatit proprement
    flat = a.reshape(-1)
    n = max(1, flat.size // 12)
    return flat[: 12 * n].reshape(12, n)


def _looks_like_chroma(x) -> bool:
    """True si x est deja un chroma (vecteur de 12 valeurs ou matrice 12 x n).

    Un signal audio mono (1-D de longueur != 12) renvoie False, et un signal
    multi-canaux (12 lignes != 12 colonnes) renvoie False lui aussi : dans ce
    cas on repart du signal brut pour calculer un vrai chroma CQT.
    """
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        return a.size == 12
    if a.ndim != 2 or a.size == 0:
        return False
    return a.shape[0] == 12 or a.shape[1] == 12


def select_key(chroma, chords=None, durations=None, first_chord=None,
               last_chord=None, mean_chroma=None) -> dict:
    """Retourne {pitch_class, root, mode, name, short, camelot, score, tonic_share, candidates}."""
    chords = list(chords or [])
    chroma = as_chroma(chroma)
    if chroma.ndim == 2 and chroma.shape[1] > 1:
        prof = chroma.mean(axis=1)
    else:
        prof = chroma.reshape(-1)
    if prof.size < 12:
        prof = np.resize(prof, 12)
    prof = prof / (np.linalg.norm(prof) + 1e-9)
    mean = np.asarray(mean_chroma if mean_chroma is not None else prof, dtype=float)
    if mean.ndim == 2:
        mean = mean.mean(axis=1)
    if mean.size < 12:
        mean = np.resize(mean, 12)
    mean = mean / (np.linalg.norm(mean) + 1e-9)

    durations = np.ones(len(chords)) if durations is None else np.asarray(durations, dtype=float)
    durations = np.clip(np.resize(durations, len(chords)) if len(durations) == len(chords) else durations, 0.05, None)
    total = float(np.sum(durations[:len(chords)])) or 1.0
    share_exact, share_root = {}, {}
    for ch, d in zip(chords, durations[:len(chords)]):
        if not ch:
            continue
        share_exact[ch] = share_exact.get(ch, 0.0) + float(d) / total
        rq = _root_qual(ch)
        if rq:
            share_root[rq[0]] = share_root.get(rq[0], 0.0) + float(d) / total
    first_root = (_root_qual(first_chord) or (None,))[0] if first_chord else None
    last_root = (_root_qual(last_chord) or (None,))[0] if last_chord else None

    rows = []
    for pc in range(12):
        for mode in ("major", "minor"):
            corr = float(np.corrcoef(prof, np.roll(MAJOR_PROFILE if mode == "major" else MINOR_PROFILE, pc))[0, 1])
            cmean = float(np.corrcoef(mean, np.roll(MAJOR_PROFILE if mode == "major" else MINOR_PROFILE, pc))[0, 1])
            rows.append({
                "pitch_class": pc, "mode": mode, "corr": corr, "corr_mean": cmean,
                "fit": _diatonic_fit(chords, durations, pc, mode),
                "tonic": _tonic_evidence(share_root, share_exact, first_root, last_root, pc, mode),
                "share": share_root.get(pc, 0.0),
            })

    def _n(key):
        vals = [r[key] for r in rows]
        lo, hi = min(vals), max(vals)
        return (lambda x: (x - lo) / (hi - lo) if hi - lo > 1e-9 else 0.5)

    nf, nt, nc, nm = _n("fit"), _n("tonic"), _n("corr"), _n("corr_mean")
    for r in rows:
        s = (0.34 * nf(r["fit"]) + 0.44 * nt(r["tonic"])
             + 0.13 * nc(r["corr"]) + 0.09 * nm(r["corr_mean"]))
        if r["share"] < 0.06:
            s *= 0.25          # la tonique n'apparait pratiquement jamais : exclue
        r["score"] = s
    rows.sort(key=lambda r: -r["score"])
    best = rows[0]
    pc, mode = best["pitch_class"], best["mode"]
    spelling = tonic_spelling(pc, "minor" if mode == "minor" else "major")
    short = spelling + ("" if mode == "major" else "m")
    return {
        "pitch_class": pc,
        "root": NOTE_NAMES_SHARP.index(spelling),
        "mode": mode,
        "name": "%s %s" % (spelling, "majeur" if mode == "major" else "mineur"),
        "short": short,
        "camelot": _CAMELOT[(mode, pc)],
        "score": round(float(best["score"]), 4),
        "tonic_share": round(float(best["share"]), 4),
        "candidates": [{
            "short": tonic_spelling(r["pitch_class"], "minor" if r["mode"] == "minor" else "major") + ("" if r["mode"] == "major" else "m"),
            "name": "%s %s" % (tonic_spelling(r["pitch_class"], "minor" if r["mode"] == "minor" else "major"), "majeur" if r["mode"] == "major" else "mineur"),
            "score": round(float(r["score"]), 4), "fit": round(float(r["fit"]), 4),
            "tonic": round(float(r["tonic"]), 4), "share": round(float(r["share"]), 4),
        } for r in rows[:5]],
    }


def detect_key(y, sr=22050, hop_length=2048, **kw):
    """Détection depuis le signal audio brut, ou directement depuis un chroma.

    ``y`` peut etre : un signal audio mono, un vecteur chroma de 12 valeurs ou
    une matrice chroma (12 x temps) comme renvoyee par chords.compute_chroma.
    """
    import librosa

    if _looks_like_chroma(y):
        chroma = as_chroma(y)
        y_hat = np.zeros(1, dtype=float)
    else:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        y_hat = librosa.yin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
    out = select_key(chroma, **kw)
    out["yin_mean_hz"] = float(np.nanmedian(y_hat)) if len(y_hat) else 0.0
    return out
