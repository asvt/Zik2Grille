# -*- coding: utf-8 -*-
"""Reconnaissance d'accords : chroma CQT + templates + Viterbi."""
import numpy as np

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# intervals en demi-tons depuis la fondamentale, par qualité
QUALITY_INTERVALS = {
    "maj":  (0, 4, 7),
    "min":  (0, 3, 7),
    "7":    (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "sus4": (0, 5, 7),
    "dim":  (0, 3, 6),
}

# distance entre toniques sur le cercle des quintes (-5..5)
_COF = {n: i for i, n in enumerate(["F", "C", "G", "D", "A", "E", "B",
                                    "F#", "C#", "G#", "D#", "A#"])}


def _pc(name: str) -> int:
    """Pitch class d'un nom de note (dièses acceptés)."""
    name = name.replace("♯", "#").replace("♭", "b").strip()
    if not name:
        return 0
    base = {"b": -1, "#": 1}.get(name[-1], 0)
    letter = name[0].upper()
    semis = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter]
    return (semis + base) % 12


QUALITY_LABEL = {"maj": " ", "min": "m", "7": "7", "maj7": "maj7",
                 "min7": "m7", "sus4": "sus4", "dim": "dim"}


def build_chord_names(qualities=(" ", "m", "7")):
    """Liste de (nom_affiché, qualité_interne)."""
    aliases = {" ": "maj", "": "maj", "maj": "maj", "m": "min", "min": "min",
               "7": "7", "maj7": "maj7", "min7": "min7", "sus4": "sus4", "dim": "dim"}
    out = []
    for q in qualities:
        iq = aliases.get(q, q)
        out.append((QUALITY_LABEL[iq], iq))
    return out


def chord_templates(qualities=(" ", "m", "7")):
    """Matrice (n_accords, 12) normalisée + liste des noms."""
    names = build_chord_names(qualities)
    vecs = []
    for label, iq in names:
        for root in range(12):
            v = np.zeros(12)
            for iv in QUALITY_INTERVALS[iq]:
                v[(root + iv) % 12] = 1.0
            vecs.append(v / np.linalg.norm(v))
    # ordre : accord majeur courant -> root; on stocke (root_pc, quality)
    metas = [(root, iq) for _, iq in names for root in range(12)]
    return np.array(vecs), metas, names


def _root_distance(ra, rb):
    return abs(_COF.get(ra, 0) - _COF.get(rb, 0))


def compute_chroma(y, sr, hop_length=2048):
    """Chroma CQT lissé (médiane) -> (12, n_frames)."""
    import librosa
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    from scipy.ndimage import median_filter
    # lissage temporel uniquement : filtrer en fréquence détruirait les harmoniques
    C = median_filter(C, size=(1, 3), mode="nearest")
    n = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    return n


def recognize_chords(y, sr, qualities=(" ", "m", "7"), hop_length=2048,
                     self_bonus=0.35, change_penalty=0.15, root_penalty=0.10,
                     key=None):
    """Retourne (accords, temps) : liste de noms + timestamp de début de chaque accord."""
    import librosa
    chroma, metas, _ = chord_templates(qualities)
    if key is not None:
        chroma, metas, _ = restrict_to_key_templates(metas, key)
    C = compute_chroma(y, sr, hop_length)
    T, N = C.shape[1], chroma.shape[0]
    times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=hop_length)

    # émissions : similarité cosinus
    emis = C.T @ chroma.T                      # (T, N)
    log_p = emis * 4.0

    # transitions précalculées
    root_names = [NOTE_NAMES_SHARP[r] for r, _ in metas]
    trans = np.full((N, N), -change_penalty)
    for i in range(N):
        for j in range(N):
            if i == j:
                trans[i, j] = self_bonus
            else:
                d = _root_distance(root_names[i], root_names[j])
                if d <= 1:
                    trans[i, j] -= root_penalty * d
                else:
                    trans[i, j] -= root_penalty * 2

    # Viterbi
    V = np.zeros((T, N))
    BP = np.zeros((T, N), dtype=np.int32)
    V[0] = log_p[0]
    for t in range(1, T):
        cand = V[t - 1][:, None] + trans       # (N_prev, N)
        BP[t] = np.argmax(cand, axis=0)
        V[t] = log_p[t] + cand[BP[t], np.arange(N)]

    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(V[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = BP[t, path[t]]

    # -> événements (nom, temps de début, durée)
    events = []
    start = 0
    for t in range(1, T + 1):
        if t == T or path[t] != path[start]:
            events.append((metas[path[start]], float(times[start]), float(times[t - 1])))
            start = t

    # nettoyage : les accords trop courts (< 0.4 s) sont fondus dans le précédent
    merged = []
    for meta, t0, t1 in events:
        if merged and t1 - t0 < 0.4:
            pm, p0, _ = merged[-1]
            merged[-1] = (pm, p0, t1)
        else:
            merged.append((meta, t0, t1))
    # reconstruction des noms finaux
    out_names, out_times = [], []
    prev_end = None
    for (root, iq), t0, t1 in merged:
        label = QUALITY_LABEL[iq]
        name = NOTE_NAMES_SHARP[root] + ("" if label == " " else label)
        if out_names and out_names[-1] == name:
            continue
        out_names.append(name)
        out_times.append(t0 if prev_end is None else t0)
        prev_end = t1
    return out_names, out_times


def restrict_to_key_templates(metas, key_info, min_fit=0.65):
    """Ne garde que les templates d'accords plausibles dans la tonalite
    (diatoniques, accords 'prets', quality echangee). Evite les fantomes
    type C majeur dans un morceau en La majeur.
    metas : liste de dicts {'name': str} (ou de noms) tels que rendus par
    chord_templates."""
    from .key import chord_fit

    keep = [m for m in metas if chord_fit(key_info, [_name(m)]) >= min_fit]
    return keep or metas


_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _name(meta):
    """metas de chord_templates = (root_pc, qualite) -> 'F#m', 'C', ..."""
    pc, qual = meta[0], str(meta[1])
    if isinstance(pc, str):
        return pc
    base = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 10: "B",
            1: "C#", 3: "D#", 6: "F#", 8: "G#", 11: "A#"}.get(int(pc) % 12, "C")
    if qual in ("maj", "", "M"):
        return base
    if qual in ("min", "m"):
        return base + "m"
    if qual in ("dim", "o"):
        return base + "dim"
    return base + ("7" if "7" in qual else "")
