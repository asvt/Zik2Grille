# -*- coding: utf-8 -*-
"""Reconnaissance d'accords amelioree (chroma + contraintes tonales + Viterbi).

Ameliorations vs. la version initiale :
  * chroma CENS-ish (CQT + lissage temporel mediant) plus resistant au bruit ;
  * templates d'accords par profils d'intervalles (maj, min, 7, m7, maj7, 6,
    sus4, sus2, dim, aug) au lieu de 3 formes fixes ;
  * dictionnaire restreint aux accords diatoniques de la tonite detectee
    (+ accords pretes) : supprime la majority des accords fantomes ;
  * emission cosinus normalisee + prior de tonalite ;
  * Viterbi avec penalty de changement et lissage median de sortie ;
  * quantification sur la grille de beats, puis vote par mesure.
"""
import numpy as np

MAJOR = [0, 4, 7]
MINOR = [0, 3, 7]
TEMPLATES = {
    "":     [0, 4, 7, 1.0],
    "m":    [0, 3, 7, 1.0],
    "7":    [0, 4, 7, 10, 0.85],
    "maj7": [0, 4, 7, 11, 0.6],
    "m7":   [0, 3, 7, 10, 0.75],
    "6":    [0, 4, 7, 9, 0.55],
    "m6":   [0, 3, 7, 9, 0.45],
    "sus4": [0, 5, 7, 0.6],
    "sus2": [0, 2, 7, 0.5],
    "dim":  [0, 3, 6, 0.35],
    "dim7": [0, 3, 6, 9, 0.25],
    "aug":  [0, 4, 8, 0.3],
    "5":    [0, 7, 0.5],
}

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39,
                     3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98,
                     2.69, 3.34, 3.17])


def compute_chroma(y, sr, *, hop_length=1024, n_fft=4096, kind="cens"):
    """Chroma (CENS par defaut), matrice (12, frames)."""
    import librosa
    if kind == "cens":
        try:
            return librosa.feature.chroma_cens(y=y, sr=sr, hop_length=hop_length,
                                                bins_per_octave=36)
        except TypeError:                      # anciennes versions de librosa
            pass
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length,
                                      n_fft=n_fft, bins_per_octave=36)


def _smooth_median(C, w=5):
    from scipy.ndimage import median_filter
    return median_filter(C, size=(1, w), mode="nearest")


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def detect_key(chroma_mean):
    """Retourne dict(name, mode, pitch_class, camelot, score)."""
    from .theory import NOTE_NAMES_SHARP, camelot
    v = np.asarray(chroma_mean, dtype=float)
    v = v / (np.linalg.norm(v) + 1e-9)
    best = (-2.0, 0, "major")
    for pc in range(12):
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            rot = np.roll(prof, pc)
            s = float(np.corrcoef(rot, v)[0, 1])
            if s > best[0]:
                best = (s, pc, mode)
    score, pc, mode = best
    return {"pitch_class": pc, "mode": mode, "score": score,
            "name": "%s %s" % (NOTE_NAMES_SHARP[pc],
                               "majeur" if mode == "major" else "mineur"),
            "camelot": camelot(pc, mode)}


def _diatonic_dict(pc, mode):
    """Vocabulaire restreint : triades diatoniques + 7e de V et II + prets.

    Garder un vocabulaire serré (plutot que 24 accords x 13 qualites) est ce
    qui supprime le plus de fausses détections sur les morceaux réels.
    """
    scale = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    cand = set()
    for i in range(7):
        root = (pc + scale[i]) % 12
        if mode == "major":
            # en majeur : mineurs sur II, III, VI ; diminue sur VII
            cand.add((root, "dim") if i == 6
                     else (root, "m" if i in (1, 2, 5) else ""))
        else:
            # en mineur naturel : VII est majeur, pas diminue
            cand.add((root, "m" if i in (0, 3, 5) else ""))
            if i == 1:
                # ii diminue (naturel) ET ii majeur (harmonique) : les deux sont joues
                cand.add((root, "dim"))
                cand.add((root, ""))
            if i == 4:
                # v mineur (mode naturel) en plus du V majeur (sensibilite)
                cand.add((root, "m"))
    # 7e dominante sur le Vdeg, 7e de IIeme degre (tres courants)
    cand.add(((pc + scale[4]) % 12, "7"))
    cand.add(((pc + scale[1]) % 12, "m7"))
    if mode == "major":
        # prets : bVII, bVI, IVmaj (II7), iv
        cand |= {(pc + 10, ""), (pc + 8, ""), (pc + 2, "7"), (pc + 5, "m")}
    else:
        # mineur : VII, VI, III, iv, V7 (sensible), i7, bII (Neapoli/Dbm sur Bm)
        cand |= {(pc + 10, ""), (pc + 8, ""), (pc + 3, ""), (pc + 5, "m"),
                 (pc + 7, "7"), (pc + 0, "m7"), (pc + 2, "dim"),
                 (pc + 1, ""), (pc + 1, "m")}
    vecs = {}
    for root, qual in sorted(cand):
        if qual not in TEMPLATES:
            continue
        v = np.zeros(12)
        ivs = TEMPLATES[qual][:-1]
        for iv in ivs:
            v[(root + iv) % 12] = 1.0
        vecs[_name(root, qual)] = _normalize(v)
    return vecs


def _prior_weight(name):
    """Bonus/malus par qualite : les triades passent avant les accords etendus."""
    _, qual = _split(name)
    return {"": 0.6, "m": 0.6, "7": 0.15, "m7": -0.2}.get(qual, -0.8)


def _name(root, qual):
    from .theory import NOTE_NAMES_SHARP
    return NOTE_NAMES_SHARP[root % 12] + qual


def recognize_chords(y, sr, qualities=(" ", "m", "7"), *, key=None,
                     hop_length=1024, trans_penalty=4.0, prior=0.5,
                     window_sec=0.35, return_scores=False, ref_chroma=None,
                     extra_chords=()):
    """Retourne (noms_accords, temps) un par frame analysee.

    qualities est conserve pour compatibilite CLI (filtre final optionnel).
    """
    import librosa
    C = compute_chroma(y, sr, hop_length=hop_length)
    C = _smooth_median(C, 5)
    chroma_mean = C.mean(axis=1) if C.shape[1] else np.zeros(12)

    if key is None:
        key = detect_key(chroma_mean)

    vocab = _diatonic_dict(key["pitch_class"], key["mode"])
    if not vocab:
        vocab = {_name(r, ""): _normalize(np.eye(12)[r]) for r in range(12)}
    # Accords deja bien vus en passe 1 : on les garde dans le vocabulaire meme
    # s'ils sont extra-diatoniques (ex. le B de Creep). Sinon la passe 2 les
    # « corrige » en accord voisin et la grille change d'un essai a l'autre.
    for name in extra_chords:
        root, qual = _split(name)
        if qual not in TEMPLATES:
            continue
        v = np.zeros(12)
        for iv in TEMPLATES[qual][:-1]:
            v[(root + iv) % 12] = 1.0
        vocab.setdefault(_name(root, qual), _normalize(v))

    names = list(vocab)
    T = np.stack([vocab[n] for n in names])          # (n_chords, 12)

    frames = C.shape[1]
    fps = sr / float(hop_length)
    win = max(1, int(window_sec * fps))
    scores = np.zeros((frames, len(names)))
    for i in range(frames):
        a = max(0, i - win // 2)
        b = min(frames, i + win // 2 + 1)
        seg = C[:, a:b].mean(axis=1)
        seg = _normalize(seg - seg.mean())
        cos = T @ seg
        scores[i] = cos
    # emission : log-vraisemblance approx. (temperature) + prior diatonique
    prior_vec = np.array([prior * _in_key(n, key) + _prior_weight(n) for n in names])
    KAPPA = 10.0
    emission = KAPPA * np.clip(scores, 0.0, 1.0) + 3.0 * prior_vec

    seq = _viterbi(emission, trans_penalty)
    seq = _median_labels([names[i] for i in seq], 3)

    times = librosa.frames_to_time(np.arange(frames), sr=sr, hop_length=hop_length)
    if return_scores:
        return seq, times, {"key": key, "vocab": names, "emission": emission}
    return seq, times


def _in_key(name, key):
    """True si la fondamentale de l'accord appartient a la gamme de la tonique."""
    from .theory import NOTE_NAMES_SHARP
    root, _ = _split(name)
    try:
        pc = NOTE_NAMES_SHARP.index(root)
    except ValueError:
        return True
    scale = [0, 2, 4, 5, 7, 9, 11] if key["mode"] == "major" else [0, 2, 3, 5, 7, 8, 10]
    return ((pc - key["pitch_class"]) % 12) in scale


def _split(label):
    for q in ("maj7", "m7", "sus4", "sus2", "dim7", "dim", "aug", "7", "6", "m", "5"):
        if label.endswith(q):
            return label[:-len(q)], q
    return label, ""


def _viterbi(emission, trans):
    n_states = emission.shape[1]
    back = np.zeros(emission.shape, dtype=np.int32)
    cur = emission[0].copy()
    hist = []
    for t in range(1, emission.shape[0]):
        cand = cur[:, None] + np.where(np.eye(n_states, dtype=bool), 0.0, -trans)
        back[t] = np.argmax(cand, axis=0)
        cur = cand[back[t], np.arange(n_states)] + emission[t]
        hist.append(back[t].copy())
    path = [int(np.argmax(cur))]
    for t in range(len(hist), 0, -1):
        path.append(int(hist[t - 1][path[-1]]))
    return list(reversed(path))


def _median_labels(labels, w=3):
    if len(labels) < w:
        return labels
    out = []
    for i in range(len(labels)):
        a, b = max(0, i - w // 2), min(len(labels), i + w // 2 + 1)
        window = labels[a:b]
        vals, cnts = np.unique(window, return_counts=True)
        out.append(str(vals[int(np.argmax(cnts))]))
    return out
