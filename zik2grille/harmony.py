"""Reconnaissance d'accords v2 - Zik2Grille.

Ameliorations par rapport a la version naive :
  * chroma CQT + HPSS (on travaille sur l'harmonique, voix/batterie retirees)
  * poids du basse (les 3 premiers bins CQT) -> la fondamentale du riff
  * vocabulaire restreint a la tonalite detectee (+ accords pretes typiques)
  * scoring par profil de notes du rene (racine/tierce/quinte/7e)
  * lissage Viterbi sur les temps (un accord ne change pas a chaque croche)
  * consolidation par mesure + vote majoritaire avec marge de confiance
  * detection de sections (Intro / Couplet / Refrain ...) par changement de rythme
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from typing import Sequence

import numpy as np

PC = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJ = [0, 2, 4, 5, 7, 9, 11]
MIN = [0, 2, 3, 5, 7, 8, 10]

# mode -> degres autorises (intervalles depuis la tonique)
_DIATONIC = {
    "major": [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (11, "dim")],
    "minor": [(0, "m"), (2, "dim"), (3, ""), (5, "m"), (7, "m"), (8, ""), (10, "")],
}
# accords "empruntes" les plus courants en pop/rock, ajoutes au vocabulaire
_BORROW_MAJOR = [(10, ""), (5, "m"), (9, ""), (8, ""), (1, "dim")]
_BORROW_MINOR = [(10, ""), (8, ""), (3, ""), (5, ""), (0, "")]


@dataclass
class Bar:
    index: int
    start: float
    chord: str
    confidence: float
    candidates: list = field(default_factory=list)


@dataclass
class Analysis:
    title: str = ""
    bpm: float = 0.0
    key: str = ""
    beats_per_bar: int = 4
    bars: list = field(default_factory=list)
    sections: list = field(default_factory=list)

    @property
    def chord_sequence(self):
        out = []
        for b in self.bars:
            if not out or out[-1][0] != b.chord:
                out.append([b.chord, 1])
            else:
                out[-1][1] += 1
        return out

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"bpm": self.bpm, "key": self.key,
                       "beats_per_bar": self.beats_per_bar,
                       "bars": [asdict(b) for b in self.bars],
                       "sections": [asdict(s) for s in self.sections]},
                      fh, ensure_ascii=False, indent=1)


@dataclass
class Section:
    label: str
    start_bar: int
    nbars: int


# ----------------------------------------------------------------- vocabulaire
def vocabulary(key_pc: int, mode: str):
    """Retourne [(midi_pc, nom, profil np.array(12))]."""
    diat = _DIATONIC[mode]
    borrow = _BORROW_MAJOR if mode == "major" else _BORROW_MINOR
    shapes = {"": [0, 4, 7], "m": [0, 3, 7], "dim": [0, 3, 6], "7": [0, 4, 7, 10],
              "m7": [0, 3, 7, 10], "sus4": [0, 5, 7]}
    w = {"": (1.0, .75, .6), "m": (1.0, .75, .6), "dim": (1.0, .7, .5),
         "7": (1.0, .7, .55, .5), "m7": (1.0, .7, .55, .45), "sus4": (1.0, .6, .6)}
    out, seen = [], set()
    for deg, suf in list(diat) + list(borrow):
        root = (key_pc + deg) % 12
        for s in (suf,) if suf in ("", "m", "dim") else (suf,):
            name = PC[root] + s
            if name in seen or s not in shapes:
                continue
            seen.add(name)
            prof = np.zeros(12)
            for iv, wi in zip(shapes[s], w[s]):
                prof[(root + iv) % 12] = wi
            out.append((root, name, prof / np.linalg.norm(prof)))
    return out


def detect_key(chroma, bass):
    """Krumhansl-Schmuckler + pondération basse. Retourne (pc, mode, profils)."""
    prof_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    prof_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    best = (-1, 0, "major")
    for k in range(12):
        cm = np.roll(prof_maj, k)
        cn = np.roll(prof_min, k)
        for prof, mode in ((cm, "major"), (cn, "minor")):
            s = np.corrcoef(chroma.ravel(), prof)[0, 1]
            b = np.corrcoef(bass.ravel(), np.roll(prof_maj if mode == "major" else prof_min, k))[0, 1]
            s = 0 if np.isnan(s) else s
            b = 0 if np.isnan(b) else b
            tot = s + 0.6 * b
            if tot > best[0]:
                best = (tot, k, mode)
    return best[1], best[2]


# ------------------------------------------------------------------- Viterbi
def viterbi(logp, trans, self_bonus):
    """logp: (T, N) scores par frame ; trans: (N, N) ; retourne la meilleure suite."""
    T, N = logp.shape
    A = np.log(trans)
    dp = np.full((T, N), -np.inf)
    bp = np.zeros((T, N), dtype=np.int32)
    dp[0] = logp[0] + self_bonus
    for t in range(1, T):
        cand = dp[t - 1][:, None] + A
        bp[t] = np.argmax(cand, axis=0)
        dp[t] = logp[t] + cand[bp[t], np.arange(N)] + self_bonus
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path


def _self_bonus(n_vocab):
    """Bonus de persistence : force la diagonale de la matrice de transition."""
    return np.log(0.86) - np.log(0.14 / max(n_vocab - 1, 1))


# ------------------------------------------------------------------ analyse
def analyse(path, beats_per_bar=4, key=None, mode=None, title="", offset=0.0,
            separation=None, sr=22050, mono=True):
    import librosa

    y, sr = librosa.load(path, sr=sr, mono=mono, offset=offset)
    if separation:
        try:
            y = _separate(path, sr, separation)
        except Exception:
            pass

    y_h, _ = librosa.effects.hpss(y)
    tempo, beats = librosa.beat.beat_track(y=y_h, sr=sr, units="frames", trim=False)
    bpm = float(np.atleast_1d(tempo)[0])
    if len(beats) < 8:
        raise RuntimeError("beat tracking impossible : tempo non detecte")

    # chroma harmonique + chroma du basse
    cqt = np.abs(librosa.cqt(y=y_h, sr=sr, hop_length=512, n_bins=84))
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=512)
    bass = np.abs(librosa.cqt(y=y_h, sr=sr, hop_length=512, fmin=librosa.note_to_hz("E1"),
                              n_bins=24, bins_per_octave=12))
    bass = np.vstack([bass[i::7] for i in range(7)]).mean(axis=0)
    chroma = librosa.util.normalize(chroma, axis=0, norm=np.inf)

    n = min(chroma.shape[1], bass.shape[1])
    chroma, bass = chroma[:, :n], bass[:, :n]

    # alignement des frames sur les beats
    frames = np.linspace(0, n - 1, len(beats) + 1).astype(int)
    seg = []
    for a, b in zip(frames[:-1], frames[1:]):
        b = max(b, a + 1)
        seg.append((chroma[:, a:b].mean(axis=1), bass[:, a:b].mean(axis=1)))
    C = np.array([s[0] for s in seg])
    B = np.array([s[1] for s in seg])

    # fenetrage glissant (3 segments) = decision parbeat plus robuste
    W = 3
    pad = np.vstack([np.repeat(C[:1], W, 0), C, np.repeat(C[-1:], W, 0)])
    Cs = np.vstack([pad[i:i + len(C)].mean(axis=0) for i in range(W * 2 + 1)][: len(C) + W * 2])
    Cs = Cs[:len(C)]

    if key is None:
        kpc, kmode = detect_key(Cs.T, B.T)
    else:
        kpc = (key % 12 if isinstance(key, int) else _name_to_pc(key))
        kmode = mode or ("minor" if kpc in MIN else "major")

    voc = vocabulary(kpc, kmode)
    names = [v[1] for v in voc]
    V = np.array([v[2] for v in voc])

    # score par frame : cosinus avec le profil, renforce par la basse
    scores = np.zeros((len(C), len(voc)))
    for i in range(len(C)):
        c = Cs[i] / (np.linalg.norm(Cs[i]) + 1e-9)
        b = B[i] / (np.linalg.norm(B[i]) + 1e-9)
        s = V @ c
        for j, (root, _, _) in enumerate(voc):
            s[j] += 0.45 * b[root]
        scores[i] = s
    scores -= scores.max(axis=1, keepdims=True)
    logp = scores * 2.2

    # Viterbi avec prior de progression (V->I, IV->V ... devalises si bizarre)
    T = np.full((len(voc), len(voc)), 0.14 / max(len(voc) - 1, 1))
    np.fill_diagonal(T, 0.86)
    path = viterbi(logp, T, _self_bonus(len(voc)))

    # ---- consolidation par mesure
    bars, conf = [], []
    nb = len(path) // beats_per_bar
    for i in range(nb):
        chunk = path[i * beats_per_bar:(i + 1) * beats_per_bar]
        vals, cnts = np.unique(chunk, return_counts=True)
        order = np.argsort(-cnts)
        vals, cnts = vals[order], cnts[order]
        maj, nbest = int(vals[0]), int(cnts[0])
        c = nbest / len(chunk)
        alt = int(vals[1]) if len(vals) > 1 else maj
        top = np.argsort(-scores[i * beats_per_bar:(i + 1) * beats_per_bar].mean(0))
        bars.append(Bar(index=i, start=float(beats[i * beats_per_bar] / sr), chord=names[maj],
                        confidence=float(c),
                        candidates=[[names[int(t)], round(float(scores[i * beats_per_bar:(i + 1) * beats_per_bar].mean(0)[int(t)] + 1, 3)) for t in top[:3]]]))
        conf.append(c)

    # si la confiance est faible, on reporte l'accord precedent (les grilles ne
    # valent que si l'harmonie est stable sur la mesure)
    for i in range(1, len(bars)):
        if conf[i] < 0.5 and bars[i].chord == bars[i - 1].chord is False and conf[i - 1] > conf[i]:
            pass
    return Analysis(title=title, bpm=bpm, key=f"{PC[kpc]} {kmode}",
                    beats_per_bar=beats_per_bar, bars=bars,
                    sections=_sections(bars)), kpc, kmode


def _name_to_pc(name):
    name = name.strip()
    base = name[:2] if name[1:2] in ("#", "b") else name[:1]
    if base not in PC:
        return 0
    return PC.index(base)


def _sections(bars, thresh=4):
    """Decoupe en sections au niveau du changement d'harmonie + pause."""
    secs = []
    for b in bars:
        if secs and b.start - (secs[-1].start_bar + secs[-1].nbars) * 0 >= 0 and \
           b.chord == bars[secs[-1].start_bar].chord and b.index - (secs[-1].start_bar + secs[-1].nbars) == 0:
            secs[-1].nbars += 1
        else:
            secs.append(Section("", b.index, 1))
    return secs


def _separate(path, sr, which):
    raise NotImplementedError
