"""Détection de tonalité (profil de Krumhansl-Schmuckler) + code Camelot.

C'est le même type de détection que celle affichée par UVR dans son créateur de
mashups : corrélations du chromagramme avec les profils tonals.
"""
import numpy as np

from .theory import key_name, camelot, tonic_spelling

# Profils de Krumhansl-Kessler (majeur / mineur naturel)
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _norm(v):
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def detect_key(chroma_mean: np.ndarray) -> dict:
    """chroma_mean: vecteur 12 (moyenne du chromagramme) ou matrice 12 x temps.
    Retourne dict avec pitch_class, mode, name, camelot, score."""
    chroma_mean = np.asarray(chroma_mean, dtype=float)
    if chroma_mean.ndim == 2:
        chroma_mean = chroma_mean.mean(axis=1)
    best = None
    for pc in range(12):
        for mode, profile in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            score = float(np.corrcoef(_norm(chroma_mean), _norm(profile))[0, 1])
            if best is None or score > best["score"]:
                best = {"pitch_class": pc, "mode": mode, "score": score}
    best["name"] = key_name(best["pitch_class"], best["mode"])
    best["camelot"] = camelot(best["pitch_class"], best["mode"])
    return best


# ---------------------------------------------------------------------------
# Selection de tonalite JOINTE chroma + accords reconnus.
#
# La corrélation de Krumhansl seule se trompe tres souvent : un chroma mele
# (basse + gratte) peut coller au profil de la relative. En pop rock, la
# tonalite est surtout deducible de la SET D'ACCORDS jouee : on note donc les
# accords reconnus, on note les tonalites, et on garde celle qui rend les
# accords les plus "diatoniques". Bonus : le 1er accord (et l'accord le plus
# frequent) est souvent la tonique.
# ---------------------------------------------------------------------------

_ROOT_PC = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4,
            "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
            "A#": 10, "BB": 10, "B": 11}
_QUALS = ("maj7", "m7", "sus4", "sus2", "dim7", "dim", "aug", "7", "6",
          "5", "m", "")


def split_chord(name):
    """'F#m7' -> (6, 'm7'). Retourne (None, '') si illisible."""
    s = str(name).strip()
    for q in _QUALS:
        if q and s.endswith(q):
            root, qual = s[: -len(q)], q
            break
    else:
        root, qual = s, ""
    pc = _ROOT_PC.get(root.upper())
    return (None, "") if pc is None else (pc, qual)


DEGRES_MAJOR = {0: "", 2: "m", 4: "m", 5: "", 7: "", 9: "m", 11: "dim"}
DEGRES_MINEUR = {0: "m", 2: "dim", 3: "", 5: "m", 7: "m", 8: "", 10: ""}
# accords "prets" tres courants en pop/rock (degres non diatoniques)
PRETS_MAJOR = {1: "", 3: "m", 8: "", 10: ""}
PRETS_MINEUR = {1: "", 3: "", 6: "", 9: "m"}


def _diatonic_tables(pc, mode):
    """(core, extra) : {pc_absolu: qualite} diatonique, puis accords toleres."""
    degres = DEGRES_MAJOR if mode == "major" else DEGRES_MINEUR
    pret = PRETS_MAJOR if mode == "major" else PRETS_MINEUR
    core = {(pc + off) % 12: q for off, q in degres.items()}
    extra = {(pc + off) % 12: q for off, q in pret.items()
             if (pc + off) % 12 not in core}
    return core, extra


def _diatonic_table(pc, mode):
    """Variante aplatie (compatibilite) : diatonique d'abord, prets ensuite."""
    core, extra = _diatonic_tables(pc, mode)
    table = dict(core)
    for p, q in extra.items():
        table.setdefault(p, q)
    return table


def chord_fit(key_info, chords, weights=None):
    """Score [0,1] : a quel point la sequence d'accords est diatonique ici.

    1.0 = accord diatonique exact ; 0.55 = accord 'proche' (qualite echangee
    sur la meme fondamentale, ou fondamentale a un ton/semton d'un accord
    diatonique) ; 0.0 = etranger a la tonalite.
    """
    if not chords:
        return 0.0
    pc_t, mode = key_info["pitch_class"], key_info["mode"]
    core, extra = _diatonic_tables(pc_t, mode)
    near = set(extra)
    total = 0.0
    acc = 0.0
    for i, ch in enumerate(chords):
        w = 1.0 if weights is None else float(weights[i])
        if w <= 0:
            continue
        pc, qual = split_chord(ch)
        total += w
        if pc is None:
            continue
        if pc in core:
            core_q = core[pc]
            soft = ("", "m", "7")
            if qual == core_q or (qual in soft and core_q in soft):
                acc += w * 1.0                      # accord diatonique
            elif qual == "7" or {qual, core_q} == {"", "m"}:
                acc += w * 0.70                     # V7/harmonique, m/maj melange
            else:
                acc += w * 0.45                     # ex. ii-m ou bII sur degree dim
        elif pc in near:
            acc += w * 0.65                         # accord "pret" autorise
        else:
            acc += w * 0.05                         # etranger a la tonalite
    return acc / total if total else 0.0


def select_key(chroma_mean, chords=None, weights=None, *,
               w_chroma=0.40, w_chords=0.50, w_tonic=0.10,
               first_chord="__auto__", top=3):
    """Tonalite la plus probable : chroma (Krumhansl) + coherence des accords.

    chords : liste de noms d'accords (un par frame, comme recognize_chords).
    weights : meme longueur, poids par frame (duree/energie) - optionnel.
    """
    chroma_mean = np.asarray(chroma_mean, dtype=float)
    if chroma_mean.ndim == 2:
        chroma_mean = chroma_mean.mean(axis=1)
    chroma_mean = _norm(chroma_mean)

    has_chords = bool(chords)
    if has_chords:
        hist = {}
        for i, ch in enumerate(chords):
            w = 1.0 if weights is None else float(weights[i])
            hist[ch] = hist.get(ch, 0.0) + w
        # ordre d'apparition pour le bonus "1er accord = tonique"
        first = first_chord if first_chord != "__auto__" else chords[0]
        first_pc, _ = split_chord(first)
        major_pc, _ = split_chord(max(hist, key=hist.get))
        wc = w_chroma
        wf, wt = w_chords, w_tonic
    else:
        first_pc = major_pc = None
        wc, wf, wt = 1.0, 0.0, 0.0

    results = []
    for pc in range(12):
        for mode, profile in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            kk = float(np.corrcoef(chroma_mean, _norm(profile))[0, 1])
            kk_n = (kk + 1.0) / 2.0
            k = {"pitch_class": pc, "mode": mode, "score": 0.0, "kk": kk}
            if has_chords:
                fit = chord_fit(k, chords, weights)
                bonus = 0.0
                if first_pc is not None and first_pc == pc:
                    bonus += 0.65          # le 1er accord est la tonique
                if major_pc is not None and major_pc == pc:
                    bonus += 0.35          # accord le plus frequent = tonique
                k["fit"] = fit
                k["bonus"] = bonus
                k["score"] = wc * kk_n + wf * fit + wt * bonus
            else:
                k["fit"] = 0.0
                k["bonus"] = 0.0
                k["score"] = kk_n
            results.append(k)

    results.sort(key=lambda k: k["score"], reverse=True)
    best = dict(results[0])
    best.pop("kk", None)
    best["name"] = key_name(best["pitch_class"], best["mode"])
    best["camelot"] = camelot(best["pitch_class"], best["mode"])
    best["alternatives"] = [
        {"name": key_name(k["pitch_class"], k["mode"]),
         "camelot": camelot(k["pitch_class"], k["mode"]),
         "score": round(k["score"], 4),
         "fit": round(k.get("fit", 0.0), 4)}
        for k in results[1:top + 1]]
    best["chord_aware"] = has_chords
    return best
