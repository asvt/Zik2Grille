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
