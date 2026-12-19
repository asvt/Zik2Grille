"""Séparation des pistes (stems) : démos, vocal /伴奏 pour améliorer la reconnaissance.

Deux options :
  1. demucs (pip install demucs)  -> utilisé automatiquement si installé.
  2. UVR (interface graphique)    -> UVR n'a pas de CLI officiel ; on peut passer
     le stem instrumental exporté depuis UVR avec --stem-mon-fichier.
     (Les modèles MDX/VR d'UVR et de demucs sont équivalents en pratique.)
"""
import os
import tempfile


def demucs_available() -> bool:
    try:
        import demucs.separate  # noqa
        return True
    except Exception:
        return False


def separate_no_vocals(y, sr: int, workdir: str | None = None):
    """Sépare le morceau et retourne le stem 'sans voix' (le meilleur pour les accords).
    Retourne (audio_mono, sr) ou (y, sr) si demucs indisponible."""
    if not demucs_available():
        return y, sr
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.separate import main as demucs_main

    workdir = workdir or tempfile.mkdtemp(prefix="zik2grille_sep_")
    in_wav = os.path.join(workdir, "in.wav")
    sf.write(in_wav, y, sr)
    demucs_main(["-n", "htdemucs", "-o", os.path.join(workdir, "out"),
                 "--two-stems", "vocals", in_wav])
    sep_dir = os.path.join(workdir, "out", "htdemucs", os.path.basename(in_wav)[:-4])
    no_vocals = os.path.join(sep_dir, "no_vocals.wav")
    if os.path.exists(no_vocals):
        y2, sr2 = sf.read(no_vocals, always_2d=True)
        return y2.mean(axis=1).astype(np.float32), sr2
    return y, sr
