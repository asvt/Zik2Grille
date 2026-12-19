"""Entrée audio : fichier local ou URL (YouTube etc. via yt-dlp)."""
import os
import shutil
import subprocess
import tempfile

import numpy as np


def resolve_input(source: str, cache_dir: str | None = None) -> str:
    """Retourne un chemin local de fichier audio. Télécharge l'URL si besoin."""
    if os.path.exists(source):
        return source
    # URL -> téléchargement yt-dlp (audio uniquement)
    import yt_dlp  # import différé : optionnel si tout est en local

    tmpdir = cache_dir or tempfile.mkdtemp(prefix="zik2grille_")
    opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(tmpdir, "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    # conversion en wav si ffmpeg disponible
    if shutil.which("ffmpeg"):
        opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": 0,
        }]
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        path = ydl.prepare_filename(info)
    if not os.path.exists(path) and shutil.which("ffmpeg"):
        path = os.path.splitext(path)[0] + ".wav"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Téléchargement échoué pour {source}")
    return path


def load_audio(path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Charge l'audio en mono. MP3 : nécessite ffmpeg/audioread ou libsndfile >= 1.1."""
    import librosa
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None
