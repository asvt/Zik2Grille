"""Entrée audio : fichier local ou URL (YouTube etc. via yt-dlp)."""
import os
import shutil
import subprocess
import tempfile

import numpy as np


def resolve_input(source: str, cache_dir: str | None = None, return_info: bool = False):
    """Chemin local de fichier audio. Télécharge l'URL si besoin.

    `return_info=True` renvoie (path, info) où `info` contient au minimum
    'title', 'artist', 'uploader', 'channel' et 'id' quand la source est une
    page YouTube (sinon un dict vide). Les métadonnées servent à mettre le
    VRAI titre / le nom du groupe en en-tête de la grille.
    """
    if os.path.exists(source):
        if not return_info:
            return source
        return source, _info_from_file(source)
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
    if not return_info:
        return path
    return path, {
        "title": info.get("title"),
        "artist": info.get("artist") or info.get("uploader") or info.get("channel"),
        "uploader": info.get("uploader"),
        "channel": info.get("channel"),
        "id": info.get("id"),
        "webpage_url": info.get("webpage_url") or source,
        "raw_title": info.get("title"),
    }


def _info_from_file(source: str) -> dict:
    """Métadonnées minimales pour un fichier local (titre = nom du fichier)."""
    import librosa
    base = os.path.splitext(os.path.basename(source))[0]
    info = {"title": base, "artist": None, "id": None, "path": source}
    try:  # tags ID3 éventuels (fournis par soundfile/audioread)
        tags = librosa.audiofile.__dict__  # pragma: no cover - simple garde-fou
    except Exception:
        tags = {}
    for mod in ("mutagen",):
        try:
            m = __import__(mod)
            f = m.File(source)
            if getattr(f, "title", None):
                info["title"] = str(f.title[0])
            if getattr(f, "artist", None):
                info["artist"] = str(f.artist[0])
        except Exception:
            pass
    return info


def load_audio(path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Charge l'audio en mono. MP3 : nécessite ffmpeg/audioread ou libsndfile >= 1.1."""
    import librosa
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None
