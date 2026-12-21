"""Backend chordino : algorithme QM Chordino (creation/demucs)."""
import os
import numpy as np

WAV = os.environ.get("ZIK2_CHORD_WAV", "chordino_chroma.wav")


def _chroma_cq(chordino, y, sr):
    from chordino import features as F
    for kwargs in ({"sample_rate": sr}, {"fs": sr}, {}):
        try:
            return F.chroma_cq(y, **kwargs)
        except TypeError:
            continue
    return F.chroma_cq(y)


def analyze(source_audio, bpm=None, **kwargs):
    """Renvoie (chords, beat_frames) ou leve une exception si indisponible."""
    import librosa
    import chordino
    from chordino import features as F

    path = WAV if os.path.exists(WAV) else source_audio
    y, sr = librosa.load(path, sr=22050, mono=True)
    y = y.astype(np.float32)

    beats = None
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="frames")
        bpm = float(np.atleast_1d(tempo)[0])
    except Exception:
        pass

    chroma = _chroma_cq(chordino, y, sr)
    if chroma.ndim == 1:
        chroma = chroma.reshape(12, -1)

    viterbi_path = F.chord_viterbi_decoding(chroma)
    labels = F.chord_label_from_viterbi_path(viterbi_path)

    try:
        from chordino import postprocess
        labels = postprocess.smooth_chords(labels, max_duration=4)
    except Exception:
        pass

    n = min(len(labels), chroma.shape[1])
    chords = labels[:n]

    frame_chord = []
    for i, c in enumerate(chords):
        frame_chord.append(("N" if c in ("N", "#") else c, i))
    times = np.arange(n, dtype=float) * (sr / 22050.0)
    return {"chords": chords, "labels": chords, "times": times,
            "bpm": bpm, "beats": beats}, chords
