"""Test de bout en bout sur un morceau synthétique C - G - Am - F."""
import os
import tempfile

import numpy as np
import pytest

from zik2grille import chords as chords_mod
from zik2grille import grid as grid_mod
from zik2grille import key as key_mod
from zik2grille import pipeline


def synth_progression(sr=22050, bpm=100):
    """Génère 8 mesures de C - G - Am - F (noires) + batterie click pour le tempo."""
    beat = 60.0 / bpm
    chord_dur = 4 * beat
    chords = [
        ("C",  [48, 52, 55, 60]),
        ("G",  [43, 47, 50, 55]),
        ("Am", [45, 48, 52, 57]),
        ("F",  [41, 45, 48, 53]),
    ]
    n_bars = 8
    total = chord_dur * 4 * n_bars
    y = np.zeros(int(total * sr) + sr, dtype=np.float32)

    def tone(freq, t0, dur, amp=0.25):
        n0, n1 = int(t0 * sr), int((t0 + dur) * sr)
        t = np.arange(n1 - n0) / sr
        env = np.minimum(1.0, np.minimum(t / 0.02, (dur - t) / 0.05))
        wave = (np.sin(2 * np.pi * freq * t)
                + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
                + 0.25 * np.sin(2 * np.pi * 3 * freq * t))
        y[n0:n1] += (amp * env * wave).astype(np.float32)

    t = 0.0
    for bar in range(n_bars):
        for i, (name, midis) in enumerate(chords):
            t0 = t + i * chord_dur
            for m in midis:
                tone(440.0 * 2 ** ((m - 69) / 12), t0, chord_dur)
        # click sur chaque temps pour le beat tracking
        for b in range(4):
            n0 = int((t + b * beat) * sr)
            y[n0:n0 + 200] += 0.3
        t += 4 * chord_dur
    return y, sr


def test_key_and_chords():
    y, sr = synth_progression()
    chroma = chords_mod.compute_chroma(y, sr)
    k = key_mod.detect_key(chroma)  # accepte vecteur 12 ou matrice 12 x temps
    assert k["mode"] == "major"
    assert k["pitch_class"] == 0  # Do majeur sur C - G - Am - F
    assert k["camelot"] == "8B"

    names, times = chords_mod.recognize_chords(y, sr, qualities=(" ", "m", "7"))
    assert names[0] == "C"
    # la boucle C - G - Am - F doit apparaître dans les premiers accords
    assert names[:4] == ["C", "G", "Am", "F"]


def test_grid_and_render():
    import soundfile as sf
    y, sr = synth_progression()
    tmpdir = tempfile.mkdtemp(prefix="zik2test_")
    wav = os.path.join(tmpdir, "test_song.wav")
    sf.write(wav, y, sr)
    res = pipeline.make_grid(wav, title="Test", out_dir=tmpdir,
                             bpm=100, formats=("txt", "json"))
    assert len(res["bars"]) >= 4
    assert all(os.path.exists(p) for p in res["files"].values())
    txt = open(res["files"]["txt"], encoding="utf-8").read()
    assert "C" in txt and "Test" in txt
    assert res["key"]["pitch_class"] == 0
