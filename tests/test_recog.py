"""Tests de reconnaissance : vocabulaire diatonique + Viterbi sur audio synthetique."""
import numpy as np

from zik2grille import recog


def _tone(f, dur, sr, amp=1.0):
    t = np.linspace(0, dur, int(dur * sr), False)
    y = np.zeros_like(t)
    for k in range(1, 7):
        y = y + amp / (k ** 1.2) * np.sin(2 * np.pi * (f * k) * t)
    return y


def _chord(fs, dur, sr):
    y = np.zeros(int(dur * sr))
    for f in fs:
        y = y + _tone(f, dur, sr, 1.0 / len(fs))
    return y


def _synth(prog, sr=22050, bpm=100):
    beat = 60.0 / bpm
    y = np.concatenate([_chord(fs, 4 * beat, sr) for _, fs in prog])
    return y / np.max(np.abs(y)) * 0.7


def test_vocab_majeur_contient_les_accords_diatoniques():
    vecs = recog._diatonic_dict(0, "major")  # do,C
    for name in ("C", "Dm", "Em", "F", "G", "Am", "Bdim"):
        assert name in vecs, name


def test_vocab_mineur_contient_les_accords_diatoniques():
    vecs = recog._diatonic_dict(9, "minor")  # la
    for name in ("Am", "Bdim", "C", "Dm", "Em", "F", "G"):
        assert name in vecs, name


def test_detection_tonalite_et_accords_progression_synthetique():
    prog = [("Bm", [246.94, 293.66, 369.99]), ("G", [196.0, 246.94, 293.66]),
            ("D", [293.66, 369.99, 440.0]), ("A", [220.0, 277.18, 329.63])]
    sr = 22050
    y = _synth(prog * 2, sr)
    ch, times = recog.recognize_chords(y, sr)
    ch = [str(c) for c in ch]
    attendu = ["Bm", "G", "D", "A"] * 2
    ok = 0
    for i, exp in enumerate(attendu):
        t = i * 2.4 + 1.2
        m = (times > t - 1.0) & (times < t + 1.0)
        lab, cnt = np.unique(np.array(ch)[m], return_counts=True)
        ok += int(lab[cnt.argmax()] == exp)
    assert ok >= 7, (ok, ch)
