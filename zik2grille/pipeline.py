"""Orchestration complet : fichier/URL -> grille PDF/SVG/texte."""
import json
import os
import tempfile

import numpy as np


def make_grid(source, *, beats_per_bar=4, transpose=0, separate=False,
              stem_file=None, qualities=(" ", "m", "7"), out_dir=None,
              title=None, formats=("pdf", "svg", "txt"), bpm=None,
              key_override=None, two_pass=True):
    """Retourne un dict avec : title, key, bpm, bars (dataclasses), fichiers écrits."""
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "La librairie 'librosa' est requise. Installez-la avec :\n"
            "    pip install -r requirements.txt\n"
            "Si vous utilisez un Python portable, verifiez que c'est bien lui qui\n"
            "lance la commande :  python -c \"import librosa; print(librosa.__version__)\"")
    from .audio import resolve_input, load_audio
    from . import sep, key as keymod, recog as chordsmod, layout as grid

    path = resolve_input(source)
    y, sr = load_audio(path)

    # --- stem instrumental (optionnel) ---
    analysis_audio = y
    if stem_file:
        analysis_audio, sr = load_audio(stem_file, sr=sr)
    elif separate:
        analysis_audio, sr = sep.separate_no_vocals(y, sr)

    # --- tempo / beats ---
    tempo, beat_frames = librosa.beat.beat_track(y=analysis_audio, sr=sr)
    bpm_est = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if bpm is not None:
        bpm = float(bpm)
        # si le beat tracker a mal tourné, on reconstruit une grille au BPM donné
        if len(beat_times) < 2 or abs(bpm_est - bpm) > 0.15 * bpm:
            n_beats = int(np.ceil(len(analysis_audio) / sr * bpm / 60.0)) + 1
            beat_times = np.arange(n_beats) * 60.0 / bpm
    else:
        bpm = bpm_est

    # --- accords ---
    chords, times = chordsmod.recognize_chords(analysis_audio, sr, qualities)
    # (passe 1 : vocabulaire libre, sert surtout a inferer la tonalite)
    rms = librosa.feature.rms(y=analysis_audio, hop_length=2048)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=2048)

    # --- tonalité (sur l\'instrumental si séparation) ---
    chroma = chordsmod.compute_chroma(analysis_audio, sr)
    # UNE seule source de verite pour la tonalite, partagee entre le titre et
    # le vocabulaire d'accords (avant : deux detecteurs differents, d'ou des
    # grilles en « A majeur » affichees sous un titre « C majeur »).
    if key_override:
        from .theory import parse_key
        key_info = parse_key(key_override)
    else:
        key_info = keymod.select_key(chroma.mean(axis=1), chords,
                                     _durations(chords, times),
                                     first_chord=(_first_real_chord(chords, times)
                                                  or "__auto__"))
        if two_pass:
            chords, times = chordsmod.recognize_chords(
                analysis_audio, sr, qualities, key=key_info)
    if transpose:
        from .theory import NOTE_NAMES_SHARP
        key_info = _transpose_key(key_info, transpose)

    # --- mesures + répétitions ---
    bars = grid.build_bars(chords, times, beat_times,
                           beats_per_bar=beats_per_bar, energy=rms,
                           energy_times=rms_times)

    # --- titre ---
    if title is None:
        title = os.path.splitext(os.path.basename(path))[0].replace("_", " ").strip()

    out_dir = out_dir or tempfile.mkdtemp(prefix="zik2grille_out_")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, _slug(title))
    written = {}
    if "txt" in formats:
        p = base + ".txt"
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"{title}\n{key_info['name']} ({key_info['camelot']}) — {bpm:.0f} BPM\n\n")
            f.write(grid.bars_to_text(bars))
        written["txt"] = p
    if "svg" in formats:
        p = base + ".svg"
        grid.render_svg(bars, title, key_info, bpm, p)
        written["svg"] = p
    if "pdf" in formats:
        p = base + ".pdf"
        grid.render_pdf(bars, title, key_info, bpm, p)
        written["pdf"] = p

    # JSON (pour re-render / retouche)
    p = base + ".json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump({
            "title": title, "key": key_info, "bpm": bpm,
            "bars": [{"chords": b.chords, "repeats": b.repeats, "number": b.number} for b in bars],
        }, f, ensure_ascii=False, indent=2)
    written["json"] = p

    return {"title": title, "key": key_info, "bpm": bpm, "bars": bars, "files": written}


def _first_real_chord(chords, times=None, min_t=1.0):
    """Premier accord 'reel' : on ignore la foulée/le silence d'intro.

    Le premier accord detecte pendant la premiere seconde est presque
    toujours un artefact (silence, roulement de batterie, note tenue) ;
    l'utiliser comme tonique ferait basculer la tonalité.
    """
    if not chords:
        return None
    if times is not None and len(times) == len(chords):
        for ch, t in zip(chords, times):
            if t >= min_t:
                return ch
    return chords[0]


def _durations(chords, times, cap=8.0):
    """Duree de chaque accord (bornée) : sert de poids dans select_key.

    NE PAS passer `times` lui-meme : ce sont des horodatages absolus,
    et les derniers accords du morceau peseraient 200x plus que les
    premiers -> tonalité faussee vers la fin du morceau.
    """
    if not chords or times is None or len(times) != len(chords) or len(chords) < 2:
        return None
    import numpy as _np
    ends = list(times[1:]) + [float(times[-1]) + 1.0]
    d = [min(max(e - t, 0.1), cap) for t, e in zip(times, ends)]
    return _np.asarray(d, dtype=float)


def _transpose_key(key_info, steps):
    from .theory import NOTE_NAMES_SHARP, camelot
    pc = (key_info["pitch_class"] + steps) % 12
    mode = key_info["mode"]
    t = NOTE_NAMES_SHARP[pc]
    return {"pitch_class": pc, "mode": mode, "score": key_info["score"],
            "name": f"{t} {'majeur' if mode == 'major' else 'mineur'}",
            "camelot": camelot(pc, mode)}


def _slug(s):
    keep = "-".join(ch for ch in s.lower() if ch.isalnum() or ch in "-_")
    return keep or "grille"
