"""Orchestration complet : fichier/URL -> grille PDF/SVG/texte."""
import json
import os
import tempfile

import numpy as np


def make_grid(source, *, beats_per_bar=4, transpose=0, separate=False,
              stem_file=None, qualities=(" ", "m", "7"), out_dir=None,
              title=None, formats=("pdf", "svg", "txt"), bpm=None,
              key_override=None, two_pass=True, artist=None,
              grid="auto", max_chords=5):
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
    from .layout import Bar as grid_Bar

    from .meta import extract_meta
    path, info = resolve_input(source, return_info=True)
    meta = extract_meta(info, path, title=title, artist=artist)
    title = meta.get("title")
    artist = meta.get("artist") or ""
    y, sr = load_audio(path)

    # --- stem instrumental (optionnel) ---
    analysis_audio = y
    if stem_file:
        analysis_audio, sr = load_audio(stem_file, sr=sr)
    elif separate:
        analysis_audio, sr = sep.separate_no_vocals(y, sr)

    # --- on retire la foulée / le silence de debut (source d'erreurs :
    #     les accords "fantomes" de l'intro faussent la tonalite) ---
    analysis_audio, sr = _trim_silence(analysis_audio, sr)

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
        _durs = _durations(chords, times)
        key_info = keymod.select_key(chroma.mean(axis=1), chords, _durs,
                                     first_chord=_first_real_chord(chords, times),
                                     last_chord=_last_real_chord(chords, times))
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

    # --- grille compacte (peu d'accords distincts) ---
    distinct = _distinct_chords(bars)
    compact = (grid == "compact") or (grid == "auto" and 0 < len(distinct) <= max_chords)
    if compact:
        bars = _compact_bars(bars, distinct)

    # --- rendu ---

    out_dir = out_dir or tempfile.mkdtemp(prefix="zik2grille_out_")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, _slug(title))
    written = {}
    if "txt" in formats:
        p = base + ".txt"
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"{title}\n")
            if artist:
                f.write(f"{artist}\n")
            f.write(f"{key_info['name']} ({key_info['camelot']}) — {bpm:.0f} BPM\n\n")
            f.write(grid.bars_to_text(bars))
        written["txt"] = p
    if "svg" in formats:
        p = base + ".svg"
        grid.render_svg(bars, title, key_info, bpm, p, artist=artist, chords=distinct)
        written["svg"] = p
    if "pdf" in formats:
        p = base + ".pdf"
        grid.render_pdf(bars, title, key_info, bpm, p, artist=artist, chords=distinct)
        written["pdf"] = p

    # JSON (pour re-render / retouche)
    p = base + ".json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump({
            "title": title, "artist": artist, "key": key_info, "bpm": bpm,
            "compact": compact, "chords": distinct,
            "bars": [{"chords": b.chords, "repeats": b.repeats, "number": b.number} for b in bars],
        }, f, ensure_ascii=False, indent=2)
    written["json"] = p

    return {"title": title, "artist": artist, "key": key_info, "bpm": bpm,
            "bars": bars, "files": written, "compact": compact, "chords": distinct}


def _trim_silence(y, sr, hop=2048, min_frac=0.10):
    """Coupe la foulée/silence du debut et de la fin.

    Une intro silencieuse produit des "accords" fantomes qui contaminent
    a la fois le chroma (tonalite) et la liste des accords.
    """
    try:
        import librosa
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        if not len(rms):
            return y, sr
        thr = max(min_frac * float(rms.max()), 1e-4)
        idx = np.where(rms >= thr)[0]
        if not len(idx):
            return y, sr
        a = int(max(0, idx[0] * hop - hop)) / float(sr)
        b = int(min(len(y) / hop, idx[-1] * hop + 2 * hop)) / float(sr)
        if a < 0.4 and (len(y) / sr - b) < 0.4:
            return y, sr                      # deja propre
        if (b - a) < 20.0:
            return y, sr                      # trop court : on ne touche a rien
        y2 = y[int(a * sr):int(b * sr)]
        return (y2 if len(y2) > sr * 10 else y), sr
    except Exception:
        return y, sr


def _distinct_chords(bars):
    """Accords distincts, par ordre de premiere apparition."""
    seen = []
    for b in bars:
        for ch in b.chords:
            if ch and ch not in seen:
                seen.append(ch)
    return seen


def _compact_bars(bars, distinct):
    """Grille "peu d'accords" : on n'affiche que la boucle, sans l'inventer.

    Quand un morceau ne tourne que sur 4 accords, repeter ces accords mesure
    par mesure est une DEVINETTE (on ne sait pas ou ils reviennent). On affiche
    donc la boucle une seule fois, et le nombre de mesures est indique.
    """
    n = len(bars)
    out = []
    for i, ch in enumerate(distinct):
        b = grid_Bar(number=i + 1, chords=[ch], repeats=1, beats=4.0, start=float(i))
        out.append(b)
    # le nombre de mesures est conserve dans le 1er accord (note de bas de page)
    if out:
        out[0].note = f"boucle de {len(distinct)} accords — {n} mesures"
    return out


def _last_real_chord(chords, times=None):
    """Dernier accord "reel" (on ignore la sortie qui s'efface)."""
    if not chords:
        return None
    if times is not None and len(times) == len(chords):
        end = float(times[-1])
        tail = [ch for ch, t in zip(chords, times) if t < end - 2.0]
        if tail:
            return tail[-1]
    return chords[-1]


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
