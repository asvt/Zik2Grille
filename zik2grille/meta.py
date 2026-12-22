# -*- coding: utf-8 -*-
"""Extraction du titre et de l'artiste d'un morceau.

Ordre de confiance :
  1. un --title / --artist passe explicitement (gere par le pipeline) ;
  2. les champs YouTube (title, artist, uploader) ;
  3. la description de la video ("Apprends a jouer Creep de Radiohead") ;
  4. le nom du fichier local ("Radiohead - Creep.mp3").

Le titre brut des videos YouTube contient souvent des mots-outils
("Creep - Radiohead (Official Video) [HQ]", "Creep (Guitar Lesson)") :
ils sont nettoyes pour ne garder que le titre du morceau.
"""
from __future__ import annotations

import os
import re

# Mots-outils : on les retire en queue de titre (et eventuellement tout ce qui
# suit, s'il s'agit d'une mention entre crochets/parentheses).
_SUFFIXES = [
    "guitar tutorial", "guitar lesson", "guitar cover", "guitar playthrough",
    "guitar tab", "guitar version", "guitar karaoke",
    "piano tutorial", "piano cover", "piano lesson", "piano version",
    "bass cover", "bass tutorial", "drum cover", "ukulele tutorial",
    "accordion tutorial", "violin cover", "sax cover", "flute cover",
    "tutorial", "lesson", "lecon", "cours", "cover", "karaoke",
    "playthrough", "play-along", "play along", "backing track",
    "official video", "official audio", "official music video",
    "officielle", "clip officiel", "video officielle",
    "lyric video", "lyrics", "visualizer", "remastered",
    "remaster", "remix", "extended", "hd", "hq", "4k", "8k",
    "version originale", "original version", "original",
]
_SUFFIX_RE = re.compile(
    r"[\s\-\(\[\{\u2013\u2014]*\b(?:" + "|".join(re.escape(s) for s in _SUFFIXES) + r")\b[\s\-\)\]\}]*$",
    re.IGNORECASE)

_BRACKETS_RE = re.compile(r"[\(\[\{][^\)\]\}]{0,80}[\)\]\}]")
_JUNK_WORDS = {"guitar", "tutorial", "lesson", "cover", "official", "video",
               "audio", "clip", "hd", "hq", "4k", "lyrics", "karaoke",
               "version", "music", "tab", "pro", "chords", "accord", "accords",
               "grille", "grid", "cours", "lecon", "tutoriel", "tuto"}


def _split_parts(t: str):
    return [p.strip() for p in re.split(r"\s+[-\u2013\u2014|:]\s+", t.strip()) if p.strip()]


def _is_junky(part: str) -> bool:
    words = part.lower().split()
    return any(w in _JUNK_WORDS for w in words)


def clean_title(raw: str, artist: str = "") -> str:
    """Nettoie un titre YouTube : retire mentions entre crochets et mots-outils.

    `artist` (nom du groupe, canal YouTube) sert de repere : dans
    "Meredith Brooks - Bitch" la partie qui correspond a l'artiste disparait
    du titre, donc il reste "Bitch".
    """
    if not raw:
        return ""
    t = re.sub(r"https?://\S+", " ", raw)
    t = _BRACKETS_RE.sub(" ", t)
    a = (artist or "").strip().lower()
    parts = _split_parts(t)
    if len(parts) >= 2:
        chosen = None
        if a:                                  # 1. on connait l'artiste : on l'ote
            for i, p in enumerate(parts):
                pl = p.lower()
                if pl == a or a in pl or pl in a:
                    chosen = " ".join(parts[:i] + parts[i + 1:])
                    break
        if chosen is None:                     # 2. sans repere, la partie la moins
            for i, p in enumerate(parts):      #    "junk" disparaît
                if _is_junky(p) and not _is_junky(" ".join(parts[:i] + parts[i + 1:])):
                    chosen = " ".join(parts[:i] + parts[i + 1:])
                    break
        if chosen is None and all(len(p.split()) <= 4 for p in parts[1:]) \
                and not _is_junky(parts[0]):
            chosen = parts[0]                  # 3. "Creep - Radiohead" -> "Creep"
        if chosen:
            t = chosen
    t = t.strip(" -\u2013\u2014|_")
    changed = True
    while changed:                      # retire les mots-outils empiles
        changed = False
        m = _SUFFIX_RE.search(t)
        if m and m.start() > 0:
            t = t[:m.start()].strip(" -\u2013\u2014|_")
            changed = True
    t = re.sub(r"\s{2,}", " ", t).strip(" -\u2013\u2014|_")
    return t or raw.strip()          # si tout a disparu, on retombe sur le brut


# "Apprends a jouer Creep de Radiohead", "Learn to play Creep by Radiohead"
_DESC_PATTERNS = [
    re.compile(r"(?:learn|appren\w*|tuto\w*|how\s+to)\s+(?:(?:you|vous|to|a|à)\s+)*"
               r"(?:play|jouer|playing)\s+[\"'\u00ab\u201c]?(?P<title>[^\"'\u00bb\u201d\n]{2,80}?)[\"'\u00bb\u201d]?\s+"
               r"(?:by|de|par|of|-|\u2013)\s+(?P<artist>[A-Za-z0-9&' .,\-]{2,60})", re.IGNORECASE),
    re.compile(r"(?:titre|song|title|chanson|piece|morceau)\s*[:\-]\s*"
               r"[\"'\u00ab\u201c]?(?P<title>[^\"'\u00bb\u201d\n]{2,80}?)[\"'\u00bb\u201d]?\s*"
               r"(?:par|by|de|-|\u2013)\s*(?P<artist>[A-Za-z0-9&' .,\-]{2,60})", re.IGNORECASE),
]


def _from_description(desc: str):
    if not desc:
        return None, None
    for pat in _DESC_PATTERNS:
        m = pat.search(desc)
        if m:
            return clean_title(m.group("title").strip(" -\u2013\u2014\t")), \
                m.group("artist").strip(" -\u2013\u2014\t.,")
    # hashtags : "#Creep #Radiohead #EasyGuitarLesson" -> titre + artiste
    tags = re.findall(r"#(\w+)", desc)
    if len(tags) >= 2 and not any(t.lower() in _JUNK_WORDS for t in tags[:2]):
        return tags[0], tags[1]
    return None, None


_CHANNEL_NOISE = {"topic", "vevo", "official", "officiel", "officielle", "videos",
                  "music", "records", "ptv ltd", "pty ltd", "ltd", "inc"}


def _clean_artist(raw: str) -> str:
    """'Oasis - Topic' -> 'Oasis' ; 'Vevo' / 'Topic' -> '' (ce ne sont pas des groupes)."""
    a = (raw or "").strip()
    if not a or a.lower() in _CHANNEL_NOISE:
        return ""
    parts = [p.strip() for p in re.split(r"\s+[-\u2013\u2014|:]\s+", a)]
    while len(parts) > 1 and parts[-1].lower() in _CHANNEL_NOISE:
        parts.pop()
    out = " ".join(parts).strip(" -\u2013\u2014|:")
    return "" if out.lower() in _CHANNEL_NOISE else out


def from_youtube(info):
    """Titre/artiste depuis un dictionnaire yt-dlp."""
    if not info:
        return {}
    raw = info.get("title") or ""
    artist = _clean_artist(info.get("artist") or info.get("creator") or info.get("uploader"))
    title = clean_title(raw, artist)
    desc_title, desc_artist = _from_description(info.get("description") or "")
    # la description fait foi si elle est plus propre que le titre YouTube
    if desc_title and len(desc_title) < len(title):
        title = desc_title
    artist = desc_artist or artist
    if artist and artist.lower() in title.lower():
        title = re.sub(re.escape(artist), "", title, flags=re.IGNORECASE).strip(" -\u2013\u2014|_")
    return {"title": title or clean_title(raw), "artist": artist}


def from_filename(path: str):
    """Titre/artiste depuis un nom de fichier ('Artiste - Titre.mp3')."""
    name = os.path.splitext(os.path.basename(path or ""))[0]
    if not name:
        return {}
    if "-" not in name and name.replace("_", "").isalnum():
        # identifiant video brut (0A_YdZBgxPE...) : rien d'exploitable
        return {"title": name.replace("_", " ").strip()}
    parts = re.split(r"\s+[-\u2013\u2014]\s+", name, maxsplit=1)
    if len(parts) == 2:
        return {"artist": clean_title(parts[0]), "title": clean_title(parts[1])}
    return {"title": clean_title(name)}


def extract_meta(info=None, path: str = "", *, title=None, artist=None):
    """Fusionne toutes les sources ; les parametres explicites gagnent."""
    meta = dict(from_filename(path))
    yt = from_youtube(info)
    for k in ("title", "artist"):
        if yt.get(k):
            meta[k] = yt[k]
    if title:
        meta["title"] = clean_title(title, meta.get("artist") or artist or "")
    if artist:
        meta["artist"] = artist.strip()
    meta.setdefault("title", "Sans titre")
    meta["artist"] = (meta.get("artist") or "").strip()
    return meta
