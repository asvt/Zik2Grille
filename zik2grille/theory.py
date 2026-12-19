"""Théorie musicale de base : noms de notes, tonalités, Camelot."""

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Distance sur le cercle des quintes (utile pour les transitions d'accords)
CIRCLE_OF_FIFTHS = ["C", "G", "D", "A", "E", "B", "F#", "C#", "Ab", "Eb", "Bb", "F"]

CAMELOT_MAJOR = {
    "C": "8B", "G": "3B", "D": "10B", "A": "5B", "E": "12B", "B": "7B",
    "F#": "2B", "C#": "9B", "Ab": "4B", "Eb": "11B", "Bb": "6B", "F": "1B",
}
CAMELOT_MINOR = {
    "Am": "8A", "Em": "3A", "Bm": "10A", "F#m": "6A", "C#m": "11A", "G#m": "1A",
    "D#m": "8A", "A#m": "3A", "Fm": "4A", "Cm": "9A", "Gm": "2A", "Dm": "7A",
}

MINOR_PREFER_FLAT = {"F", "C", "G", "D#", "A#", "G#"}  # simple heuristic


def tonic_spelling(pitch_class: int, mode: str) -> str:
    if mode == "minor" and pitch_class in (1, 3, 6, 8, 10):
        return NOTE_NAMES_FLAT[pitch_class]
    return NOTE_NAMES_SHARP[pitch_class]


def key_name(pitch_class: int, mode: str) -> str:
    t = tonic_spelling(pitch_class, mode)
    return f"{t} {'majeur' if mode == 'major' else 'bémol mineur'}".replace("bémol", "") if False else (
        f"{t} majeur" if mode == "major" else f"{t} mineur"
    )


def camelot(pitch_class: int, mode: str) -> str:
    """Roue de Camelot standard (Mixed In Key)."""
    pc = pitch_class % 12
    if mode == "major":
        return ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"][pc]
    return ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"][pc]
