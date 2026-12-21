"""CLI :  python -m zik2grille <fichier.mp3|URL> [options]"""
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="zik2grille",
        description="Génère une grille d'accords de guitare (PDF/SVG/TXT) depuis un morceau (MP3, WAV, URL YouTube...).")
    p.add_argument("source", help="Fichier audio local ou URL (YouTube...)")
    p.add_argument("-o", "--out-dir", default=".", help="Dossier de sortie (défaut: cwd)")
    p.add_argument("--title", default=None, help="Titre affiché sur la grille")
    p.add_argument("--bpb", type=int, default=4, dest="beats_per_bar", help="Tempos par mesure (défaut 4)")
    p.add_argument("--transpose", type=int, default=0, help="Transposition en demi-tons (ex: -2)")
    p.add_argument("--separate", action="store_true",
                   help="Séparer les stems (demucs) pour une meilleure reconnaissance")
    p.add_argument("--stem", default=None, help="Chemin d'un stem instrumental exporté depuis UVR")
    p.add_argument("--qualities", default="maj,min",
                   help="Qualités d'accords: maj,min7,maj7,sus4 (séparées par des virgules)")
    p.add_argument("--formats", default="pdf,svg,txt", help="Formats de sortie: pdf,svg,txt")
    p.add_argument("--key", default=None,
                   help="Force la tonalité (ex: Bm, F#, Db). Évite les erreurs de détection.")
    p.add_argument("--bpm", type=float, default=None, help="Force le tempo si la détection se trompe")
    args = p.parse_args(argv)

    qmap = {"maj": " ", "min": "m", "min7": "7", "maj7": "maj7", "sus4": "sus4"}
    try:
        qualities = tuple(qmap[q] for q in args.qualities.split(",") if q in qmap)
    except KeyError:
        print(f"Qualités inconnues. Choix: {', '.join(qmap)}", file=sys.stderr)
        return 2

    from .pipeline import make_grid
    kwargs = dict(beats_per_bar=args.beats_per_bar,
                  transpose=args.transpose, separate=args.separate,
                  stem_file=args.stem, qualities=qualities,
                  out_dir=args.out_dir, title=args.title,
                  formats=tuple(args.formats.split(",")),
                  bpm=args.bpm)
    if args.key:
        kwargs["key_override"] = args.key
    try:
        res = make_grid(args.source, **kwargs)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"\n=== {res['title']} ===")
    print(f"Tonalité : {res['key']['name']} ({res['key']['camelot']} Camelot) — {res['bpm']:.0f} BPM\n")
    from .layout import bars_to_text
    print(bars_to_text(res["bars"]))
    print("\nFichiers générés :")
    for k, v in res["files"].items():
        print(f"  [{k}] {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
