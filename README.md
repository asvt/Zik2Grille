# 🎸 Zik2Grille

Génère automatiquement des **grilles d'accords de guitare** (comme celle de
*Meredith Brooks – Bitch*) à partir d'un morceau : fichier **MP3/WAV** ou lien
**YouTube**.

Sorties : **PDF** (grille mise en page comme l'exemple), **SVG** (éditable dans
Inkscape), **TXT** et **JSON**. Chaque grille indique la **tonalité** (+ code
**Camelot**, comme dans l'outil mashup d'UVR) et le **BPM**.

## Fonctionnement

1. **Entrée audio** — fichier local ou téléchargement via `yt-dlp`.
2. **Séparation optionnelle des stems** — via `demucs` (les modèles sont
   équivalents à ceux d'UVR) : on analyse de préférence la piste *sans voix*,
   ce qui améliore nettement la détection. Vous pouvez aussi exporter un stem
   instrumental depuis **UVR** et le passer avec `--stem`.
3. **Tempo & downbeats** — `librosa.beat.plp`.
4. **Reconnaissance d'accords** — chromagramme CQT + templates d'accords
   (maj, min, 7, maj7, sus4) + lissage de **Viterbi** avec pénalités de
   transition sur le cercle des quintes.
5. **Tonalité** — profils de Krumhansl-Schmuckler (équivalent de la détection
   de tonalité d'UVR) + conversion Camelot.
6. **Grille** — regroupement par mesures, détection des **mesures répétées
   (×2, ×3…)**, découpe des silences d'intro/outro, rendu PDF/SVG/TXT.

> ⚠️ La reconnaissance d'accords automatique n'est jamais parfaite (surtout sur
> des mixes denses). Considérez la grille comme une **première ébauche** à
> corriger à l'oreille — c'est déjà très gain de temps. Pour de meilleurs
> résultats : cochez `--separate` (demucs) ou passez un stem UVR avec `--stem`.

## Installation

```bash
git clone https://github.com/<votre-compte>/Zik2Grille.git
cd Zik2Grille
python -m venv .venv
.venv\Scripts\activate   # Windows   (ou: source .venv/bin/activate)
pip install -r requirements.txt
# recommandé : pip install demucs   (séparation des stems)
```

`ffmpeg` est utile pour les MP3 et les liens YouTube (`winget install ffmpeg`).

## Utilisation

### Ligne de commande

```bash
# Depuis un MP3 local
python -m zik2grille chanson.mp3 -o grille.pdf --separate

# Depuis YouTube (nécessite yt-dlp + ffmpeg)
python -m zik2grille "https://www.youtube.com/watch?v=xxxx" -o grille.pdf

# Depuis un stem instrumental exporté avec UVR
python -m zik2grille chanson.mp3 --stem chanson_(Instrumental).wav -o grille.pdf

# Tout en 4/4, transposé d'une demie (Bb -> A, plus guitare-friendly)
python -m zik2grille chanson.mp3 --transpose -1 --bpb 4
```

Options : `--bpb` (temps/mesure, défaut 4), `--transpose` (demies),
`--qualities maj,min7,maj7,sus4`, `--separate`, `--stem`,
`--formats pdf,svg,txt,json`, `-o/--out`.

### Interface web

```bash
python -m zik2grille.webui 8000
# -> http://127.0.0.1:8000  (glisser-déposer un MP3 ou coller une URL YouTube)
```

## Structure du projet

```
zik2grille/
  audio.py     entrée fichier/URL (yt-dlp)
  sep.py       séparation de stems (demucs / stems UVR)
  key.py       détection de tonalité + Camelot
  chords.py    chroma + templates + Viterbi
  grid.py      mesures, répétitions, rendu PDF/SVG/TXT
  pipeline.py  orchestration
  cli.py       CLI
  webui.py     interface web stdlib
tests/         test de bout en bout sur audio synthétique
```

## Idées d'évolution

- Détection de structure (couplet/refrain/pont) et d'en-têtes de sections.
- Affichage rythmique des accords (croches, barrés) directement dans les cases.
- Export **chordpro / Ultimate Guitar** et import de grilles existantes pour correction.
- API REST + déploiement sur un serveur (ou GitHub Actions pour les morceaux de démo).

## Licence

MIT
