# Ce fichier permet à pytest de trouver le paquet zik2grille/
# quand il est lancé depuis la racine du dépôt (CI comme en local).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
