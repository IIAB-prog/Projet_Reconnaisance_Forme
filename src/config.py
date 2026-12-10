"""Paramètres communs du projet C5 (GTSRB)."""
from pathlib import Path
import datetime

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "modeles"
APP_DIR = ROOT / "app"
LOG_DIR = ROOT / "logs"

for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODELS_DIR, APP_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 48          # taille d'entrée du réseau (48 x 48)
SEED = 42              # graine aléatoire unique pour tout le projet
VAL_FRACTION = 0.15    # part des séquences (tracks) de chaque classe mise en validation
NUM_CLASSES = 43
CACHE_FILE = DATA_DIR / f"gtsrb_cache_{IMG_SIZE}.npz"

# Calcul : GPU NVIDIA si PyTorch CUDA est installé (voir installer_gpu.bat), sinon CPU
DEVICE = "auto"          # "auto" (GPU si disponible), "cuda" (GPU obligatoire) ou "cpu"
UTILISER_AMP = True      # précision mixte float16 sur GPU (entraînement plus rapide)
EPOQUES_GPU = 30         # époques par expérience sur GPU
EPOQUES_CPU = 15         # époques par expérience sur CPU (plus lent)

# Noms français des 43 classes (ordre des ClassId du GTSRB)
CLASSES_FR = [
    "Limitation de vitesse 20 km/h",                 # 0
    "Limitation de vitesse 30 km/h",                 # 1
    "Limitation de vitesse 50 km/h",                 # 2
    "Limitation de vitesse 60 km/h",                 # 3
    "Limitation de vitesse 70 km/h",                 # 4
    "Limitation de vitesse 80 km/h",                 # 5
    "Fin de limitation 80 km/h",                     # 6
    "Limitation de vitesse 100 km/h",                # 7
    "Limitation de vitesse 120 km/h",                # 8
    "Interdiction de dépasser",                      # 9
    "Interdiction de dépasser pour les plus de 3,5 t",  # 10
    "Priorité à la prochaine intersection",          # 11
    "Route prioritaire",                             # 12
    "Cédez le passage",                              # 13
    "Stop",                                          # 14
    "Circulation interdite à tout véhicule",         # 15
    "Interdit aux véhicules de plus de 3,5 t",       # 16
    "Sens interdit",                                 # 17
    "Danger (autres dangers)",                       # 18
    "Virage dangereux à gauche",                     # 19
    "Virage dangereux à droite",                     # 20
    "Succession de virages",                         # 21
    "Chaussée déformée",                             # 22
    "Chaussée glissante",                            # 23
    "Chaussée rétrécie par la droite",               # 24
    "Travaux",                                       # 25
    "Feux tricolores",                               # 26
    "Passage piétons",                               # 27
    "Endroit fréquenté par les enfants",             # 28
    "Débouché de cyclistes",                         # 29
    "Risque de neige ou de verglas",                 # 30
    "Passage d'animaux sauvages",                    # 31
    "Fin de toutes les interdictions",               # 32
    "Obligation de tourner à droite",                # 33
    "Obligation de tourner à gauche",                # 34
    "Direction obligatoire : tout droit",            # 35
    "Tout droit ou à droite",                        # 36
    "Tout droit ou à gauche",                        # 37
    "Contournement par la droite",                   # 38
    "Contournement par la gauche",                   # 39
    "Carrefour à sens giratoire",                    # 40
    "Fin d'interdiction de dépasser",                # 41
    "Fin d'interdiction de dépasser (plus de 3,5 t)",  # 42
]

# Noms courts (axes des figures)
CLASSES_COURT = [
    "20", "30", "50", "60", "70", "80", "fin 80", "100", "120",
    "dépass.", "dépass. 3,5t", "prio. inters.", "route prio.", "cédez",
    "stop", "circ. interd.", "3,5t interd.", "sens interd.", "danger",
    "virage G", "virage D", "virages", "ch. déformée", "glissant",
    "rétréc. D", "travaux", "feux", "piétons", "enfants", "cyclistes",
    "neige", "animaux", "fin interd.", "tourner D", "tourner G",
    "tout droit", "droit/D", "droit/G", "contourn. D", "contourn. G",
    "giratoire", "fin dépass.", "fin dépass. 3,5t",
]

assert len(CLASSES_FR) == NUM_CLASSES and len(CLASSES_COURT) == NUM_CLASSES


def journal(message: str) -> None:
    """Affiche un message et l'ajoute au fichier logs/progression.log (suivi de l'exécution)."""
    ligne = f"[{datetime.datetime.now():%H:%M:%S}] {message}"
    print(ligne, flush=True)
    with open(LOG_DIR / "progression.log", "a", encoding="utf-8") as f:
        f.write(ligne + "\n")
