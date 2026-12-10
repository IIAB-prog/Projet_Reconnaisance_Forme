"""Téléchargement, mise en cache, découpage et augmentation des données GTSRB."""
from pathlib import Path
import json

import numpy as np
from PIL import Image

from .config import (CACHE_FILE, DATA_DIR, IMG_SIZE, NUM_CLASSES, RESULTS_DIR,
                     SEED, VAL_FRACTION, journal)


# ---------------------------------------------------------------------------
# 1. Téléchargement et mise en cache (images redimensionnées en 48 x 48)
# ---------------------------------------------------------------------------
def _echantillons_torchvision(split: str):
    """Liste (chemin, classe) fournie par torchvision.datasets.GTSRB (télécharge si besoin)."""
    from torchvision.datasets import GTSRB
    ds = GTSRB(root=str(DATA_DIR), split=split, download=True)
    return [(str(p), int(c)) for p, c in ds._samples]


def _charger_et_redimensionner(chemin: str):
    """Ouvre une image, la convertit en RGB et la redimensionne en IMG_SIZE x IMG_SIZE (bilinéaire)."""
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        taille = im.size  # (largeur, hauteur) d'origine
        im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8), taille


def construire_cache(forcer: bool = False) -> dict:
    """Charge tout le GTSRB une fois, en 48 x 48, et le garde dans data/gtsrb_cache_48.npz."""
    if CACHE_FILE.exists() and not forcer:
        journal(f"Cache trouvé : {CACHE_FILE.name}")
        return charger_cache()

    resultat = {}
    for split in ("train", "test"):
        journal(f"Téléchargement / lecture du jeu GTSRB '{split}'...")
        echantillons = _echantillons_torchvision(split)
        n = len(echantillons)
        X = np.empty((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        y = np.empty(n, dtype=np.int64)
        tailles = np.empty((n, 2), dtype=np.int32)
        sequences = np.full(n, -1, dtype=np.int64)
        for i, (chemin, classe) in enumerate(echantillons):
            X[i], tailles[i] = _charger_et_redimensionner(chemin)
            y[i] = classe
            if split == "train":
                # nom de fichier : <séquence>_<image>.ppm ; une séquence = 30 vues du même panneau réel
                sequences[i] = int(Path(chemin).name.split("_")[0])
            if (i + 1) % 5000 == 0:
                journal(f"  {split} : {i + 1}/{n} images lues")
        resultat[f"X_{split}"] = X
        resultat[f"y_{split}"] = y
        resultat[f"tailles_{split}"] = tailles
        resultat[f"sequences_{split}"] = sequences
        journal(f"  {split} : {n} images")

    np.savez_compressed(CACHE_FILE, **resultat)
    journal(f"Cache enregistré : {CACHE_FILE}")
    return resultat


def charger_cache() -> dict:
    with np.load(CACHE_FILE) as d:
        return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------
# 2. Découpage train / validation PAR SÉQUENCE (pas d'image quasi identique des deux côtés)
# ---------------------------------------------------------------------------
def decouper_par_sequence(y: np.ndarray, sequences: np.ndarray,
                          fraction_val: float = VAL_FRACTION, graine: int = SEED):
    """Pour chaque classe, une part des séquences (tracks) part en validation.

    Les 30 images d'une séquence montrent le même panneau à des distances proches :
    un découpage image par image mettrait des quasi-doublons dans train et validation
    et surestimerait la précision de validation.
    """
    rng = np.random.default_rng(graine)
    idx_train, idx_val = [], []
    for c in range(NUM_CLASSES):
        idx_c = np.where(y == c)[0]
        seqs = np.unique(sequences[idx_c])
        rng.shuffle(seqs)
        n_val = max(1, int(round(fraction_val * len(seqs))))
        seqs_val = set(seqs[:n_val].tolist())
        for i in idx_c:
            (idx_val if sequences[i] in seqs_val else idx_train).append(int(i))
    return np.array(sorted(idx_train)), np.array(sorted(idx_val))


def enregistrer_decoupage(idx_train, idx_val, chemin: Path = RESULTS_DIR / "decoupage.json"):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump({"graine": SEED, "fraction_val": VAL_FRACTION,
                   "idx_train": idx_train.tolist(), "idx_val": idx_val.tolist()}, f)


def charger_decoupage(chemin: Path = RESULTS_DIR / "decoupage.json"):
    with open(chemin, encoding="utf-8") as f:
        d = json.load(f)
    return np.array(d["idx_train"]), np.array(d["idx_val"])


def moyenne_ecart_type(X_uint8: np.ndarray):
    """Moyenne et écart-type par canal (images ramenées dans [0, 1]), calculés sur le train seul."""
    x = X_uint8.reshape(-1, 3).astype(np.float64) / 255.0
    return x.mean(axis=0).astype(np.float32), x.std(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Augmentation de données par lots, directement sur le GPU (ou le CPU)
# ---------------------------------------------------------------------------
def augmenter_lot(x, rotation_max=15.0, echelle=(0.9, 1.1), translation=0.1,
                  luminosite=(0.6, 1.4), contraste=(0.7, 1.3)):
    """x : tenseur (B, 3, H, W) dans [0, 1]. Transformation affine aléatoire + luminosité/contraste.

    Pas de retournement horizontal : il changerait le sens de certains panneaux
    (virage à gauche / à droite, obligation de tourner, contournement).
    """
    import math
    import torch
    import torch.nn.functional as F

    b = x.shape[0]
    dev = x.device
    angle = (torch.rand(b, device=dev) * 2 - 1) * rotation_max * math.pi / 180
    s = torch.empty(b, device=dev).uniform_(*echelle)
    tx = (torch.rand(b, device=dev) * 2 - 1) * translation * 2   # coordonnées normalisées [-1, 1]
    ty = (torch.rand(b, device=dev) * 2 - 1) * translation * 2
    cos, sin = torch.cos(angle) / s, torch.sin(angle) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grille = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grille, mode="bilinear", padding_mode="border", align_corners=False)

    lum = torch.empty(b, 1, 1, 1, device=dev).uniform_(*luminosite)
    con = torch.empty(b, 1, 1, 1, device=dev).uniform_(*contraste)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * con + m) * lum
    return x.clamp_(0.0, 1.0)
