"""Boucle d'entraînement, d'évaluation et de prédiction (PyTorch)."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .config import DEVICE, LOG_DIR, UTILISER_AMP, journal
from .data import augmenter_lot


def fixer_graine(graine: int) -> None:
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choisir_device(afficher: bool = True) -> torch.device:
    """GPU NVIDIA si disponible (ou exigé par config.DEVICE), sinon CPU ; affiche le matériel utilisé."""
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE = 'cuda' mais PyTorch ne voit pas de GPU : lancez installer_gpu.bat")
    if DEVICE != "cpu" and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True   # calcul TF32 sur les cartes récentes
        torch.backends.cudnn.allow_tf32 = True
        if afficher:
            prop = torch.cuda.get_device_properties(0)
            journal(f"Calcul sur GPU : {prop.name} ({prop.total_memory / 1024 ** 3:.1f} Go, CUDA {torch.version.cuda})"
                    f" | précision mixte : {'oui' if UTILISER_AMP else 'non'}")
    else:
        device = torch.device("cpu")
        if afficher:
            journal(f"Calcul sur CPU ({torch.get_num_threads()} threads)"
                    + (" – PyTorch CPU installé : lancez installer_gpu.bat pour utiliser le GPU"
                       if not torch.cuda.is_available() else ""))
    return device


def vers_tenseurs(X_uint8: np.ndarray, y: np.ndarray, device):
    """Images NHWC uint8 -> tenseur NCHW uint8 sur le device (conversion en float lot par lot)."""
    X = torch.from_numpy(np.ascontiguousarray(X_uint8)).permute(0, 3, 1, 2).contiguous().to(device)
    return X, torch.from_numpy(y).long().to(device)


def _normaliser(xb_uint8, moyenne_t, ecart_t, augmentation=False):
    x = xb_uint8.float().div_(255.0)
    if augmentation:
        x = augmenter_lot(x)
    return (x - moyenne_t) / ecart_t


@torch.no_grad()
def evaluer(model, X_t, y_t, moyenne_t, ecart_t, taille_lot=512):
    """Perte moyenne et précision sur un jeu (mode évaluation, sans augmentation)."""
    model.eval()
    critere = nn.CrossEntropyLoss(reduction="sum")
    perte, correct = 0.0, 0
    for i in range(0, len(y_t), taille_lot):
        xb = _normaliser(X_t[i:i + taille_lot], moyenne_t, ecart_t)
        yb = y_t[i:i + taille_lot]
        logits = model(xb)
        perte += critere(logits, yb).item()
        correct += (logits.argmax(1) == yb).sum().item()
    return perte / len(y_t), correct / len(y_t)


@torch.no_grad()
def predire_probas(model, X_uint8, moyenne, ecart, device, taille_lot=512) -> np.ndarray:
    """Probabilités (softmax) pour des images NHWC uint8."""
    model.eval().to(device)
    moyenne_t = torch.tensor(moyenne, device=device).view(1, 3, 1, 1)
    ecart_t = torch.tensor(ecart, device=device).view(1, 3, 1, 1)
    sorties = []
    for i in range(0, len(X_uint8), taille_lot):
        xb = torch.from_numpy(np.ascontiguousarray(X_uint8[i:i + taille_lot])).permute(0, 3, 1, 2).to(device)
        logits = model(_normaliser(xb, moyenne_t, ecart_t))
        sorties.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(sorties)


def entrainer(model, X_train, y_train, X_val, y_val, moyenne, ecart, cfg: dict, device, nom="exp"):
    """Entraîne `model` selon `cfg` et garde les poids de la meilleure époque (précision de validation).

    cfg : epoques, taille_lot, lr, weight_decay, augmentation (bool),
          planification ("aucune" | "cosinus"), lissage_etiquettes (float), graine.
    """
    fixer_graine(cfg.get("graine", 42))
    model.to(device)
    Xtr, ytr = vers_tenseurs(X_train, y_train, device)
    Xva, yva = vers_tenseurs(X_val, y_val, device)
    moyenne_t = torch.tensor(moyenne, device=device).view(1, 3, 1, 1)
    ecart_t = torch.tensor(ecart, device=device).view(1, 3, 1, 1)

    optimiseur = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    epoques = cfg["epoques"]
    planif = None
    if cfg.get("planification", "aucune") == "cosinus":
        planif = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=epoques)
    critere = nn.CrossEntropyLoss(label_smoothing=cfg.get("lissage_etiquettes", 0.0))
    amp = device.type == "cuda" and cfg.get("amp", UTILISER_AMP)   # précision mixte sur GPU
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    generateur = torch.Generator().manual_seed(cfg.get("graine", 42))

    hist = {k: [] for k in ("epoque", "perte_train", "acc_train", "perte_val", "acc_val", "lr", "duree_s")}
    meilleur = {"acc_val": -1.0, "epoque": 0, "etat": None}
    n, bs = len(ytr), cfg["taille_lot"]
    t_debut = time.perf_counter()

    nb_lots = (n + bs - 1) // bs
    fichier_avancement = LOG_DIR / "avancement.txt"
    for ep in range(1, epoques + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=generateur).to(device)
        somme_perte, correct = 0.0, 0
        for k, i in enumerate(range(0, n, bs), start=1):
            idx = perm[i:i + bs]
            xb = _normaliser(Xtr[idx], moyenne_t, ecart_t, augmentation=cfg.get("augmentation", False))
            yb = ytr[idx]
            optimiseur.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(xb)
                perte = critere(logits, yb)
            scaler.scale(perte).backward()
            scaler.step(optimiseur)
            scaler.update()
            somme_perte += perte.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            if k % 10 == 0 or k == nb_lots:   # avancement affiché en direct par lancer_tout.py
                vus = min(i + bs, n)
                ecoule = time.perf_counter() - t0
                restant = ecoule / k * (nb_lots - k)
                try:
                    fichier_avancement.write_text(
                        f"{nom} | époque {ep}/{epoques} | lot {k}/{nb_lots} ({100 * k / nb_lots:.0f} %) | "
                        f"perte {somme_perte / vus:.4f} | précision {100 * correct / vus:.2f} % | "
                        f"{ecoule:.0f} s écoulées, ~{restant:.0f} s restantes pour l'époque", encoding="utf-8")
                except OSError:
                    pass
        lr_actuel = optimiseur.param_groups[0]["lr"]
        if planif is not None:
            planif.step()
        perte_val, acc_val = evaluer(model, Xva, yva, moyenne_t, ecart_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        duree = time.perf_counter() - t0

        for k, v in zip(hist, (ep, somme_perte / n, correct / n, perte_val, acc_val, lr_actuel, duree)):
            hist[k].append(v)
        if acc_val > meilleur["acc_val"]:
            meilleur.update(acc_val=acc_val, epoque=ep, etat=copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))
        journal(f"{nom} | époque {ep:02d}/{epoques} | perte train {somme_perte / n:.4f} acc train {correct / n:.4f}"
                f" | perte val {perte_val:.4f} acc val {acc_val:.4f} | {duree:.1f} s")

    model.load_state_dict(meilleur["etat"])
    return {
        "historique": hist,
        "meilleure_acc_val": meilleur["acc_val"],
        "meilleure_epoque": meilleur["epoque"],
        "duree_totale_s": time.perf_counter() - t_debut,
        "device": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        "amp": bool(amp),
        "etat": meilleur["etat"],
    }
