"""Architectures CNN conçues pour le projet C5."""
import torch
import torch.nn as nn

from .config import IMG_SIZE, NUM_CLASSES


class CNNSimple(nn.Module):
    """Modèle de référence : 2 blocs convolution + pooling, comme au TP02 (aucune régularisation)."""

    def __init__(self, nb_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 48 -> 24
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 24 -> 12
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (IMG_SIZE // 4) ** 2, 128), nn.ReLU(inplace=True),
            nn.Linear(128, nb_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _bloc(c_in, c_out, batchnorm, p_drop):
    """Deux convolutions 3x3 (+ BatchNorm) + ReLU, puis max-pooling 2x2 et Dropout2d éventuel."""
    couches = []
    for ci in (c_in, c_out):
        couches.append(nn.Conv2d(ci, c_out, 3, padding=1, bias=not batchnorm))
        if batchnorm:
            couches.append(nn.BatchNorm2d(c_out))
        couches.append(nn.ReLU(inplace=True))
    couches.append(nn.MaxPool2d(2))
    if p_drop > 0:
        couches.append(nn.Dropout2d(p_drop))
    return nn.Sequential(*couches)


class CNNGTSRB(nn.Module):
    """CNN amélioré : 3 blocs (32, 64, 128 filtres), BatchNorm et Dropout optionnels.

    Entrée (B, 3, 48, 48) -> cartes 128 x 6 x 6 -> couche dense 256 -> 43 classes.
    """

    def __init__(self, nb_classes: int = NUM_CLASSES, batchnorm: bool = True,
                 drop_conv: float = 0.0, drop_fc: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            _bloc(3, 32, batchnorm, drop_conv),     # 48 -> 24
            _bloc(32, 64, batchnorm, drop_conv),    # 24 -> 12
            _bloc(64, 128, batchnorm, drop_conv),   # 12 -> 6
        )
        couches = [nn.Flatten(), nn.Linear(128 * (IMG_SIZE // 8) ** 2, 256, bias=not batchnorm)]
        if batchnorm:
            couches.append(nn.BatchNorm1d(256))
        couches.append(nn.ReLU(inplace=True))
        if drop_fc > 0:
            couches.append(nn.Dropout(drop_fc))
        couches.append(nn.Linear(256, nb_classes))
        self.classifier = nn.Sequential(*couches)

    def forward(self, x):
        return self.classifier(self.features(x))


def construire_modele(nom: str, **params) -> nn.Module:
    if nom == "CNNSimple":
        return CNNSimple()
    if nom == "CNNGTSRB":
        return CNNGTSRB(**params)
    raise ValueError(f"Modèle inconnu : {nom}")


def nb_parametres(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
