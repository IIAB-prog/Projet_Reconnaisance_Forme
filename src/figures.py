"""Figures du projet (matplotlib), enregistrées dans results/figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASSES_COURT, CLASSES_FR, FIG_DIR, NUM_CLASSES

# Palette catégorielle (ordre fixe) et encres de texte
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXTE, TEXTE2, GRILLE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXTE, "text.color": TEXTE,
    "xtick.color": TEXTE2, "ytick.color": TEXTE2,
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _sauver(fig, nom):
    chemin = FIG_DIR / nom
    fig.savefig(chemin)
    plt.close(fig)
    return chemin


def repartition_classes(y_train, y_test):
    c_tr = np.bincount(y_train, minlength=NUM_CLASSES)
    c_te = np.bincount(y_test, minlength=NUM_CLASSES)
    x = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x - 0.2, c_tr, width=0.38, color=SERIES[0], label="Entraînement (fichier train)")
    ax.bar(x + 0.2, c_te, width=0.38, color=SERIES[1], label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}" for i in x], fontsize=7)
    ax.set_xlabel("Classe (ClassId)")
    ax.set_ylabel("Nombre d'images")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Répartition des 43 classes du GTSRB")
    return _sauver(fig, "fig_repartition_classes.png")


def exemples_par_classe(X, y, graine=0):
    rng = np.random.default_rng(graine)
    fig, axes = plt.subplots(6, 8, figsize=(10, 8.2))
    for c, ax in enumerate(axes.flat):
        ax.axis("off")
        if c >= NUM_CLASSES:
            continue
        i = rng.choice(np.where(y == c)[0])
        ax.imshow(X[i])
        ax.set_title(f"{c} – {CLASSES_COURT[c]}", fontsize=7)
    fig.suptitle("Un exemple par classe (images redimensionnées en 48 x 48)", fontsize=10)
    return _sauver(fig, "fig_exemples_classes.png")


def tailles_originales(tailles_train):
    cote = tailles_train.max(axis=1)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(cote, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Plus grand côté de l'image d'origine (pixels)")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Tailles d'origine des images d'entraînement")
    return _sauver(fig, "fig_tailles.png")


def luminosite(X_train):
    lum = X_train.reshape(len(X_train), -1).mean(axis=1)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(lum, bins=50, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Luminosité moyenne de l'image (0 = noir, 255 = blanc)")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Variabilité de l'éclairage (entraînement)")
    return _sauver(fig, "fig_luminosite.png")


def variabilite(X, y, sequences, tailles):
    """Ligne 1 : images les plus sombres ; ligne 2 : plus petites ; ligne 3 : une séquence (30 vues)."""
    lum = X.reshape(len(X), -1).mean(axis=1)
    sombres = np.argsort(lum)[:10]
    petites = np.argsort(tailles.max(axis=1))[:10]
    seq0 = sequences[0]
    idx_seq = np.where((sequences == seq0) & (y == y[0]))[0]
    idx_seq = idx_seq[np.linspace(0, len(idx_seq) - 1, 10).astype(int)]
    fig, axes = plt.subplots(3, 10, figsize=(10, 3.4))
    for r, (titre, idx) in enumerate((("Les plus sombres", sombres), ("Les plus petites", petites),
                                      ("Une même séquence", idx_seq))):
        for k, ax in enumerate(axes[r]):
            ax.imshow(X[idx[k]])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if k == 0:
                ax.set_ylabel(titre, fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle("Variabilité des images : éclairage, résolution, distance", fontsize=10)
    return _sauver(fig, "fig_variabilite.png")


def courbes(hist, nom, titre):
    ep = hist["epoque"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.plot(ep, hist["perte_train"], color=SERIES[0], lw=2, label="Entraînement")
    a1.plot(ep, hist["perte_val"], color=SERIES[1], lw=2, label="Validation")
    a1.set_xlabel("Époque"); a1.set_ylabel("Perte (entropie croisée)"); a1.set_title("Perte")
    a2.plot(ep, np.array(hist["acc_train"]) * 100, color=SERIES[0], lw=2, label="Entraînement")
    a2.plot(ep, np.array(hist["acc_val"]) * 100, color=SERIES[1], lw=2, label="Validation")
    a2.set_xlabel("Époque"); a2.set_ylabel("Précision (%)"); a2.set_title("Précision")
    a2.legend(loc="lower right")
    fig.suptitle(titre, fontsize=10)
    fig.tight_layout()
    return _sauver(fig, f"fig_courbes_{nom}.png")


def comparaison_validation(historiques: dict):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (nom, h) in enumerate(historiques.items()):
        ax.plot(h["epoque"], np.array(h["acc_val"]) * 100, lw=2, color=SERIES[k % len(SERIES)], label=nom)
    ax.set_xlabel("Époque"); ax.set_ylabel("Précision de validation (%)")
    ax.set_ylim(80, 100)
    ax.legend(loc="lower right", ncol=1, fontsize=8)
    ax.set_title("Précision de validation des expériences")
    return _sauver(fig, "fig_comparaison_experiences.png")


def matrice_confusion(cm):
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm * 100, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels([f"{i} {CLASSES_COURT[i]}" for i in range(NUM_CLASSES)], rotation=90, fontsize=6)
    ax.set_yticklabels([f"{i} {CLASSES_COURT[i]}" for i in range(NUM_CLASSES)], fontsize=6)
    ax.grid(False)
    # les erreurs (hors diagonale) sont écrites en nombre d'images
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=5, color="#b3261e")
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="% de la classe réelle")
    ax.set_title("Matrice de confusion sur le jeu de test (en % par ligne ; erreurs en nombre d'images)")
    return _sauver(fig, "fig_matrice_confusion.png")


def precision_par_classe(acc):
    ordre = np.argsort(acc)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(range(NUM_CLASSES), acc[ordre] * 100, color=SERIES[0], height=0.7)
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels([f"{i} – {CLASSES_FR[i]}" for i in ordre], fontsize=6.5)
    lo = max(0, np.floor(acc.min() * 100) - 2)
    ax.set_xlim(lo, 100.5)
    ax.set_xlabel("Précision par classe sur le test (%)")
    ax.grid(axis="y", visible=False)
    for k, i in enumerate(ordre[:8]):
        ax.text(acc[i] * 100 + 0.1, k, f"{acc[i] * 100:.1f}", va="center", fontsize=6.5, color=TEXTE)
    ax.set_title("Précision par classe (classes triées de la plus faible à la plus forte)")
    return _sauver(fig, "fig_precision_par_classe.png")


def exemples_erreurs(X, y_vrai, y_pred, confiance, n=24):
    idx = np.where(y_vrai != y_pred)[0]
    idx = idx[np.argsort(-confiance[idx])][:n]   # erreurs les plus « confiantes » d'abord
    cols = 6
    lignes = int(np.ceil(len(idx) / cols)) or 1
    fig, axes = plt.subplots(lignes, cols, figsize=(10, 2.05 * lignes))
    for k, ax in enumerate(np.atleast_1d(axes).flat):
        ax.axis("off")
        if k >= len(idx):
            continue
        i = idx[k]
        ax.imshow(X[i])
        ax.set_title(f"vrai : {CLASSES_COURT[y_vrai[i]]}\nprédit : {CLASSES_COURT[y_pred[i]]} ({confiance[i] * 100:.0f} %)",
                     fontsize=7)
    fig.suptitle("Images de test mal classées (les plus confiantes d'abord)", fontsize=10)
    fig.tight_layout()
    return _sauver(fig, "fig_erreurs.png")


def robustesse(resultats: dict):
    """resultats : {"Bruit gaussien (σ)": [(niveau, acc), ...], "Flou gaussien (σ)": [...]}"""
    fig, axes = plt.subplots(1, len(resultats), figsize=(4.2 * len(resultats), 3))
    for ax, (nom, pts) in zip(np.atleast_1d(axes), resultats.items()):
        niv = [p[0] for p in pts]
        acc = [p[1] * 100 for p in pts]
        ax.plot(niv, acc, color=SERIES[0], lw=2, marker="o", ms=5)
        for a, b in zip(niv, acc):
            ax.annotate(f"{b:.1f}", (a, b), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_xlabel(nom); ax.set_ylabel("Précision test (%)")
        ax.set_ylim(0, 105)
    fig.suptitle("Robustesse du modèle retenu aux perturbations artificielles", fontsize=10)
    fig.tight_layout()
    return _sauver(fig, "fig_robustesse.png")


def temps_inference(mesures: dict):
    noms = list(mesures)
    vals = [mesures[k] for k in noms]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.barh(range(len(noms)), vals, color=SERIES[0], height=0.55)
    ax.set_yticks(range(len(noms))); ax.set_yticklabels(noms)
    for k, v in enumerate(vals):
        ax.text(v, k, f" {v:.2f} ms", va="center", fontsize=8)
    ax.set_xlabel("Temps moyen par image (ms), lot de 1 image")
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_title("Temps d'inférence par image")
    return _sauver(fig, "fig_temps_inference.png")
