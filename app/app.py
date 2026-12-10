# Application web : reconnaissance des panneaux de signalisation (GTSRB, 43 classes)
# CNN conçu pour le projet C5, exporté en ONNX ; seul onnxruntime est nécessaire (pas de PyTorch).
# Lancement local : python app.py puis ouvrir http://127.0.0.1:7860
import json
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

ICI = Path(__file__).resolve().parent
os.chdir(ICI)  # chemins des exemples relatifs au dossier de l'application
CONFIG = json.loads((ICI / "config_modele.json").read_text(encoding="utf-8"))
CLASSES = CONFIG["classes_fr"]
MOYENNE = np.array(CONFIG["moyenne"], dtype=np.float32)   # normalisation calculée sur le train
ECART = np.array(CONFIG["ecart_type"], dtype=np.float32)
TAILLE = int(CONFIG["taille"])                            # 48 x 48
SEUIL_CONFIANCE = 0.50                                    # en dessous : « panneau non reconnu »

session = ort.InferenceSession(str(ICI / "modele.onnx"), providers=["CPUExecutionProvider"])


def pretraiter(image: Image.Image) -> np.ndarray:
    """Image PIL -> tableau (1, 3, 48, 48) normalisé, exactement comme pendant l'entraînement."""
    image = image.convert("RGB").resize((TAILLE, TAILLE), Image.BILINEAR)
    x = (np.asarray(image, dtype=np.float32) / 255.0 - MOYENNE) / ECART
    return x.transpose(2, 0, 1)[None, ...]


def classer(image):
    """Renvoie les probabilités des 43 panneaux et un message (nom en français + confiance)."""
    if image is None:
        return {}, "Déposez une image de panneau."
    t0 = time.perf_counter()
    logits = session.run(None, {"image": pretraiter(image)})[0][0]
    probas = np.exp(logits - logits.max())
    probas /= probas.sum()
    duree_ms = (time.perf_counter() - t0) * 1000
    k = int(probas.argmax())
    message = f"### {CLASSES[k]}\nConfiance : **{probas[k] * 100:.1f} %**"
    if probas[k] < SEUIL_CONFIANCE:
        message += ("\n\n⚠️ Confiance faible : le panneau n'est peut-être pas reconnu "
                    "(image floue, mal recadrée ou panneau absent des 43 classes).")
    message += f"\n\n<small>Temps de calcul (prétraitement + modèle) : {duree_ms:.1f} ms</small>"
    return {CLASSES[i]: float(p) for i, p in enumerate(probas)}, message


exemples = [[f"exemples/{p.name}"] for p in sorted((ICI / "exemples").glob("*.png"))]

demo = gr.Interface(
    fn=classer,
    inputs=gr.Image(type="pil", label="Photo d'un panneau (déjà recadrée)"),
    outputs=[gr.Label(num_top_classes=3, label="3 panneaux les plus probables"),
             gr.Markdown(label="Résultat")],
    examples=exemples,
    title="Reconnaissance des panneaux de signalisation (GTSRB)",
    description=("Projet C5 – Université Aube Nouvelle. Déposez la photo d'un panneau routier recadrée : "
                 "le CNN (entraîné sur le German Traffic Sign Recognition Benchmark, 43 classes, exporté en ONNX) "
                 "donne le nom du panneau en français et la confiance."),
)

if __name__ == "__main__":
    demo.launch()
