---
title: Panneaux de signalisation GTSRB (CNN)
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---
# Reconnaissance des panneaux de signalisation (GTSRB, 43 classes)

Projet C5 – Master 2 en Intelligence Artificielle, Université Aube Nouvelle.
CNN conçu et entraîné avec PyTorch (précision sur le jeu de test : 99.08 %), exporté en ONNX.

Fichiers : `app.py` (application Gradio), `modele.onnx`, `config_modele.json`, `requirements.txt`, `exemples/`.
Lancement local : `pip install gradio onnxruntime numpy pillow` puis `python app.py` (http://127.0.0.1:7860).


