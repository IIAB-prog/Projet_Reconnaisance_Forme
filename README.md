# Projet C5 – Reconnaissance des panneaux de signalisation (GTSRB)

Projet de fin de module CNN – **Master 2 en Intelligence Artificielle, Université Aube Nouvelle**
Équipe : **IMA B. Igor Adam** et **KANAZOE Moubarak** – Enseignant : M. Augustin SOMDA

Classifieur d'images à réseau de neurones convolutif (PyTorch) qui reconnaît **43 types de panneaux routiers**
du *German Traffic Sign Recognition Benchmark* à partir d'une image déjà recadrée.

- **Application en ligne :** https://iiab-prog.github.io/Projet_Reconnaisance_Forme/
- **Rapport :** [`rapport/ProjetC5_IMA_KANAZOE_rapport.pdf`](rapport/ProjetC5_IMA_KANAZOE_rapport.pdf) (et `.docx`)

## Résultats principaux (jeu de test officiel, 12 630 images)

| Mesure | Valeur |
|---|---|
| Modèle retenu (choisi sur la validation) | E5 – E4 + augmentation (rotation, échelle, translation, luminosité, contraste) |
| Précision globale (accuracy) | **99,08 %** (objectif ≥ 97 %) |
| F1 macro | 98,68 % |
| Erreurs | 116 images sur 12 630 |
| Temps d'inférence CPU, 1 image (PyTorch / ONNX Runtime) | 2,63 ms / 0,53 ms |
| Taille du modèle ONNX | 5,9 Mo |

### Toutes les expériences (une modification à la fois)

| Exp. | Modification | Paramètres | Val. (%) | Test (%) |
|---|---|---:|---:|---:|
| E1 | CNN simple 2 blocs (référence TP02) | 1 204 715 | 91,14 | 90,36 |
| E2 | CNN 3 blocs (2 conv. par bloc), sans régularisation | 1 477 963 | 94,04 | 92,60 |
| E3 | E2 + BatchNorm | 1 478 667 | 98,00 | 97,17 |
| E4 | E3 + Dropout (0,1 conv. ; 0,5 dense) | 1 478 667 | 98,66 | 98,09 |
| **E5** | E4 + augmentation (rotation, échelle, translation, luminosité, contraste) | 1 478 667 | 99,76 | **99,08** |
| E6 | E5 + taux d'apprentissage en cosinus | 1 478 667 | 99,76 | 99,30 |

## Organisation du dépôt

```
Projet_Reconnaisance_Forme/
├── README.md            ce fichier
├── requirements.txt     bibliothèques et versions utilisées
├── lancer_tout.py       exécute les 3 notebooks dans l'ordre
├── lancer_projet.bat    lanceur Windows (Anaconda) : vérifie l'environnement puis lance tout
├── installer_gpu.bat    installe PyTorch CUDA adapté au pilote NVIDIA, puis lance tout
├── notebooks/           01_exploration, 02_entrainement, 03_evaluation (exécutés, sorties visibles)
├── src/                 config, données, modèles, entraînement, figures, export ONNX
├── results/             tableaux (JSON/CSV) et figures produits par les notebooks
├── modeles/             meilleur_modele.pt (poids PyTorch du modèle retenu)
├── index.html           application web en ligne (GitHub Pages + ONNX Runtime Web), utilise app/modele.onnx
├── app/                 modèle ONNX, exemples et application Gradio (Hugging Face Spaces) : app.py
├── rapport/             rapport .docx et .pdf
└── data/README.md       comment obtenir les données (non incluses dans le dépôt)
```

## Réinstaller et relancer

1. Python 3.13.5 (testé avec Anaconda sous Windows ; Python 3.9 à 3.13 conviennent).
2. `pip install -r requirements.txt`
3. `python lancer_tout.py` (ou `lancer_projet.bat` sous Windows, sans `python` devant). Le notebook 01 télécharge
   le GTSRB (~300 Mo) dans `data/`. Sur le GPU utilisé (NVIDIA RTX 4060 Laptop), l'entraînement des 6 expériences
   (30 époques chacune) a duré 9 minutes ; sur CPU, le projet passe
   automatiquement à 15 époques par expérience (réglage dans `src/config.py`).
4. Application : en ligne à l'adresse ci-dessus (rien à installer), ou en local avec Gradio : `cd app` puis `python app.py` et ouvrir http://127.0.0.1:7860.

Toutes les expériences utilisent la graine 42 ; le découpage train/validation (par séquence) est enregistré
dans `results/decoupage.json`.

## Données

GTSRB – J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *Man vs. computer: Benchmarking machine learning
algorithms for traffic sign recognition*, Neural Networks 32, 2012. https://benchmark.ini.rub.de/
