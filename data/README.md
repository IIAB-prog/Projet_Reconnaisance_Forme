# Données : GTSRB (German Traffic Sign Recognition Benchmark)

Les données ne sont pas dans le dépôt. Elles sont téléchargées automatiquement (environ 300 Mo)
par le premier notebook, avec `torchvision.datasets.GTSRB(root="data", split=..., download=True)`,
depuis les archives officielles : https://benchmark.ini.rub.de/

- `GTSRB-Training_fixed.zip` : 26 640 images d'entraînement (43 classes)
- `GTSRB_Final_Test_Images.zip` et `GTSRB_Final_Test_GT.zip` : 12 630 images de test et leurs étiquettes

Après téléchargement, le notebook crée `data/gtsrb_cache_48.npz` (images redimensionnées en 48 x 48).

Référence : J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *Man vs. computer: Benchmarking machine
learning algorithms for traffic sign recognition*. Neural Networks, 32, 2012, p. 323-332.
