"""Remplace PyTorch CPU par PyTorch CUDA (GPU NVIDIA), en choisissant la version compatible avec le pilote."""
import re
import subprocess
import sys

PY = sys.executable


def verifier_gpu() -> bool:
    code = ("import torch, sys; ok = torch.cuda.is_available(); "
            "print('PyTorch', torch.__version__, '| CUDA disponible :', ok, '|', torch.cuda.get_device_name(0) if ok else ''); "
            "sys.exit(0 if ok else 1)")
    return subprocess.run([PY, "-c", code]).returncode == 0


print("=" * 70)
print(" Carte graphique et pilote NVIDIA")
print("=" * 70)
try:
    sortie = subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace").stdout
except FileNotFoundError:
    sortie = ""
print(sortie)
m = re.search(r"CUDA Version:\s*([0-9]+)\.([0-9]+)", sortie)
if not m:
    print("nvidia-smi introuvable : pilote NVIDIA absent ou non installé.")
    sys.exit(1)
cuda_pilote = (int(m.group(1)), int(m.group(2)))
print(f"Version CUDA maximale acceptée par le pilote : {cuda_pilote[0]}.{cuda_pilote[1]}")

if verifier_gpu():
    print("PyTorch utilise déjà le GPU : rien à installer.")
    sys.exit(0)

# Versions de PyTorch CUDA, de la plus récente à la plus ancienne ; on garde celles que le pilote accepte.
CANDIDATS = [((13, 0), "cu130"), ((12, 9), "cu129"), ((12, 8), "cu128"), ((12, 6), "cu126"),
             ((12, 4), "cu124"), ((12, 1), "cu121"), ((11, 8), "cu118")]
for version, tag in CANDIDATS:
    if version > cuda_pilote:
        continue
    print()
    print("=" * 70)
    print(f" Téléchargement de PyTorch pour CUDA {version[0]}.{version[1]} ({tag}) : environ 2,5 à 3 Go")
    print("=" * 70)
    cmd = [PY, "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps",
           "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{tag}"]
    print(">", " ".join(cmd))
    if subprocess.call(cmd) == 0 and verifier_gpu():
        print("\nPyTorch GPU installé et fonctionnel.")
        sys.exit(0)
    print(f"Version {tag} indisponible ou non fonctionnelle, essai de la suivante...")

print("\nÉchec : aucune version CUDA de PyTorch n'a pu être installée. Le projet peut tourner sur CPU.")
sys.exit(1)
