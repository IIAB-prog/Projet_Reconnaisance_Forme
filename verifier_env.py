"""Vérifie l'environnement Python et télécharge le logo de l'université pour le rapport."""
import importlib
import platform
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
print("Python", platform.python_version(), "|", sys.executable)
manquants = []
for module in ["torch", "torchvision", "numpy", "PIL", "matplotlib", "pandas", "sklearn",
               "onnx", "onnxruntime", "gradio", "nbconvert", "ipykernel"]:
    try:
        m = importlib.import_module(module)
        print(f"  OK  {module:12s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"  --  {module:12s} MANQUANT ({type(e).__name__})")
        manquants.append(module)
try:
    import torch
    print("CUDA disponible :", torch.cuda.is_available(), "| CUDA de PyTorch :", torch.version.cuda,
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else
          "-> PyTorch CPU : lancez installer_gpu.bat pour utiliser la carte NVIDIA")
except Exception:  # noqa: BLE001
    pass
print("MANQUANTS :", " ".join(manquants) if manquants else "aucun")

if len(sys.argv) > 1 and sys.argv[1] == "logo":
    dest = ROOT / "rapport" / "logo_uauben.png"
    dest.parent.mkdir(exist_ok=True)
    for url in ("https://u-auben.com/wp-content/uploads/2024/06/logo_UAUBEN-1.png",
                "https://u-auben.com/wp-content/uploads/2024/06/logo_UAUBEN.png"):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            print("Logo enregistré :", dest, dest.stat().st_size, "octets")
            break
        except Exception as e:  # noqa: BLE001
            print("Échec", url, e)
