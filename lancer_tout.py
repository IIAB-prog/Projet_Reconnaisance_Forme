"""Exécute les trois notebooks dans l'ordre et affiche tout l'entraînement en direct dans la console.

Utilisation (Anaconda Prompt, dans le dossier du projet) :
    python lancer_tout.py          # tout, du notebook 01 au 03
    python lancer_tout.py 2        # reprendre à partir du notebook 02
Les notebooks exécutés (avec leurs sorties) restent dans notebooks/ ; journal complet : logs/progression.log
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.config import LOG_DIR, RESULTS_DIR, journal  # noqa: E402

NOTEBOOKS = ["01_exploration.ipynb", "02_entrainement.ipynb", "03_evaluation.ipynb"]
PROGRESSION = LOG_DIR / "progression.log"
AVANCEMENT = LOG_DIR / "avancement.txt"
LARGEUR = 118


def _ligne_avancement(texte=""):
    print("\r" + texte[:LARGEUR].ljust(LARGEUR), end="", flush=True)


def suivre(proc):
    """Pendant l'exécution d'un notebook : affiche les nouvelles lignes du journal et l'avancement des lots."""
    pos = PROGRESSION.stat().st_size if PROGRESSION.exists() else 0
    dernier = ""
    while True:
        fini = proc.poll() is not None
        if PROGRESSION.exists() and PROGRESSION.stat().st_size > pos:
            with open(PROGRESSION, "rb") as f:
                f.seek(pos)
                nouveau = f.read()
                pos = f.tell()
            _ligne_avancement()
            print("\r", end="")
            for ligne in nouveau.decode("utf-8", errors="replace").splitlines():
                print(ligne, flush=True)
            dernier = ""
        if AVANCEMENT.exists():
            try:
                txt = AVANCEMENT.read_text(encoding="utf-8")
            except OSError:
                txt = dernier
            if txt and txt != dernier:
                _ligne_avancement("   > " + txt)
                dernier = txt
        if fini:
            _ligne_avancement()
            print("\r", end="")
            return proc.returncode
        time.sleep(1)


def resume():
    try:
        exps = json.load(open(RESULTS_DIR / "experiences.json", encoding="utf-8"))
        ev = json.load(open(RESULTS_DIR / "evaluation.json", encoding="utf-8"))
    except (OSError, ValueError):
        return
    print("\n" + "=" * 78)
    print(" RÉSUMÉ DES EXPÉRIENCES (précision de validation / de test)")
    print("=" * 78)
    for e in exps:
        test = f"{e['acc_test'] * 100:6.2f} %" if "acc_test" in e else "   -   "
        print(f" {e['id']}  val {e['acc_val'] * 100:6.2f} %  test {test}  {e['description'][:52]}")
    print("-" * 78)
    print(f" Modèle retenu : {ev['modele']} | précision test {ev['acc_test'] * 100:.2f} % "
          f"({ev['nb_erreurs']} erreurs / {ev['n_test']}) | F1 macro {ev['f1_macro'] * 100:.2f} %")
    print(f" Temps CPU par image : PyTorch {ev['temps_pytorch_cpu']['moyenne_ms']:.2f} ms | "
          f"ONNX Runtime {ev['temps_onnx_cpu']['moyenne_ms']:.2f} ms")
    print("=" * 78)


def main():
    # Anaconda + PyTorch installé par pip sous Windows : deux copies d'OpenMP (erreur OMP #15)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    debut = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t_global = time.perf_counter()
    for nb in NOTEBOOKS[debut - 1:]:
        print()
        journal(f"### Exécution de {nb}")
        t0 = time.perf_counter()
        if AVANCEMENT.exists():
            AVANCEMENT.unlink()
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
               "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3", nb]
        log_nb = LOG_DIR / f"nbconvert_{nb.split('_')[0]}.log"
        with open(log_nb, "w", encoding="utf-8") as sortie:
            proc = subprocess.Popen(cmd, cwd=ROOT / "notebooks", stdout=sortie, stderr=subprocess.STDOUT)
            code = suivre(proc)
        if code != 0:
            journal(f"ÉCHEC de {nb} : voir {log_nb.relative_to(ROOT)}")
            print("\n--- Fin du journal d'erreur ---")
            print("\n".join(log_nb.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
            sys.exit(1)
        journal(f"### {nb} terminé en {(time.perf_counter() - t0) / 60:.1f} min")
    resume()
    journal(f"TOUT EST TERMINÉ ({(time.perf_counter() - t_global) / 60:.1f} min)")


if __name__ == "__main__":
    main()
