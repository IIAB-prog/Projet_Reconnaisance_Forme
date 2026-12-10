"""Export ONNX, vérification PyTorch = ONNX et mesure des temps d'inférence sur CPU."""
import time
from pathlib import Path

import numpy as np
import torch

from .config import IMG_SIZE


def exporter_onnx(model, chemin: Path, opset: int = 17):
    """Exporte le modèle en ONNX (un seul fichier). Renvoie (chemin, exportateur utilisé)."""
    model = model.eval().cpu()
    exemple = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kwargs = dict(input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(model, exemple, str(chemin), dynamo=False, **kwargs)   # exportateur TorchScript
        return Path(chemin), "torch.onnx.export (TorchScript, dynamo=False)"
    except TypeError:                     # anciennes versions de PyTorch : pas d'argument dynamo
        torch.onnx.export(model, exemple, str(chemin), **kwargs)
        return Path(chemin), "torch.onnx.export (TorchScript)"
    except Exception as e:                # versions récentes : exportateur dynamo seulement
        try:
            torch.onnx.export(model, exemple, str(chemin), dynamo=True, external_data=False, **kwargs)
        except TypeError:
            torch.onnx.export(model, exemple, str(chemin), dynamo=True, **kwargs)
        return Path(chemin), f"torch.onnx.export (dynamo=True ; TorchScript indisponible : {type(e).__name__})"


def normaliser_np(X_uint8, moyenne, ecart):
    x = X_uint8.astype(np.float32) / 255.0
    x = (x - moyenne) / ecart
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def session_onnx(chemin):
    import onnxruntime as ort
    return ort.InferenceSession(str(chemin), providers=["CPUExecutionProvider"])


def verifier_onnx(model, session, X_uint8, moyenne, ecart, taille_lot=256) -> dict:
    """Compare les sorties PyTorch (CPU) et ONNX Runtime sur les mêmes images."""
    model = model.eval().cpu()
    ecarts, accord = [], 0
    for i in range(0, len(X_uint8), taille_lot):
        x = normaliser_np(X_uint8[i:i + taille_lot], moyenne, ecart)
        with torch.no_grad():
            l_pt = model(torch.from_numpy(x)).numpy()
        l_ox = session.run(None, {"image": x})[0]
        ecarts.append(np.abs(l_pt - l_ox).max())
        accord += int((l_pt.argmax(1) == l_ox.argmax(1)).sum())
    return {"nb_images": int(len(X_uint8)), "ecart_max_logits": float(np.max(ecarts)),
            "predictions_identiques_pct": 100.0 * accord / len(X_uint8)}


def _stats(durees_s):
    d = np.array(durees_s) * 1000
    return {"moyenne_ms": float(d.mean()), "mediane_ms": float(np.median(d)),
            "p95_ms": float(np.percentile(d, 95)), "n": int(len(d))}


def temps_pytorch(model, X_uint8, moyenne, ecart, device="cpu", n=500, echauffement=30) -> dict:
    model = model.eval().to(device)
    x_all = torch.from_numpy(normaliser_np(X_uint8[:n + echauffement], moyenne, ecart))
    durees = []
    with torch.no_grad():
        for k in range(n + echauffement):
            x = x_all[k:k + 1].to(device)
            t0 = time.perf_counter()
            out = model(x)
            if device != "cpu":
                torch.cuda.synchronize()
            _ = out.argmax(1).item()
            if k >= echauffement:
                durees.append(time.perf_counter() - t0)
    return _stats(durees)


def temps_onnx(session, X_uint8, moyenne, ecart, n=500, echauffement=30) -> dict:
    x_all = normaliser_np(X_uint8[:n + echauffement], moyenne, ecart)
    durees = []
    for k in range(n + echauffement):
        x = x_all[k:k + 1]
        t0 = time.perf_counter()
        _ = session.run(None, {"image": x})[0].argmax(1)
        if k >= echauffement:
            durees.append(time.perf_counter() - t0)
    return _stats(durees)


def debit_lot(fn, X_uint8, moyenne, ecart, taille_lot=256, repetitions=5) -> float:
    """Images par seconde pour des lots de `taille_lot` images (fn reçoit un tableau normalisé NCHW)."""
    x = normaliser_np(X_uint8[:taille_lot], moyenne, ecart)
    fn(x)
    t0 = time.perf_counter()
    for _ in range(repetitions):
        fn(x)
    return taille_lot * repetitions / (time.perf_counter() - t0)
