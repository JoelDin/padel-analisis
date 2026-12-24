"""Comparación de los puntos detectados con los etiquetados a mano."""

import numpy as np


def _iou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def evaluate(pred: list[tuple[float, float]], truth: list[tuple[float, float]], min_iou: float = 0.3) -> dict:
    """Emparejamiento voraz por IoU. Devuelve precisión, recall, F1 y error medio de inicio/fin."""
    pairs = sorted(((_iou(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)
                    if _iou(p, t) >= min_iou), reverse=True)
    used_p, used_t, matches = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matches.append((i, j))
    tp = len(matches)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(truth) if truth else 0.0
    ds = [pred[i][0] - truth[j][0] for i, j in matches]
    de = [pred[i][1] - truth[j][1] for i, j in matches]
    # cobertura en tiempo: cuánto del tiempo de juego real queda dentro del recorte y cuánto sobra
    inter = sum(max(0.0, min(p[1], t[1]) - max(p[0], t[0])) for p in pred for t in truth)
    return {
        "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "tp": tp, "n_pred": len(pred), "n_true": len(truth),
        "start_err_med": float(np.median(ds)) if ds else None, "start_abs_med": float(np.median(np.abs(ds))) if ds else None,
        "end_err_med": float(np.median(de)) if de else None, "end_abs_med": float(np.median(np.abs(de))) if de else None,
        "time_recall": inter / sum(t[1] - t[0] for t in truth) if truth else 0.0,
        "time_precision": inter / sum(p[1] - p[0] for p in pred) if pred else 0.0,
        "missed": [truth[j] for j in range(len(truth)) if j not in used_t],
        "false": [pred[i] for i in range(len(pred)) if i not in used_p],
        "matches": matches,
    }
