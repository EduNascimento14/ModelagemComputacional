"""Localização e escolha da proposta do SAM para fumaça colorida."""
import numpy as np
from analyze import segment
from core import chroma, tight


def expandir(box, shape, margem):
    if box is None:
        return None
    x1, y1, x2, y2 = box
    dx, dy = margem*(x2-x1), margem*(y2-y1)
    h, w = shape[:2]
    return [max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy)]


def concordancia(mask, cor):
    union = np.count_nonzero(mask | cor)
    return np.count_nonzero(mask & cor)/union if union else 0.


def opcao_rosa(model, image, mask_yolo, device, size, cor=None, mask_cor=None, por_acordo=False):
    cor = chroma(image, limitar_altura=False) if cor is None else cor
    if not cor.any():
        return mask_yolo, "YOLO+SAM" if mask_yolo.any() else "sem_mascara"
    if mask_cor is None:
        mask_cor = segment(model, image, tight(cor), device, imgsz=size)
    if mask_cor.any() and (not por_acordo or concordancia(mask_cor, cor) > concordancia(mask_yolo, cor)):
        return mask_cor, "cor+SAM"
    if mask_yolo.any():
        return mask_yolo, "YOLO+SAM"
    return cor, "cromatico_rosa"
