"""Treino cruzado por vídeo. A validação diagnóstica é sintética e separada."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from core import CFG, H, ROOT, W, chroma, csv_save, frames, json_save, metadata, ref_mask, sha, tight


def write_example(root, split, key, img, box, source, rows):
    picture = root / "images" / split / f"{key}.jpg"
    label = root / "labels" / split / f"{key}.txt"
    picture.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(picture), img, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(picture)
    line = ""
    if box:
        x1, y1, x2, y2 = box
        h, w = img.shape[:2]
        line = f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n"
    label.write_text(line, encoding="ascii")
    rows.append(dict(subconjunto=split, chave=key, origem=source, caixa=box, largura=img.shape[1], altura=img.shape[0]))


def synthetic(scene, idx, positive):
    # Cena procedural independente dos MOV, com céu, solo e manchas de vegetação.
    rng = np.random.default_rng(CFG["seed"] + 10000*scene)
    w, h = W//2, H//2
    horizon = int(rng.integers(95, 150))
    base = np.empty((h,w,3), np.float32)
    base[:horizon] = rng.integers([142,130,99], [232,218,206])
    base[horizon:] = rng.integers([25,75,25], [76,160,118])
    for j in range(23):
        x = int(rng.integers(w))
        radius = int(rng.integers(10, 46))
        color = tuple(int(k) for k in rng.integers([18,42,18], [84,130,84]))
        cv2.ellipse(base, (x,horizon+int(rng.integers(-9,4))), (radius, int(radius*.68)), 0, 0, 360, color, -1)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    base += rng.normal(0, 4, base.shape).astype(np.float32)
    alpha_area = np.zeros((h,w), np.float32)
    if positive:
        direction = -1 if scene % 2 else 1
        for j in range(8):
            px = w//2 + direction*(idx*4+j*5)
            py = horizon - idx*2 - j*2
            cv2.ellipse(alpha_area, (px,py), (5+j*2,3+j), direction*-17, 0, 360, float(.58-j*.043), -1)
        alpha_area = cv2.GaussianBlur(alpha_area, (0,0), 3.0)
    alpha = alpha_area[...,None]
    image = np.clip(base*(1-alpha) + np.array([232, 26, 218])*alpha, 0, 255).astype(np.uint8)
    return image, tight(alpha_area > .08)


def examples(data, root, seq, rows_meta, supervised=False):
    rows = []
    count = next(r["quadros"] for r in rows_meta if r["sequencia"] == seq)
    manual = {}
    if supervised:
        content = json.loads((ROOT / "referencia.json").read_text(encoding="utf-8"))
        manual = {int(index): polygons for index, (_, polygons) in content["anotacoes"][seq].items()}
    step = 24 if supervised else CFG["train_step"]
    indexes = sorted(set(range(0, count, step)) | manual.keys())
    for i, image in frames(data / CFG["data"][seq]["file"], indexes):
        box = tight(ref_mask(manual[i])) if i in manual else tight(chroma(image))
        source = "MOV/caixa a partir de polígono manual" if i in manual else "MOV/pseudocaixa cromática"
        if box or not supervised:
            write_example(root, "train", f"{seq}_{i:04}", image, box, source, rows)
        if box and (not supervised or i % (step * 4) == 0):
            # M2 tem fumaça no terço superior. Nesse ângulo, use a faixa à esquerda da fonte.
            negative = image[:H//3] if seq=="M1" else image[:,:W*35//100]
            neg = cv2.resize(negative, (W//2,H//2), interpolation=cv2.INTER_AREA)
            region = "superior" if seq=="M1" else "esquerdo"
            write_example(root, "train", f"{seq}_{i:04}_neg", neg, None, f"recorte {region} do MOV de treino", rows)
    return rows


def prepare(data, dest, seq, rows_meta):
    final = seq == "final"
    sources = list(CFG["data"]) if final else [seq]
    hold = [] if final else [s for s in CFG["data"] if s not in sources]
    root = (dest / "datasets" / f"treino_{seq}").resolve()
    rows = []
    for source in sources:
        rows.extend(examples(data, root, source, rows_meta, supervised=final))
    for scene in (1, 2, 3):
        for i in range(8):
            image, box = synthetic(scene, i, i >= 2)
            write_example(root, "val", f"S{scene}_{i:04}", image, box, "cena procedural sem imagens reais", rows)
    csv_save(dest / f"manifesto_treino_{seq}.csv", rows)
    cfg = root / "pluma.yaml"
    cfg.write_text(f"path: '{root.as_posix()}'\ntrain: images/train\nval: images/val\nnames: [pluma]\n", encoding="utf-8")
    json_save(dest / f"divisao_{seq}.json", {"treino": sources, "validacao_diagnostica": ["S1", "S2", "S3"],
                                            "teste_experimental": hold, "selecao_checkpoint": "last, épocas fixas",
                                            "passo_original": 24 if final else CFG["train_step"],
                                            "anotacoes_manuais_usadas_no_treino": final})
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fold", nargs="+", choices=["M1","M2","final"], default=["M1","M2"])
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str((args.out / "ultralytics").resolve()))
    torch.set_num_threads(CFG["threads"])
    rows = metadata(args.data, args.out)
    args.out = args.out.resolve()
    for seq in args.fold:
        ds = prepare(args.data, args.out, seq, rows)
        start = args.assets / "yolo11n.pt"
        run_dir = args.out / "treinos"
        run_name = f"treino_{seq}"
        model = YOLO(str(start.resolve()))
        model.train(data=str(ds), epochs=CFG["epochs"], imgsz=CFG["imgsz"], batch=CFG["batch"],
                    seed=CFG["seed"], deterministic=True, workers=0, project=str(run_dir), name=run_name, exist_ok=True,
                    device=args.device, amp=False, optimizer="AdamW", lr0=.0015, lrf=.08, warmup_epochs=1,
                    mosaic=0, mixup=0, copy_paste=0, fliplr=.30, flipud=0, translate=.06, scale=.20,
                    hsv_h=.008, hsv_s=.22, hsv_v=.22, degrees=2, plots=False, patience=0, val=True)
        last = run_dir / run_name / "weights" / "last.pt"
        json_save(run_dir / run_name / "pesos.json", {"inicial": start.name, "sha256_inicial": sha(start),
                                                     "selecionado": last.name, "sha256_final": sha(last),
                                                     "epocas": CFG["epochs"], "device": args.device,
                                                     "sha256_fontes_treino": {
                                                         r["sequencia"]:r["sha256"] for r in rows
                                                         if seq=="final" or r["sequencia"]==seq}})


if __name__ == "__main__":
    main()
