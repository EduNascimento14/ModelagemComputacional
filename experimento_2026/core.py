"""Entradas de vídeo, proveniência e medidas em coordenadas da imagem."""
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
W, H = CFG["width"], CFG["height"]
SCALE = 2
cv2.setNumThreads(2)


def json_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def csv_save(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def binary(name):
    return str(Path(os.environ["PLUMA_FFMPEG_DIR"]) / name) if "PLUMA_FFMPEG_DIR" in os.environ else name


def probe(path, *options):
    return json.loads(subprocess.check_output([binary("ffprobe"), "-v", "error", *options,
                                                "-of", "json", str(path)]))


def metadata(data, output):
    rows = []
    for sequence, entry in CFG["data"].items():
        path = data / entry["file"]
        info = probe(path, "-show_streams", "-show_format")
        stamps = probe(path, "-select_streams", "v:0", "-show_frames", "-show_entries",
                       "frame=best_effort_timestamp,best_effort_timestamp_time,pts,pts_time,duration_time")["frames"]
        stream = next(s for s in info["streams"] if s["codec_type"] == "video")
        tags = info["format"]["tags"]
        reported = datetime.fromisoformat(entry["local"]).replace(tzinfo=ZoneInfo(CFG["timezone"]))
        recorded = datetime.fromisoformat(tags["com.apple.quicktime.creationdate"])
        utc = recorded.astimezone(timezone.utc)
        pts = np.array([float(frame["best_effort_timestamp_time"]) for frame in stamps])
        if not (np.diff(pts) > 0).all():
            raise ValueError(f"PTS não crescentes em {sequence}")
        frame_rows = [{"quadro": i, "pts": f.get("pts"), "pts_time_s": t,
                       "t_s": round(t - pts[0], 6), "duracao_quadro_s": f.get("duration_time"),
                       "utc_estimado_pelo_quicktime": (utc + timedelta(seconds=t-pts[0])).isoformat()}
                      for i, (f, t) in enumerate(zip(stamps, pts))]
        csv_save(output / f"{sequence}_quadros_pts.csv", frame_rows)
        json_save(output / f"{sequence}_ffprobe.json", info)
        rows.append(dict(sequencia=sequence, **entry, informado_utc=reported.astimezone(timezone.utc).isoformat(),
                         fuso=CFG["timezone"], quicktime_local=recorded.isoformat(), quicktime_utc=utc.isoformat(),
                         container_creation_utc=tags.get("creation_time"), gps_quicktime=tags.get("com.apple.quicktime.location.ISO6709"),
                         camera=tags.get("com.apple.quicktime.make", "") + " " + tags.get("com.apple.quicktime.model", ""),
                         largura=stream["width"], altura=stream["height"],
                         rotacao_graus=next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0),
                         time_base=stream["time_base"], codec=stream["codec_name"], pix_fmt=stream["pix_fmt"],
                         primarias=stream.get("color_primaries"), transferencia=stream.get("color_transfer"),
                         fps_medio=stream["avg_frame_rate"], duracao_s=float(stream["duration"]),
                         primeiro_pts_s=pts[0], ultimo_pts_s=pts[-1], quadros=len(pts),
                         dt_min_s=round(float(np.diff(pts).min()), 6), dt_max_s=round(float(np.diff(pts).max()), 6),
                         diametro_saida_informado_mm=CFG["outlet_diameter_mm_reported"], sha256=sha(path)))
    csv_save(output / "metadados.csv", rows)
    json_save(output / "metadados.json", rows)
    return rows


def frames(path, wanted=None):
    # Seleção anterior à escala. A indexação é zero-based na ordem de apresentação.
    select = "" if wanted is None else "select='" + "+".join(f"eq(n,{i})" for i in sorted(wanted)) + "',"
    cmd = [binary("ffmpeg"), "-nostdin", "-v", "error", "-threads", "3", "-filter_threads", "2",
           "-noautorotate", "-i", str(path), "-map", "0:v:0", "-an", "-vf",
           f"{select}scale={W}:{H}:flags=area:out_range=pc", "-fps_mode", "passthrough",
           "-c:v", "rawvideo", "-enc_time_base", "1:60000", "-threads:v", "1",
           "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        i = 0
        try:
            while raw := process.stdout.read(W * H * 3):
                if len(raw) != W * H * 3:
                    raise RuntimeError("Quadro FFmpeg incompleto")
                yield (i if wanted is None else wanted[i]), np.frombuffer(raw, np.uint8).reshape((H, W, 3))
                i += 1
            if process.wait() or (wanted is not None and i != len(wanted)):
                raise RuntimeError(f"Extração incompleta de {path}: {i}")
        finally:
            if process.poll() is None:
                process.terminate()


def tight(mask):
    y, x = np.nonzero(mask)
    return None if not len(x) else [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]


def chroma(image, limitar_altura=True):
    """Pseudoanotação para treinamento e controle cromático, sem SAM."""
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    mask = ((r-g >= 16) & (b-g >= 15) & (r > 73) & (b > 75)).astype(np.uint8)
    if limitar_altura:
        height = image.shape[0]
        mask[:height//5] = 0
        mask[height*7//10:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, props, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = props[1:, cv2.CC_STAT_AREA] >= 32
    return keep[labels]


def ref_mask(polygons, shape=(H, W)):
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32) * 2], 1)
    return mask.astype(bool)


def geometry(mask, scale_x=SCALE, scale_y=SCALE):
    y, x = np.nonzero(mask)
    if not len(x):
        return {}
    span_x, span_y = np.ptp(x)+1, np.ptp(y)+1
    dx, dy = (x-x.mean())*scale_x, (y-y.mean())*scale_y
    mxx, myy, mxy = np.mean(dx*dx), np.mean(dy*dy), np.mean(dx*dy)
    eccentricity = np.hypot(mxx-myy, 2*mxy) / max(mxx+myy, 1e-10)
    largura, altura = span_x*scale_x, span_y*scale_y
    return dict(area_px2=float(len(x)*scale_x*scale_y), largura_px=float(largura), altura_px=float(altura),
                razao_largura_altura=float(largura/altura), fracao=float(len(x)/mask.size),
                cx_px=float((x.mean()+0.5)*scale_x-0.5), cy_px=float((y.mean()+0.5)*scale_y-0.5),
                orientacao_deg=float(np.degrees(0.5*np.arctan2(2*mxy,mxx-myy)) % 180) if eccentricity >= .1 else None,
                anisotropia=float(eccentricity))
