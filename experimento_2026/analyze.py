"""Inferência experimental, comparação pareada e descritores temporais."""
import argparse
import csv
import importlib.metadata
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import SAM, YOLO

from core import CFG, H, ROOT, W, binary, chroma, csv_save, frames, geometry, json_save, ref_mask, sha, tight
import json


def iou(a, b):
    if a is None or b is None:
        return 0.0
    overlap = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0, min(a[3],b[3])-max(a[1],b[1]))
    return overlap / max(1e-9, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap)


def all_detections(model, images, device, imgsz=None):
    results = model.predict(images, verbose=False, conf=.001, iou=CFG["nms"], imgsz=imgsz or CFG["imgsz"],
                            device=device, max_det=20)
    return [[(list(map(float, row[:4])), float(row[4])) for row in result.boxes.data.cpu().numpy()]
            for result in results]


def pink_point(image, box):
    """Obtém um ponto positivo no interior cromático da caixa, quando presente."""
    if box is None:
        return None
    height, width = image.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    rose = chroma(image[y1:y2, x1:x2], limitar_altura=False)
    if rose.sum() < 32:
        return None
    distance = cv2.distanceTransform(np.pad(rose.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    return [int(x+x1), int(y+y1)]


def segment(model, image, box, device, imgsz=None, point=None):
    height, width = image.shape[:2]
    if box is None:
        return np.zeros((height, width), dtype=bool)
    x1,y1,x2,y2 = box
    margin = max(22, int(.24*max(x2-x1,y2-y1)))
    left, top = max(0,int(x1)-margin), max(0,int(y1)-margin)
    right, bottom = min(width,int(np.ceil(x2))+margin), min(height,int(np.ceil(y2))+margin)
    crop = np.ascontiguousarray(image[top:bottom, left:right])
    prompt = [x1-left,y1-top,x2-left,y2-top]
    extras = {"points": [[point[0]-left, point[1]-top]], "labels": [1]} if point is not None else {}
    result = model.predict(crop, bboxes=[prompt], imgsz=imgsz or CFG["sam_imgsz"], verbose=False, device=device, **extras)[0]
    mask = np.zeros((height, width), dtype=bool)
    if result.masks is not None and len(result.masks.data):
        local = result.masks.data[0].cpu().numpy().astype(np.uint8)
        if local.shape != crop.shape[:2]:
            raise ValueError(f"Máscara SAM fora da grade da região: {local.shape}, {crop.shape[:2]}")
        mask[top:bottom,left:right] = local > 0
    return mask


def ranked_matches(cases, threshold, minimum=0.0):
    predictions = sorted([(score, i, box) for i, case in enumerate(cases)
                          for box, score in case["pred"] if score >= minimum],
                         key=lambda p: -p[0])
    assigned = set()
    matches = []
    for _, i, box in predictions:
        hit = i not in assigned and iou(box, cases[i]["ref"]) >= threshold
        if hit:
            assigned.add(i)
        matches.append(hit)
    return np.asarray(matches, dtype=bool)


def metrics(cases):
    positives = sum(case["ref"] is not None for case in cases)
    operational = ranked_matches(cases, .50, CFG["confidence"])
    tp, fp = int(operational.sum()), int((~operational).sum())
    aps = []
    for threshold in np.arange(50,100,5)/100:
        ranks = ranked_matches(cases, threshold)
        recall = np.cumsum(ranks)/positives
        precision = np.cumsum(ranks)/np.arange(1,len(ranks)+1)
        aps.append(float(np.mean([precision[recall>=r].max(initial=0) for r in np.linspace(0,1,101)])))
    return dict(positivos=positives, negativos=len(cases)-positives, tp=tp, fp=fp, fn=positives-tp,
                precisao=(tp/(tp+fp)) if tp+fp else None, revocacao=tp/positives,
                AP50=aps[0], mAP50_95=float(np.mean(aps)))


def compare_mask(mask, ref):
    intersection = np.count_nonzero(mask & ref)
    return float(intersection / np.count_nonzero(mask | ref)), float(2*intersection / (mask.sum()+ref.sum()))


def mark(image, mask=None, box=None, ref=None, caption=None, center=None):
    pic = image.copy()
    if mask is not None and mask.any():
        pic[mask] = np.round(.65*pic[mask]+.35*np.array([92,211,255])).astype(np.uint8)
        contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pic,contours,-1,(92,211,255),1)
    if ref is not None:
        contours,_ = cv2.findContours(ref.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pic,contours,-1,(170,255,63),2)
    if box is not None:
        x1,y1,x2,y2 = map(round,box)
        cv2.rectangle(pic,(x1,y1),(x2,y2),(255,234,45),2)
    if center:
        cv2.drawMarker(pic, center, (41,232,255), cv2.MARKER_CROSS, 13, 2)
    if caption:
        cv2.rectangle(pic,(0,0),(min(W,len(caption)*10+22),31),(30,32,25),-1)
        cv2.putText(pic,caption,(9,22),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
    return pic


def temporal(suffix, active, t, previous, tracked):
    prefix = suffix + "_"
    d = {prefix+k:v for k,v in active.items()}
    if not active:
        return d, None
    center = (active["cx_px"], active["cy_px"])
    if previous:
        gx, gy = center[0]-previous[0][0], center[1]-previous[0][1]
        dt = t-previous[1]
        if dt <= .30 and math.hypot(gx,gy) <= 180:
            tracked[0] += math.hypot(gx,gy)
            d.update({prefix+"dx_px": gx, prefix+"dy_px": gy, prefix+"dt_s": dt,
                      prefix+"taxa_px_s": math.hypot(gx,gy)/dt, prefix+"passo_valido": True})
        else:
            d[prefix+"passo_valido"] = False
    else:
        d[prefix+"passo_valido"] = False
    return d, (center,t)


def plot_series(rows, seq, output):
    plt.rcParams.update({"figure.facecolor":"#fcfbf6","axes.facecolor":"#fcfbf6","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(4,1,figsize=(10,8.6),sharex=True,layout="constrained")
    fig.suptitle(f"{seq} | evolução aparente em coordenadas da imagem",fontsize=16,x=.05,ha="left")
    t = [float(r["t_s"]) for r in rows]
    sampled = [r for r in rows if r["sam_estado"] != "entre_amostras"]
    d_missing = np.asarray([not r["yolo_detectou"] for r in rows],dtype=bool)
    tick = np.r_[t, t[-1]+np.median(np.diff(t))]
    starts = np.flatnonzero(d_missing & ~np.r_[False,d_missing[:-1]])
    stops = np.flatnonzero(d_missing & ~np.r_[d_missing[1:],False]) + 1
    cols = [("#ad4368","cor"),("#1e6275","sam")]
    for k, (field,label) in enumerate([("area_px2","Área (px²)"),("cx_px","Centroide x (px)"),
                                      ("cy_px","Centroide y (px)"),("orientacao_deg","Eixo (° axial)")]):
        for ax0, ax1 in zip(starts,stops):
            axes[k].axvspan(tick[ax0],tick[ax1],alpha=.14,color="#88766a",lw=0)
        for color,suffix in cols:
            data = sampled if suffix=="sam" else rows
            color_label = "YOLO + MobileSAM (amostrado)" if suffix=="sam" else "Controle cromático (todos os quadros)"
            axes[k].plot([float(r["t_s"]) for r in data],
                         [r.get(suffix+"_"+field) if r.get(suffix+"_"+field) is not None else np.nan for r in data],
                         "o-" if suffix=="sam" and field!="orientacao_deg" else "." if field=="orientacao_deg" else "-",
                         ms=2.5,lw=1.2,color=color,label=color_label)
        axes[k].set_ylabel(label)
        axes[k].grid(axis="y",alpha=.24)
    axes[0].fill_between([],[],[],alpha=.15,color="#88766a",label="YOLO sem caixa ≥ 0,25")
    axes[0].legend(frameon=False,fontsize=9,ncols=2,loc="upper left")
    axes[3].set_xlabel("Tempo a partir do primeiro PTS (s)")
    axes[3].set_ylim(0,180)
    fig.savefig(output/f"{seq}_temporal.png",dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.2,4.55),layout="constrained")
    for suffix,color in [("cor","#ad4368"),("sam","#1e6275")]:
        data = [r for r in rows if r.get(suffix+"_cx_px") is not None]
        if data:
            dots=ax.scatter([r[suffix+"_cx_px"] for r in data],[r[suffix+"_cy_px"] for r in data],
                            c=[float(r["t_s"]) for r in data],cmap="viridis",s=12 if suffix=="sam" else 6,
                            marker="s" if suffix=="sam" else ".",vmin=0,vmax=t[-1],
                            label="MobileSAM" if suffix=="sam" else "Cor")
    if ax.collections:
        fig.colorbar(dots,ax=ax,label="Tempo (s)")
        ax.legend(loc="upper left",frameon=False)
    ax.set(xlim=(0,2*W),ylim=(2*H,0),xlabel="x da imagem (px)",ylabel="y da imagem (px)",
           title=f"{seq} | posições observadas do centroide")
    ax.set_aspect("equal",adjustable="box")
    fig.savefig(output/f"{seq}_centroides.png",dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(4,1,figsize=(9.4,7.6),sharex=True,layout="constrained")
    fig.suptitle(f"{seq} | dimensões e taxa aparente",fontsize=15,x=.05,ha="left")
    for ax,(field,label) in zip(axes,[("largura_px","Largura (px)"),("altura_px","Altura (px)"),
                                    ("fracao","Fração da imagem"),("taxa_px_s","Taxa (px/s)")]):
        for color,suffix in cols:
            data = sampled if suffix=="sam" else rows
            ax.plot([float(r["t_s"]) for r in data],
                    [r.get(suffix+"_"+field) if r.get(suffix+"_"+field) is not None else np.nan for r in data],
                    "." if field=="taxa_px_s" else "-",lw=1,ms=3,color=color,label=suffix)
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(labels=["Controle cromático","MobileSAM"],frameon=False)
    axes[-1].set_xlabel("Tempo a partir do primeiro PTS (s)")
    fig.savefig(output/f"{seq}_dimensoes.png",dpi=155)
    plt.close(fig)


def make_montage(samples, output):
    for group in (samples[i:i+4] for i in range(0,len(samples),4)):
        if group:
            img = np.vstack([np.hstack([cv2.resize(pic,(480,270),interpolation=cv2.INTER_AREA)
                                       for pic in pictures]) for _,pictures in group])
            cv2.imwrite(str(output/f"comparacao_{group[0][0]:04}.jpg"),img,[cv2.IMWRITE_JPEG_QUALITY,92])


def process(args, seq, sam, sr):
    fold = "M2" if seq == "M1" else "M1"
    weight = args.weights / f"treino_{fold}" / "weights" / "last.pt"
    model = YOLO(str(weight.resolve()))
    directory = args.out / seq
    vis = directory / "exemplos"
    vis.mkdir(parents=True,exist_ok=True)
    mask_dir = directory / "mascaras"
    mask_dir.mkdir(exist_ok=True)
    refs = json.loads((ROOT/"referencia.json").read_text(encoding="utf-8"))
    annotations = {int(i): value for i,value in refs["anotacoes"][seq].items()}
    controls = {a["frame"]:a["regiao"] for a in refs["negativos"] if a["seq"]==seq}
    cases = {mode:[] for mode in ("original","bicubica","fsrcnn")}
    with (args.meta / f"{seq}_quadros_pts.csv").open(encoding="utf-8") as handle:
        stamps = list(csv.DictReader(handle))
    rows, raw, comparisons, samples = [], [], [], []
    metrics_requested = not args.sem_sr
    config = dict(checkpoint=str(weight.relative_to(args.weights)), sha_yolo=sha(weight),
                  sha_sam=sha(args.assets/"mobile_sam.pt"), sha_fsrcnn=sha(args.assets/"FSRCNN_x2.pb"),
                  config=CFG, python=sys.version.split()[0], dispositivo=args.device, threads=torch.get_num_threads(),
                  versoes={m:importlib.metadata.version(m) for m in ["torch","torchvision","ultralytics","numpy",
                                                                   "opencv-contrib-python","matplotlib"]})
    json_save(directory/"execucao.json",config)
    previous = {"cor":None,"sam":None}
    distance = {"cor":[0.0],"sam":[0.0]}
    preview_path = directory/"video_anotado.mp4"
    preview = [binary("ffmpeg"),"-nostdin","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgr24",
               "-video_size",f"{W}x{H}","-framerate","30","-i","pipe:0","-an","-c:v","libx264","-threads","2",
               "-preset","veryfast","-crf","24","-pix_fmt","yuv420p","-movflags","+faststart",str(preview_path)]
    with subprocess.Popen(preview, stdin=subprocess.PIPE) as video:
        batch = []
        for frame,picture in frames(args.data / CFG["data"][seq]["file"]):
            batch.append((frame,picture))
            if len(batch) < 8 and frame < len(stamps)-1:
                continue
            batch_boxes = all_detections(model,[im for _,im in batch],args.device)
            for (i,image),pred in zip(batch,batch_boxes):
                if i%100==0:
                    print(f"{seq}: {i}/{len(stamps)}",flush=True)
                stamp = dict(stamps[i])
                t = float(stamp["t_s"])
                top = pred[0] if pred and pred[0][1] >= CFG["confidence"] else (None,None)
                box, score = top
                row = dict(stamp, yolo_detectou=box is not None, confianca=score, n_caixas_limiar=sum(s>=CFG["confidence"] for _,s in pred))
                if box is not None:
                    row.update(zip(("x1_px","y1_px","x2_px","y2_px"),[float(k*2) for k in box]))
                cor = chroma(image)
                gcor = geometry(cor)
                row["cor_estado"] = "mascara" if gcor else "sem_pixels"
                attrs,previous["cor"] = temporal("cor",gcor,t,previous["cor"],distance["cor"])
                row.update(attrs)
                sampled = i%CFG["sam_step"]==0 or i in annotations
                auto = None
                if sampled:
                    auto = segment(sam,image,box,args.device)
                    gm = geometry(auto)
                    attrs,previous["sam"] = temporal("sam",gm,t,previous["sam"],distance["sam"])
                    row.update(attrs)
                    row["sam_estado"] = ("mascara" if gm else "mascara_vazia") if box is not None else "sem_caixa"
                else:
                    row["sam_estado"] = "entre_amostras"
                    if box is None:
                        previous["sam"] = None
                if sampled and auto.any():
                    cv2.imwrite(str(mask_dir/f"{i:04}.png"),auto.astype(np.uint8)*255)
                rows.append(row)
                raw.extend(dict(quadro=i, modo="original", confianca=s, x1=b[0]*2,y1=b[1]*2,x2=b[2]*2,y2=b[3]*2)
                           for b,s in pred)
                display = auto if auto is not None and auto.any() else cor
                g = geometry(display)
                marker = (round(g["cx_px"]/2),round(g["cy_px"]/2)) if g else None
                method = "MobileSAM" if auto is not None and auto.any() else "cor"
                preview_img=mark(image,display,box,caption=f"{seq} | {i:04d}   {t:06.2f}s | {method} | YOLO: {'sim' if box else 'sem caixa'}",
                                 center=marker)
                video.stdin.write(preview_img.tobytes())
                if i in annotations:
                    contrast,polys = annotations[i]
                    ref = ref_mask(polys)
                    cv2.imwrite(str(vis/f"{i:04}_ref.png"),ref.astype(np.uint8)*255)
                    bb_ref = tight(ref)
                    variants=[("original",image,pred,auto)]
                    if metrics_requested:
                        low=cv2.resize(image,(W//2,H//2),interpolation=cv2.INTER_AREA)
                        bic=cv2.resize(low,(W,H),interpolation=cv2.INTER_CUBIC)
                        enhanced=sr.upsample(low)
                        variants.extend((mode,src,predicted,None) for (mode,src),predicted in
                                        zip([("bicubica",bic),("fsrcnn",enhanced)],all_detections(model,[bic,enhanced],args.device)))
                    visuals=[mark(image,ref=ref,caption=f"{seq} {i:04} | ref. {contrast}")]
                    for mode, src, predictions, mask in variants:
                        mb, ms = predictions[0] if predictions and predictions[0][1]>=CFG["confidence"] else (None,None)
                        if mask is None:
                            mask=segment(sam,src,mb,args.device)
                        cases[mode].append(dict(ref=bb_ref,pred=predictions))
                        j,d=compare_mask(mask,ref)
                        chroma_iou,_=compare_mask(cor,ref)
                        x1,y1,x2,y2=bb_ref
                        ref_region=np.s_[y1:y2,x1:x2]
                        comparison = dict(quadro=i, t_s=t, contraste=contrast, variante=mode, score_yolo=ms,
                                          pred_bbox_px=[x*2 for x in mb] if mb else None,
                                          ref_bbox_px=[x*2 for x in bb_ref], iou_caixa=iou(mb,bb_ref),
                                          iou_sam=j,dice_sam=d,iou_cor_original=chroma_iou,
                                          erro_absoluto_medio_rgb_roi=float(np.mean(cv2.absdiff(src[ref_region],image[ref_region]))),
                                          mascara_sam_presente=bool(mask.any()), area_ref_px2=geometry(ref)["area_px2"],
                                          **geometry(mask))
                        if i in (0,120,240,420):
                            oracle=segment(sam,src,bb_ref,args.device)
                            comparison["iou_sam_caixa_referencia"],comparison["dice_sam_caixa_referencia"]=compare_mask(oracle,ref)
                            cv2.imwrite(str(vis/f"{i:04}_{mode}_prompt_referencia.jpg"),
                                        mark(src,oracle,bb_ref,ref,caption=f"Diagnostico SAM | caixa de referencia | {mode}"))
                            if mode=="original" and mb is None and predictions:
                                candidate, candidate_score=predictions[0]
                                candidate_mask=segment(sam,src,candidate,args.device)
                                comparison["score_caixa_baixa_confianca"]=candidate_score
                                comparison["iou_caixa_baixa_confianca"]=iou(candidate,bb_ref)
                                comparison["iou_sam_caixa_baixa_confianca"]=compare_mask(candidate_mask,ref)[0]
                                cv2.imwrite(str(vis/f"{i:04}_prompt_yolo_fraco.jpg"),
                                            mark(src,candidate_mask,candidate,ref,
                                                 caption=f"Diagnostico SAM | YOLO baixa confianca {candidate_score:.3f}"))
                        comparisons.append(comparison)
                        info = f"{mode} | IoU caixa {comparison['iou_caixa']:.2f} | SAM {j:.2f}"
                        visuals.append(mark(src,mask,mb,ref,caption=info))
                        if mode != "original":
                            cv2.imwrite(str(vis/f"{i:04}_{mode}_mascara.png"),mask.astype(np.uint8)*255)
                            raw.extend(dict(quadro=i,modo=mode,confianca=s,x1=b[0]*2,y1=b[1]*2,x2=b[2]*2,y2=b[3]*2)
                                       for b,s in predictions)
                    samples.append((i,visuals))
                    cv2.imwrite(str(vis/f"{i:04}_original.jpg"),image,[cv2.IMWRITE_JPEG_QUALITY,92])
                    if metrics_requested:
                        cv2.imwrite(str(vis/f"{i:04}_baixa.jpg"),low,[cv2.IMWRITE_JPEG_QUALITY,92])
                        cv2.imwrite(str(vis/f"{i:04}_sr.jpg"),enhanced,[cv2.IMWRITE_JPEG_QUALITY,92])
                        if i in (0,240,420):
                            detail=[]
                            roi=np.s_[max(0,y1-16):min(H,y2+18),max(0,x1-16):min(W,x2+18)]
                            for label,img in (("original",image),("bicubica",bic),("FSRCNN x2",enhanced)):
                                panel=cv2.resize(img[roi],(440,220),interpolation=cv2.INTER_NEAREST)
                                header=np.full((28,440,3),27,np.uint8)
                                cv2.putText(header,label,(10,20),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,cv2.LINE_AA)
                                detail.append(np.vstack((header,panel)))
                            cv2.imwrite(str(vis/f"{i:04}_detalhe_sr.jpg"),np.hstack(detail),[cv2.IMWRITE_JPEG_QUALITY,95])
                if i in controls:
                    left,top_,right,bottom=[a*2 for a in controls[i]]
                    control=image[top_:bottom,left:right]
                    control=cv2.resize(control,(W,H),interpolation=cv2.INTER_AREA)
                    sources=[("original",control)]
                    if metrics_requested:
                        down=cv2.resize(control,(W//2,H//2),interpolation=cv2.INTER_AREA)
                        sources.extend([("bicubica",cv2.resize(down,(W,H),interpolation=cv2.INTER_CUBIC)),("fsrcnn",sr.upsample(down))])
                    detections=all_detections(model,[im for _,im in sources],args.device)
                    for (mode,src),boxes in zip(sources,detections):
                        cases[mode].append(dict(ref=None,pred=boxes))
                        hit=next((b for b,s in boxes if s>=CFG["confidence"]),None)
                        raw.extend(dict(quadro=i, modo=mode+"_negativo", confianca=s, x1=b[0]*2,y1=b[1]*2,x2=b[2]*2,y2=b[3]*2)
                                   for b,s in boxes)
                        cv2.imwrite(str(vis/f"{i:04}_{mode}_negativo.jpg"),mark(src,box=hit,caption=f"Controle sem pluma | {mode}"))
            batch=[]
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Falha ao codificar o vídeo anotado")
    if len(rows)!=len(stamps):
        raise ValueError("Divergência entre número de frames e PTS")
    make_montage(samples,vis)
    csv_save(directory/"por_quadro.csv",rows)
    csv_save(directory/"predicoes.csv",raw)
    csv_save(directory/"comparacao_referencia.csv",comparisons)
    summary=[]
    for mode,c in cases.items():
        if c:
            comp=[r for r in comparisons if r["variante"]==mode]
            ok=[r for r in comp if r["mascara_sam_presente"]]
            summary.append(dict(variante=mode, **metrics(c),
                                negativos_fp=sum(any(s>=CFG["confidence"] for _,s in case["pred"]) for case in c if case["ref"] is None),
                                iou_sam_medio_todos=float(np.mean([r["iou_sam"] for r in comp])),
                                dice_sam_medio_todos=float(np.mean([r["dice_sam"] for r in comp])),
                                iou_sam_medio_com_mascara=float(np.mean([r["iou_sam"] for r in ok])) if ok else None,
                                iou_cor_medio=float(np.mean([r["iou_cor_original"] for r in comp])),n_mascaras_sam=len(ok)))
    csv_save(directory/"metricas.csv",summary)
    gstats={}
    for suffix in ("sam","cor"):
        good=[r for r in rows if suffix+"_cx_px" in r]
        rates=[r[suffix+"_taxa_px_s"] for r in good if suffix+"_taxa_px_s" in r]
        if good:
            p=good[0]; q=good[-1]
            gstats[suffix]=dict(n_mascaras=len(good), primeiro_quadro=p["quadro"],ultimo_quadro=q["quadro"],
                                area_mediana_px2=float(np.median([r[suffix+"_area_px2"] for r in good])),
                                max_area_px2=max(r[suffix+"_area_px2"] for r in good),
                                largura_mediana_px=float(np.median([r[suffix+"_largura_px"] for r in good])),
                                altura_mediana_px=float(np.median([r[suffix+"_altura_px"] for r in good])),
                                fracao_mediana=float(np.median([r[suffix+"_fracao"] for r in good])),
                                dx_extremos_px=q[suffix+"_cx_px"]-p[suffix+"_cx_px"],
                                dy_extremos_px=q[suffix+"_cy_px"]-p[suffix+"_cy_px"],
                                caminho_amostrado_px=distance[suffix][0],
                                taxa_mediana_px_s=float(np.median(rates)) if rates else None, n_passos=len(rates))
    json_save(directory/"resumo.json",dict(n_frames=len(rows),n_yolo=sum(r["yolo_detectou"] for r in rows),
                                           n_sam_agendado=sum(r["sam_estado"]!="entre_amostras" for r in rows),
                                           geometria=gstats,metricas=summary))
    plot_series(rows,seq,directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data","assets","out","meta","weights"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seq",nargs="+",choices=["M1","M2"],default=["M1","M2"])
    parser.add_argument("--sem-sr",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(int(os.getenv("PLUMA_THREADS", CFG["threads"])))
    sr=cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(args.assets/"FSRCNN_x2.pb"))
    sr.setModel("fsrcnn",2)
    sam=SAM(str((args.assets/"mobile_sam.pt").resolve()))
    for seq in args.seq:
        process(args,seq,sam,sr)


if __name__=="__main__":
    main()
