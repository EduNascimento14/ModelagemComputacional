"""Analisa uma imagem ou um vídeo com pesos congelados e gera medidas auditáveis."""
import argparse
import csv
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from subprocess import PIPE, Popen

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import SAM, YOLO, __version__ as ultralytics_version

from analyze import iou, pink_point, segment
from ocupacao import overlay_map
from propostas import expandir, opcao_rosa
from core import CFG, binary, chroma, csv_save, geometry, json_save, probe, sha, tight

IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
PLUME = (255, 169, 61)
COLORS = {"YOLO+SAM": "#217089", "cor+SAM": "#a04371", "cromatico_rosa": "#b47b22"}


def frame_rate(stream):
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(stream.get(field, "0/0")))
            if 0 < fps <= 1000:
                return fps
        except (ValueError, ZeroDivisionError):
            continue
    return None


class Media:
    """Grade nativa após orientação e grade de trabalho sem mudança intencional de proporção."""

    def __init__(self, path, max_side):
        self.path = path.resolve()
        self.image = path.suffix.lower() in IMAGE_FORMATS
        self.rotation = 0
        self.fps = None
        self.sar = None
        if self.image:
            with Image.open(path) as photo:
                self.rotation = int(photo.getexif().get(274, 1))
                rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
            self.picture = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self.native_h, self.native_w = self.picture.shape[:2]
            self.times = [0.0]
            self.time_source = "imagem unica"
        else:
            info = probe(path, "-select_streams", "v:0", "-show_streams", "-show_frames",
                         "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,sample_aspect_ratio:"
                         "stream_side_data=rotation:frame=best_effort_timestamp_time,pts_time")
            if not info.get("streams") or not info.get("frames"):
                raise ValueError("A entrada precisa conter uma faixa de vídeo decodificável.")
            stream = info["streams"][0]
            self.native_w, self.native_h = stream["width"], stream["height"]
            self.sar = stream.get("sample_aspect_ratio")
            self.rotation = next((int(s["rotation"]) for s in stream.get("side_data_list", []) if "rotation" in s), 0)
            if self.rotation % 90:
                raise ValueError("A matriz do vídeo indica rotação oblíqua. Exporte a orientação desejada primeiro.")
            if self.rotation % 180:
                self.native_w, self.native_h = self.native_h, self.native_w
            self.fps = frame_rate(stream)
            try:
                pts = [float(f.get("best_effort_timestamp_time", f.get("pts_time"))) for f in info["frames"]]
                if not all(math.isfinite(x) for x in pts) or np.any(np.diff(pts) <= 0):
                    raise ValueError("PTS inválido ou não crescente")
                self.times = [round(x-pts[0], 6) for x in pts]
                self.time_source = "PTS FFprobe relativo ao primeiro quadro"
            except (TypeError, ValueError):
                if self.fps is None:
                    raise ValueError("Vídeo sem PTS válidos e sem taxa nominal utilizável.")
                self.times = [i/self.fps for i in range(len(info["frames"]))]
                self.time_source = "taxa nominal estimada, PTS ausentes ou inválidos"
            if self.fps is None:
                self.fps = float(1/np.median(np.diff(self.times))) if len(self.times)>1 else 1.0
        factor = min(1.0, max_side / max(self.native_w,self.native_h))
        self.width = max(1, round(self.native_w*factor))
        self.height = max(1, round(self.native_h*factor))
        self.scale_x, self.scale_y = self.native_w/self.width, self.native_h/self.height

    def frames(self, selected=None):
        if self.image:
            img = cv2.resize(self.picture, (self.width,self.height), interpolation=cv2.INTER_AREA)
            yield 0,img
            return
        selector = "" if selected is None else "select='" + "+".join(f"eq(n,{i})" for i in selected) + "',"
        cmd = [binary("ffmpeg"), "-v", "error", "-nostdin", "-threads", "3", "-filter_threads", "2",
               "-i", str(self.path), "-map", "0:v:0", "-an", "-vf",
               f"{selector}scale={self.width}:{self.height}:flags=area:out_range=pc",
               "-fps_mode", "passthrough", "-c:v", "rawvideo", "-enc_time_base", "1:60000", "-threads:v", "1",
               "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
        expected = len(self.times) if selected is None else len(selected)
        size = self.width*self.height*3
        with Popen(cmd,stdout=PIPE) as proc:
            count=0
            try:
                while raw := proc.stdout.read(size):
                    if len(raw)!=size:
                        raise RuntimeError("Quadro incompleto na leitura FFmpeg.")
                    idx=count if selected is None else selected[count]
                    yield idx,np.frombuffer(raw,np.uint8).reshape(self.height,self.width,3)
                    count+=1
                if proc.wait() or count!=expected:
                    raise RuntimeError(f"FFmpeg entregou {count} quadros de {expected}.")
            finally:
                if proc.poll() is None:
                    proc.terminate()

    def public_info(self):
        return dict(tipo="imagem" if self.image else "video", arquivo=self.path.name, sha256=sha(self.path),
                    quadros=len(self.times), origem_temporal=self.time_source, fps_previa=self.fps,
                    duracao_pts_s=self.times[-1], largura_nativa_px=self.native_w, altura_nativa_px=self.native_h,
                    largura_trabalho=self.width, altura_trabalho=self.height,
                    orientacao_exif=self.rotation if self.image else None,
                    rotacao_video_deg=None if self.image else self.rotation, aspecto_amostra=self.sar)


def read_volume(path):
    if path is None:
        return None
    obj=json.loads(path.read_text(encoding="utf-8"))
    names=("escala_m_por_px","profundidade_m","fator_forma")
    for field in names:
        values=obj[field]
        if isinstance(values,(int,float)):
            values=[values]*3
        if (len(values)!=3 or sorted(values)!=values or
                not all(math.isfinite(x) and x>0 for x in values)):
            raise ValueError(f"{field} deve ter três valores positivos em ordem crescente ou um só valor.")
        obj[field]=values
    if obj["fator_forma"][-1]>1 or not obj["calibracao"].strip() or not obj["hipotese_geometrica"].strip():
        raise ValueError("Registre método de calibração, hipótese geométrica e fator de forma no intervalo (0,1].")
    return obj


def volume_fields(measures, assumptions):
    if assumptions is None:
        return {"estado_volume":"indeterminado_sem_calibracao"}
    if not measures:
        return {"estado_volume":"indeterminado_sem_mascara"}
    scale,depth,shape=(assumptions[k] for k in ("escala_m_por_px","profundidade_m","fator_forma"))
    area=measures["area_px2"]
    inf,nom,sup=[area*s*s*h*f for s,h,f in zip(scale,depth,shape)]
    return dict(estado_volume="estimativa_condicional",area_m2_condicional=area*scale[1]**2,
                volume_m3_inf=inf,volume_m3_nominal=nom,volume_m3_sup=sup)


def overlay(image, mask, metrics, media, box):
    out=image.copy()
    if mask.any():
        out[mask]=(out[mask]*.58+np.array(PLUME[::-1])*.42).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,PLUME[::-1],2,cv2.LINE_AA)
        x=(metrics["cx_px"]+.5)/media.scale_x-.5
        y=(metrics["cy_px"]+.5)/media.scale_y-.5
        angle=metrics["orientacao_deg"]
        if angle is not None:
            length=.42*max(metrics["largura_px"],metrics["altura_px"])
            dx=math.cos(math.radians(angle))*length/media.scale_x
            dy=math.sin(math.radians(angle))*length/media.scale_y
            start=(round(x-dx),round(y-dy))
            end=(round(x+dx),round(y+dy))
            cv2.line(out,start,end,(255,244,237),4,cv2.LINE_AA)
            cv2.line(out,start,end,(86,60,35),2,cv2.LINE_AA)
        cv2.drawMarker(out,(round(x),round(y)),(255,255,255),cv2.MARKER_CROSS,14,4,cv2.LINE_AA)
        cv2.drawMarker(out,(round(x),round(y)),(82,49,22),cv2.MARKER_CROSS,14,2,cv2.LINE_AA)
    if box is not None:
        x1,y1,x2,y2=map(round,box)
        cv2.rectangle(out,(x1,y1),(x2,y2),(255,232,81),1)
    return out


def figure_panel(image, mask, metrics, media, row, caption, output):
    box=row["caixa_trabalho"]
    content=[Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),
             Image.fromarray(mask.astype(np.uint8)*255).convert("RGB"),
             Image.fromarray(cv2.cvtColor(overlay(image,mask,metrics,media,box),cv2.COLOR_BGR2RGB))]
    width=1216
    canvas=Image.new("RGB",(width,455),"#ecf3f5")
    d=ImageDraw.Draw(canvas)
    title=ImageFont.truetype(str(FONT_DIR/"DejaVuSans-Bold.ttf"),25)
    if d.textlength(caption,font=title)>1170:
        size=max(12,int(25*1170/d.textlength(caption,font=title)))
        title=ImageFont.truetype(str(FONT_DIR/"DejaVuSans-Bold.ttf"),size)
    label=ImageFont.truetype(str(FONT_DIR/"DejaVuSans.ttf"),19)
    small=ImageFont.truetype(str(FONT_DIR/"DejaVuSans.ttf"),16)
    d.rectangle((0,0,width,80),fill="#18333d")
    d.text((19,11),caption,font=title,fill="white")
    position=f"Quadro {row['quadro']:04d}  |  {row['t_s']:.3f} s" if not media.image else "Imagem avulsa"
    d.text((19,45),f"{position}  |  Máscara: {row['metodo_mascara']}  |  YOLO + SAM: {row['estado_yolo_sam']}",
           font=label,fill="#deedf1")
    for i,(im,heading) in enumerate(zip(content,("Quadro original","Máscara binária","Sobreposição"))):
        x=17+i*397
        d.text((x,93),heading,font=label,fill="#18333d")
        d.rectangle((x,123,x+383,389),fill="#16262d")
        resample=Image.Resampling.NEAREST if i==1 else Image.Resampling.LANCZOS
        im.thumbnail((384,267),resample)
        canvas.paste(im,(x+(384-im.width)//2,123+(267-im.height)//2))
    for x,color,word in [(19,"white","Máscara  •  branco: pluma"),(283,"black","preto: fundo"),
                         (461,PLUME,"Contorno e preenchimento: pluma"),(809,"#18333d","Cruz: centroide  |  linha: eixo principal")]:
        d.rectangle((x,416,x+17,433),fill=color,outline="#81949d")
        d.text((x+25,414),word,font=small,fill="#18333d")
    canvas.save(output,quality=94,subsampling=0)


def contrast(image, mask):
    pixels=mask.astype(np.uint8)
    outside=cv2.dilate(pixels,np.ones((9,9),np.uint8)).astype(bool) & ~mask
    if not mask.any() or not outside.any():
        return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return abs(float(np.median(gray[mask]))-float(np.median(gray[outside])))


def choose_panels(rows, still):
    if still:
        return {0:"Análise da imagem"}
    n=len(rows)
    a,b=max(1,n//4),max(2,3*n//4)
    early=next((r for r in rows[:a] if r.get("area_px2")),rows[0])
    middle=max(rows[a:b] or rows,key=lambda r:r.get("area_px2",0))
    late=rows[-1]
    final=("Dissipação aparente no trecho final" if middle.get("area_px2") and
           late["metodo_mascara"]==middle["metodo_mascara"] and
           late.get("area_px2",0)<.65*middle["area_px2"] else "Trecho final do vídeo")
    chosen=[(early,"Início registrado"),(middle,"Desenvolvimento"),(late,final)]
    weak=[r for r in rows if r.get("contraste_cinza_abs") is not None]
    if weak:
        chosen.append((min(weak,key=lambda r:r["contraste_cinza_abs"]),"Baixo contraste local"))
    failures=[r for r in rows if r["estado_yolo_sam"]!="mascara"]
    if failures:
        used={r["quadro"] for r,_ in chosen}
        failed=next((r for r in failures if r["quadro"] not in used),failures[0])
        chosen.append((failed,"Falha de detecção ou segmentação"))
    panels={}
    for row,reason in chosen:
        index=row["quadro"]
        panels.setdefault(index,reason)
        if reason!=panels[index] and reason in {"Baixo contraste local","Falha de detecção ou segmentação"}:
            panels[index]+=" | "+reason
    return panels


def record_motion(row, previous):
    if previous is None or row["metodo_mascara"]!=previous["metodo_mascara"] or "cx_px" not in row or "cx_px" not in previous:
        return
    dt=row["t_s"]-previous["t_s"]
    if dt<=0 or dt>.5:
        return
    dx,dy=row["cx_px"]-previous["cx_px"],row["cy_px"]-previous["cy_px"]
    dist=math.hypot(dx,dy)
    row.update(dict(dx_px=dx,dy_px=dy,deslocamento_px=dist,dt_s=dt,taxa_px_s=dist/dt))


def write_plots(rows, accum, media, out):
    times=[r["t_s"] for r in rows]
    fig, axes=plt.subplots(7,1,figsize=(10.9,11.3),sharex=True,layout="constrained")
    fig.suptitle(f"{media.path.stem} | evolução por quadro",fontsize=15)
    fields=(("area_px2","Área (px²)"),("largura_px","Largura (px)"),("altura_px","Altura (px)"),
            ("fracao","Fração do quadro"),("orientacao_deg","Eixo axial (°)"),("deslocamento_px","Deslocamento (px)"),("taxa_px_s","Taxa (px/s)"))
    missing=np.array([r["metodo_mascara"]=="sem_mascara" for r in rows])
    ix=np.flatnonzero(np.diff(np.r_[False,missing,False]))
    pad=(times[-1]-times[-2]) if len(times)>1 else 1.0
    edges=np.r_[times,times[-1]+pad]
    for ax,(field,legend) in zip(axes,fields):
        for one,two in zip(ix[::2],ix[1::2]):
            ax.axvspan(edges[one],edges[two],color="#91a0a7",alpha=.20,lw=0)
        for method,color in COLORS.items():
            values=[r.get(field,np.nan) if r["metodo_mascara"]==method else np.nan for r in rows]
            ax.plot(times,values,color=color,lw=1.1,marker=".",ms=2,label=method)
        ax.set_ylabel(legend)
        ax.grid(alpha=.22)
    axes[0].fill_between([],[],[],color="#91a0a7",alpha=.23,label="Sem máscara final")
    axes[0].legend(loc="upper right",ncols=3,frameon=False,fontsize=8.5)
    axes[-1].set_xlabel("Tempo a partir do primeiro quadro (s)")
    fig.savefig(out/"evolucao.png",dpi=150)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for method,color in COLORS.items():
        coords=[(r["cx_px"],r["cy_px"],r["t_s"]) for r in rows if r["metodo_mascara"]==method]
        if coords:
            x,y,t=np.asarray(coords).T
            axs[0].scatter(x,y,s=8,color=color,alpha=.55,label=method)
            axs[1].scatter(t,x,s=7,color=color,marker="o",alpha=.57,label=method+" x")
            axs[1].scatter(t,y,s=7,color=color,marker="+",alpha=.60,label=method+" y")
    axs[0].set(xlim=(0,media.native_w),ylim=(media.native_h,0),xlabel="x (px)",ylabel="y (px)",
               title="Centroides no plano da imagem")
    axs[0].set_aspect("equal")
    axs[1].set(xlabel="Tempo (s)",ylabel="Coordenada do centroide (px)",title="Coordenadas ao longo do tempo")
    for ax in axs:
        if ax.collections:
            ax.legend(fontsize=7,frameon=False)
    fig.savefig(out/"centroides.png",dpi=150)
    plt.close(fig)

    total=sum(accum.values())
    np.savez_compressed(out/"ocupacao.npz",total=total,yolo_sam=accum["YOLO+SAM"],
                        cromatico_rosa=accum["cromatico_rosa"],cor_sam=accum["cor+SAM"],denominador=len(rows),
                        largura_nativa=media.native_w,altura_nativa=media.native_h)
    fig,axs=plt.subplots(2,2,figsize=(10.2,6.6),layout="constrained")
    axs=axs.ravel()
    fig.suptitle(f"{media.path.stem} | ocupação por pixel",fontsize=14)
    for ax,(layer,title) in zip(axs,[(total,"Todos os métodos"),(accum["YOLO+SAM"],"YOLO + SAM"),
                                    (accum["cor+SAM"],"Caixa cromática + SAM"),(accum["cromatico_rosa"],"Cor direta")]):
        plotted=ax.imshow(layer/len(rows),cmap="magma",vmin=0,vmax=1,interpolation="nearest",
                         extent=(0,media.native_w,media.native_h,0))
        ax.set(title=title,xlabel="x (px)")
    axs[0].set_ylabel("y (px)")
    fig.colorbar(plotted,ax=axs,label="Fração do total de quadros",shrink=.63)
    fig.savefig(out/"ocupacao.png",dpi=150)
    plt.close(fig)


def annotations(file, media):
    if file is None:
        return {},{}
    obj=json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(obj.get("origem"),str) or not obj["origem"].strip():
        raise ValueError("Informe a origem das anotações e da entrada.")
    references={}
    for item in obj["quadros"]:
        i=int(item["quadro"])
        if i<0 or i>=len(media.times) or i in references:
            raise ValueError(f"Índice anotado inválido ou repetido: {i}")
        ref_path=(file.parent/item["mascara"]).resolve()
        with Image.open(ref_path) as pic:
            ref=np.asarray(pic.convert("L"))
        if ref.shape!=(media.native_h,media.native_w):
            raise ValueError(f"{ref_path.name}: máscara deve usar a grade nativa exibida.")
        values=set(np.unique(ref).tolist())
        if not (values<={0,1} or values<={0,255}):
            raise ValueError(f"{ref_path.name}: use máscara binária 0/255 ou 0/1.")
        references[i]=(cv2.resize((ref>0).astype(np.uint8),(media.width,media.height),
                                  interpolation=cv2.INTER_NEAREST).astype(bool),sha(ref_path))
    if not references:
        raise ValueError("O manifesto de teste precisa ter ao menos um quadro anotado.")
    return obj,references


def overlap_mask(pred, reference):
    inter=int(np.count_nonzero(pred & reference))
    union=int(np.count_nonzero(pred | reference))
    denom=int(pred.sum()+reference.sum())
    return (inter/union,2*inter/denom) if union else (1.0,1.0)


def compare_frame(index, final, sam, box, score, reference, ref_sha):
    ref_box=tight(reference)
    overlap=iou(box,ref_box)
    iou_final,dice_final=overlap_mask(final,reference)
    iou_sam,dice_sam=overlap_mask(sam,reference)
    tp=ref_box is not None and box is not None and overlap>=.5
    return dict(quadro=index,verdade_positiva=ref_box is not None,caixa_prevista=box is not None,
                yolo_iou_caixa=overlap,yolo_tp=tp,yolo_confianca=score,mascara_final=bool(final.any()),
                iou_mascara_final=iou_final,dice_mascara_final=dice_final,iou_sam=iou_sam,dice_sam=dice_sam,
                sha_mascara_referencia=ref_sha)


def compare_summary(annot, comparisons, training, source_hash):
    counted=[r for r in comparisons if r["verdade_positiva"]]
    tp=sum(r["yolo_tp"] for r in comparisons)
    fp=sum(r["caixa_prevista"] and not r["yolo_tp"] for r in comparisons)
    known=training.get("sha256_fontes_treino",{})
    same=source_hash in known.values()
    declared=annot.get("independente_declarado") is True
    return dict(origem=annot["origem"], independente_declarado=declared, hash_igual_a_treino=same,
                classificacao=("reprocessamento_do_treino" if same else
                               "independencia_declarada_pelo_usuario" if declared else "verificacao_sem_independencia_declarada"),
                n_anotados=len(comparisons),n_positivos=len(counted),yolo_tp=tp,yolo_fp=fp,yolo_fn=len(counted)-tp,
                precisao=tp/(tp+fp) if tp+fp else None,revocacao=tp/len(counted) if counted else None,
                iou_medio_final_positivos=float(np.mean([r["iou_mascara_final"] for r in counted])) if counted else None,
                dice_medio_final_positivos=float(np.mean([r["dice_mascara_final"] for r in counted])) if counted else None,
                iou_medio_sam_positivos=float(np.mean([r["iou_sam"] for r in counted])) if counted else None,
                mascara_fp_em_negativos=sum(r["mascara_final"] and not r["verdade_positiva"] for r in comparisons))


def video_sink(media, destination):
    return Popen([binary("ffmpeg"),"-nostdin","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgr24",
                  "-video_size",f"{media.width}x{media.height}","-framerate",f"{media.fps:.9f}","-i","pipe:0","-an",
                  "-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2","-c:v","libx264","-threads","2","-preset","veryfast",
                  "-crf","24","-pix_fmt","yuv420p","-movflags","+faststart",str(destination)],stdin=PIPE)


def analyze(args):
    weight=args.pesos.resolve()
    sam_weight=args.sam.resolve()
    if not weight.is_file() or not sam_weight.is_file():
        raise FileNotFoundError("Forneça os dois arquivos de pesos antes de analisar.")
    meta_path=args.proveniencia
    training=json.loads(meta_path.read_text(encoding="utf-8")) if meta_path else {}
    digest=sha(weight)
    if training.get("sha256_final") and digest!=training["sha256_final"]:
        raise ValueError("O SHA-256 do checkpoint diverge da proveniência indicada.")
    settings=training.get("perfil_inferencia",{})
    profile_path=Path(__file__).with_name("perfil_mascara.json")
    if profile_path.exists():
        settings={**settings,**json.loads(profile_path.read_text(encoding="utf-8"))}
    margem=settings.get("margem",0.)
    args.confianca=args.confianca if args.confianca is not None else settings.get("confianca",CFG["confidence"])
    args.yolo_lado=args.yolo_lado if args.yolo_lado is not None else settings.get("imgsz",CFG["imgsz"])
    args.sam_lado=args.sam_lado if args.sam_lado is not None else settings.get("sam_imgsz",256)
    if args.sam_ponto_rosa is None:
        args.sam_ponto_rosa=settings.get("sam_ponto_rosa",False)
    if (not 0<args.confianca<=1 or args.max_lado<32 or args.sam_lado<256 or args.sam_lado%32
            or args.yolo_lado<256 or args.yolo_lado%32):
        raise ValueError("Use confiança (0,1], max-lado ≥ 32 e lados YOLO/SAM múltiplos de 32 ≥ 256.")
    assumptions=read_volume(args.calibracao)
    media=Media(args.entrada,args.max_lado)
    source=media.public_info()
    annot,refs=annotations(args.anotacoes,media)
    out=args.saida.resolve()
    masks=out/"mascaras"
    panels=out/"paineis"
    panels.mkdir(parents=True,exist_ok=True)
    masks.mkdir(exist_ok=True)
    model=YOLO(str(weight))
    sam=SAM(str(sam_weight))
    rows=[]
    comparisons=[]
    accum={method:np.zeros((media.height,media.width),np.uint32) for method in COLORS}
    sink=None if media.image else video_sink(media,out/"video_anotado.mp4")
    try:
        batch=[]
        for index,image in media.frames():
            batch.append((index,image))
            if len(batch)<8 and index+1<len(media.times):
                continue
            results=model.predict([im for _,im in batch],conf=args.confianca,iou=CFG["nms"],imgsz=args.yolo_lado,
                                  max_det=1,device=args.device,verbose=False,classes=[0])
            for (i,img),result in zip(batch,results):
                if i%100==0:
                    print(f"{media.path.name}: {i}/{len(media.times)}",flush=True)
                box=result.boxes.xyxy[0].cpu().tolist() if len(result.boxes) else None
                score=float(result.boxes.conf[0]) if box is not None else None
                prompt_box=expandir(box,img.shape,margem)
                point=pink_point(img,prompt_box) if args.sam_ponto_rosa else None
                sam_mask=segment(sam,img,prompt_box,args.device,imgsz=args.sam_lado,point=point)
                status=("mascara" if sam_mask.any() else "sam_vazio") if box is not None else "sem_caixa"
                final,method=(opcao_rosa(sam,img,sam_mask,args.device,args.sam_lado) if args.cor_rosa
                              else (sam_mask,"YOLO+SAM" if sam_mask.any() else "sem_mascara"))
                used_box=prompt_box if method=="YOLO+SAM" else (tight(chroma(img,False)) if method=="cor+SAM" else None)
                measures=geometry(final,media.scale_x,media.scale_y)
                box_native=[x*(media.scale_x if j%2==0 else media.scale_y) for j,x in enumerate(box)] if box else None
                prompt="caixa+ponto_rosa" if point is not None else ("caixa" if box is not None else "ausente")
                row=dict(quadro=i,t_s=media.times[i],metodo_mascara=method,estado_yolo_sam=status,confianca_yolo=score,
                         prompt_sam=prompt,
                         caixa_yolo_px=box_native,caixa_trabalho=used_box,caixa_prompt_grade_trabalho=used_box,
                         contraste_cinza_abs=contrast(img,final) if measures else None,
                         **measures,**volume_fields(measures,assumptions))
                if method in accum:
                    accum[method]+=final
                record_motion(row,rows[-1] if rows else None)
                rows.append(row)
                if i in refs:
                    ref,ref_hash=refs[i]
                    comparison=compare_frame(i,final,sam_mask,box,score,ref,ref_hash)
                    comparisons.append(dict(comparison,metodo_mascara=method))
                file=masks/f"{i:06}.png"
                if not cv2.imwrite(str(file),final.astype(np.uint8)*255):
                    raise OSError(f"Falha ao salvar {file}")
                if sink:
                    view=overlay(img,final,measures,media,used_box)
                    cv2.rectangle(view,(0,0),(min(media.width,600),27),(29,36,37),-1)
                    cv2.putText(view,f"{row['t_s']:.3f}s  {method}  |  YOLO+SAM: {status}",(7,19),
                                cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                    sink.stdin.write(view.tobytes())
            batch=[]
    finally:
        if sink:
            sink.stdin.close()
            if sink.wait():
                raise RuntimeError("A prévia de vídeo não pôde ser codificada.")
    if len(rows)!=len(media.times):
        raise RuntimeError("Número de predições difere do número de quadros de entrada.")
    selected=choose_panels(rows,media.image)
    panel_rows=[]
    for i,img in media.frames(sorted(selected)):
        with Image.open(masks/f"{i:06}.png") as binary_mask:
            mask=np.asarray(binary_mask.convert("L"))>0
        row=rows[i]
        name=f"{i:06}_painel.jpg"
        figure_panel(img,mask,row,media,row,selected[i],panels/name)
        panel_rows.append(dict(quadro=i,t_s=row["t_s"],motivo=selected[i],arquivo=name,
                               metodo_mascara=row["metodo_mascara"],estado_yolo_sam=row["estado_yolo_sam"]))
    csv_save(out/"paineis.csv",panel_rows)
    fields=list(dict.fromkeys(key for row in rows for key in row if key!="caixa_trabalho"))
    measures_order=("area_px2","largura_px","altura_px","razao_largura_altura","fracao","cx_px","cy_px","orientacao_deg",
                    "anisotropia","dx_px","dy_px","deslocamento_px","taxa_px_s","area_m2_condicional","volume_m3_nominal")
    fields.extend(k for k in measures_order if k not in fields)
    with (out/"por_quadro.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if comparisons:
        csv_save(out/"avaliacao_anotada.csv",comparisons)
        json_save(out/"avaliacao_anotada.json",compare_summary(annot,comparisons,training,source["sha256"]))
    if not media.image:
        write_plots(rows,accum,media,out)
    save_manifest(out,rows,source,weight,sam_weight,digest,args,margem,assumptions)
    if not media.image:
        overlay_map(media,out,len(rows))
    print(f"Saída verificada: {out}",flush=True)


def save_manifest(out,rows,source,weight,sam_weight,digest,args,margem,assumptions):
    summary={}
    for method in (*COLORS,"sem_mascara"):
        observed=[r for r in rows if r["metodo_mascara"]==method]
        area=[r["area_px2"] for r in observed if "area_px2" in r]
        rates=[r["taxa_px_s"] for r in observed if "taxa_px_s" in r]
        summary[method]=dict(quadros=len(observed),area_mediana_px2=float(np.median(area)) if area else None,
                             area_maxima_px2=max(area) if area else None,
                             taxa_mediana_px_s=float(np.median(rates)) if rates else None,passos_validos=len(rates))
    json_save(out/"execucao.json",dict(entrada=source,modelo=weight.name,sha256_yolo=digest,sha256_sam=sha(sam_weight),
                                      device=args.device,ultralytics=ultralytics_version,torch=torch.__version__,
                                      yolo_imgsz=args.yolo_lado,sam_imgsz=args.sam_lado,confianca=args.confianca,
                                      sam_ponto_rosa=args.sam_ponto_rosa,
                                      margem_caixa_yolo=margem,
                                      metodo_alternativo="prioridade_cor_SAM_depois_YOLO_SAM_depois_cor_direta" if args.cor_rosa else "desativado",
                                      calibracao=assumptions or None,
                                      formula_volume="V = A_px × escala² × profundidade × fator de forma",
                                      resumo=summary))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("entrada","pesos","sam","saida"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--proveniencia",type=Path)
    parser.add_argument("--calibracao",type=Path)
    parser.add_argument("--anotacoes",type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--cor-rosa",action="store_true")
    parser.add_argument("--confianca",type=float)
    parser.add_argument("--yolo-lado",type=int)
    parser.add_argument("--max-lado",type=int,default=960)
    parser.add_argument("--sam-lado",type=int)
    parser.add_argument("--sam-ponto-rosa",action=argparse.BooleanOptionalAction,default=None)
    args=parser.parse_args()
    torch.set_num_threads(int(os.getenv("PLUMA_THREADS",CFG["threads"])))
    analyze(args)


if __name__=="__main__":
    main()
