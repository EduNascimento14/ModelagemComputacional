"""Audita as caixas de treino e reproduz exemplos de correção."""
import argparse
import ast
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from analyze import iou, mark
from core import CFG, ROOT, W, csv_save, frames


def items(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return {r["chave"]:r for r in csv.DictReader(stream) if r["subconjunto"]=="train"}


def box_value(row):
    return ast.literal_eval(row["caixa"]) if row["caixa"] else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","anterior-m1","anterior-m2","revisado","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    orig={"M1":args.anterior_m1,"M2":args.anterior_m2}
    annotate=json.loads((ROOT/"referencia.json").read_text(encoding="utf-8"))["anotacoes"]
    overview,all_rows,illustrations,background=[],[],[],[]
    for seq in CFG["data"]:
        file=f"manifesto_treino_{seq}.csv"
        before,after=items(orig[seq]/file),items(args.revisado/file)
        if before.keys()!=after.keys():
            raise ValueError(f"As amostras mudaram na comparação dos rótulos em {seq}.")
        negatives=0
        examples={}
        positives=[]
        for key,a in before.items():
            b=after[key]
            i=int(key.split("_")[1])
            old,new=box_value(a),box_value(b)
            if key.endswith("_neg"):
                negatives+=1
                if old is not None or new is not None:
                    raise ValueError(f"Recorte negativo com rótulo em {key}.")
                continue
            difference=iou(old,new)
            width=(new[2]-new[0])*2
            height=(new[3]-new[1])*2
            tag=annotate[seq].get(str(i),["contorno revisado"])[0]
            row=dict(seq=seq,quadro=i,fonte_nova=b["origem"],contraste=tag,caixa_anterior=old,
                     caixa_revisada=new,iou_entre_rotulos=difference,largura_revisada_px=width,
                     altura_revisada_px=height,razao=width/height,borda_direita=new[2]>=W-2)
            all_rows.append(row)
            positives.append(row)
            examples[i]=(old,new)
        overview.append(dict(seq=seq,quadros_por_15=len(positives),recortes_negativos=negatives,
                             iou_mediana_rotulos=float(np.median([r["iou_entre_rotulos"] for r in positives])),
                             mudancas_iou_menor_080=sum(r["iou_entre_rotulos"]<.8 for r in positives),
                             largura_mediana_px=float(np.median([r["largura_revisada_px"] for r in positives])),
                             altura_mediana_px=float(np.median([r["altura_revisada_px"] for r in positives])),
                             razao_mediana=float(np.median([r["razao"] for r in positives])),
                             encosta_borda_direita=sum(r["borda_direita"] for r in positives)))
        wanted=[0,30,420,600] if seq=="M1" else [0,45,75,360]
        for i,image in frames(args.data/CFG["data"][seq]["file"],wanted):
            if i==0:
                region=(0,0,W,image.shape[0]//3) if seq=="M1" else (0,0,W*35//100,image.shape[0])
                x1,y1,x2,y2=region
                marked=mark(image,box=region,caption=f"{seq} quadro 0 | recorte negativo de treino")
                negative=cv2.resize(image[y1:y2,x1:x2],(550,309),interpolation=cv2.INTER_AREA)
                background.append(np.hstack((cv2.resize(marked,(550,309),interpolation=cv2.INTER_AREA),negative)))
            old,new=examples[i]
            pane=mark(image,box=old,caption=f"{seq} / {i:04} | ciano: caixa cromatica anterior")
            x1,y1,x2,y2=new
            cv2.rectangle(pane,(x1,y1),(min(W-1,x2),y2),(44,160,255),2)
            cv2.putText(pane,"Laranja: caixa revisada",(18,65),cv2.FONT_HERSHEY_SIMPLEX,.54,(58,182,255),2,cv2.LINE_AA)
            if seq=="M1":
                crop=pane[175:355,360:690]
            else:
                crop=pane[55:425,410:]
            preview=np.vstack([cv2.resize(pane,(550,309),interpolation=cv2.INTER_AREA),
                               cv2.resize(crop,(550,275),interpolation=cv2.INTER_NEAREST)])
            illustrations.append(preview)
    csv_save(args.out/"auditoria_quadros.csv",all_rows)
    csv_save(args.out/"auditoria_resumo.csv",overview)
    for idx,seq in enumerate(CFG["data"]):
        panels=illustrations[4*idx:4*(idx+1)]
        canvas=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
        cv2.imwrite(str(args.out/f"{seq}_revisao_caixas.jpg"),canvas,[cv2.IMWRITE_JPEG_QUALITY,92])
    cv2.imwrite(str(args.out/"exemplos_recortes_negativos.jpg"),np.vstack(background),[cv2.IMWRITE_JPEG_QUALITY,92])


if __name__=="__main__":
    main()
