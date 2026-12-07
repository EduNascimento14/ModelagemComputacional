"""Comparação pareada de prompts nos mesmos positivos e controles do teste cruzado."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from ultralytics import SAM

from analyze import segment
from comparar_revisao import samples, mask_metrics
from core import CFG, chroma, csv_save, json_save, tight
from propostas import expandir, opcao_rosa
from uso import Media


def avaliar(data, inferencias, assets, out, device):
    sam = SAM(str((assets/'mobile_sam.pt').resolve()))
    preds = json.loads(inferencias.read_text(encoding='utf-8'))
    out.mkdir(parents=True, exist_ok=True)
    rows, resumo = [], []
    # A caixa de maior escore é comum a todos os limiares. Cada prompt distinto é executado uma vez.
    for seq, cfg in CFG['data'].items():
        media = Media(data/cfg['file'], 960)
        proposals = {r['id']:r['pred'] for r in preds[seq]['inferencias']['512']}
        for item in samples(data,seq):
            img,ref = item['image'],item['mask']
            frame = item['quadro']
            color = chroma(img, limitar_altura=False)
            cor_box = tight(color)
            cor_sam = segment(sam,img,cor_box,device,imgsz=256)
            box,score = next(iter(proposals[item['id']]),(None,0))
            results = {'cor_direta':(color,cor_box), 'cor_SAM':(cor_sam,cor_box),
                       'manual_SAM':(segment(sam,img,item['ref'],device,imgsz=256),item['ref'])}
            for pad in (0.,.10):
                prompt = expandir(box,img.shape,pad)
                proposal = segment(sam,img,prompt,device,imgsz=256) if score>=.015 else np.zeros_like(ref)
                for conf in (.015,.035,.075):
                    tag = f'yolo_{conf:.3f}_{pad:.2f}'
                    valid = score>=conf
                    mask = proposal if valid else np.zeros_like(ref)
                    results[tag] = (mask,prompt if valid else None)
                    chosen, origin = opcao_rosa(sam,img,mask,device,256,color,cor_sam,por_acordo=True)
                    results['rosa_'+tag] = (chosen,cor_box if origin!='YOLO+SAM' else (prompt if valid else None),origin)
                    final, source = opcao_rosa(sam,img,mask,device,256,color,cor_sam)
                    results['prioridade_cor_'+tag] = (final,cor_box if source!='YOLO+SAM' else (prompt if valid else None),source)
            for method,(mask,prompt,*origin) in results.items():
                o,d = mask_metrics(mask,ref)
                pos = bool(ref.any())
                present = bool(mask.any())
                row = dict(seq=seq,id=item['id'],quadro=frame,t_s=media.times[frame],
                           contraste=item['contraste'],positivo=pos,metodo=method,
                           origem=origin[0] if origin else method,tem_mascara=present,iou=o,dice=d,
                           confianca_yolo=score,caixa_prompt=prompt)
                rows.append(row)
        for method in results:
            group=[r for r in rows if r['seq']==seq and r['metodo']==method]
            pos=[r for r in group if r['positivo']]
            valid=[r for r in pos if r['tem_mascara']]
            resumo.append(dict(seq=seq,metodo=method,n=len(pos),mascaras=len(valid),cobertura=len(valid)/len(pos),
                              iou=np.mean([r['iou'] for r in pos]),dice=np.mean([r['dice'] for r in pos]),
                              iou_com_mascara=np.mean([r['iou'] for r in valid]) if valid else None,
                              negativos=len(group)-len(pos),alarmes=sum(r['tem_mascara'] for r in group if not r['positivo'])))
    csv_save(out/'propostas_por_quadro.csv',rows)
    csv_save(out/'propostas_resumo.csv',resumo)
    candidates={r['metodo'] for r in resumo if r['metodo'].startswith('yolo_')}
    def quality(tag):
        sample=[r for r in resumo if r['metodo']==tag]
        return (sum(r['alarmes'] for r in sample)<=1, np.mean([r['iou'] for r in sample]),tag)
    best=max(candidates,key=quality)
    _,conf,pad=best.split('_')
    json_save(out/'perfil_mascara.json',dict(metodo=best,confianca=float(conf),margem=float(pad),
              imgsz=512,sam_imgsz=256,regra='Até um alarme nos seis controles, depois maior IoU macro por vídeo. Escolha exploratória.'))
    print(best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','inferencias','assets','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    torch.set_num_threads(int(os.getenv('PLUMA_THREADS',CFG['threads'])))
    avaliar(**vars(args))
