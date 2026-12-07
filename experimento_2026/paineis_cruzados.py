"""Painéis com quadro, máscara e sobreposição para exemplos cruzados fixos."""
import argparse
import json
import os
from pathlib import Path
import torch
from ultralytics import SAM
from comparar_revisao import mask_metrics, samples
from core import CFG, ROOT, chroma, csv_save, geometry, tight
from propostas import expandir
from analyze import segment
from uso import Media, figure_panel

EXEMPLOS={'M1':{'0000','0180','0420','0660'},'M2':{'0000','0000_neg','0015','0240','0466'}}


def gerar(data, assets, inferencias, out, device):
    p=json.loads((ROOT/'perfil_mascara.json').read_text(encoding='utf-8'))
    weights=json.loads(inferencias.read_text(encoding='utf-8'))
    sam=SAM(str((assets/'mobile_sam.pt').resolve()))
    rows=[]
    for seq in EXEMPLOS:
        media=Media(data/CFG['data'][seq]['file'],960)
        indexed={r['id']:r['pred'] for r in weights[seq]['inferencias'][str(p['imgsz'])]}
        (out/seq).mkdir(parents=True,exist_ok=True)
        for item in samples(data,seq):
            key=item['id']
            if key not in EXEMPLOS[seq]:
                continue
            i,img,ref=item['quadro'],item['image'],item['mask']
            box=next((b for b,s in indexed[key] if s>=p['confianca']),None)
            cor=chroma(img,limitar_altura=False)
            prompt=expandir(box,img.shape,p['margem'])
            yolo=segment(sam,img,prompt,device,imgsz=p['sam_imgsz'])
            status='máscara' if yolo.any() else ('sem caixa' if box is None else 'SAM vazio')
            proposals=[('yolo','YOLO + SAM',yolo,prompt),
                       ('cor','Caixa cromática + SAM',segment(sam,img,tight(cor),device,imgsz=p['sam_imgsz']),tight(cor)),
                       ('manual','Caixa manual + SAM',segment(sam,img,item['ref'],device,imgsz=p['sam_imgsz']),item['ref']),
                       ('referencia','Polígono de referência',ref,None)]
            for tag,label,mask,used_box in proposals:
                overlap,dice=mask_metrics(mask,ref)
                filename=f'{seq}/{key}_{tag}.jpg'
                nature='recorte de fundo' if key.endswith('_neg') else item['contraste']
                ui=dict(quadro=i,t_s=media.times[i],caixa_trabalho=used_box,metodo_mascara=label,estado_yolo_sam=status)
                figure_panel(img,mask,geometry(mask,2,2),media,ui,
                             f'{seq} · {nature} · IoU {overlap:.2f} · Dice {dice:.2f}',out/filename)
                rows.append(dict(seq=seq,id=key,arquivo=filename,t_s=media.times[i],metodo=label,iou=overlap,dice=dice))
    csv_save(out/'indice.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','assets','inferencias','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    torch.set_num_threads(int(os.getenv('PLUMA_THREADS',CFG['threads'])))
    gerar(**vars(parser.parse_args()))
