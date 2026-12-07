"""Super-resolução no perfil de segmentação final com pesos de cada teste cruzado."""
import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import SAM,YOLO
from analyze import all_detections, metrics, segment, iou
from comparar_revisao import samples, mask_metrics
from core import CFG, ROOT, csv_save
from propostas import expandir


def executar(data, assets, pesos, out, device):
    profile=json.loads((ROOT/'perfil_mascara.json').read_text(encoding='utf-8'))
    sr=cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(assets/'FSRCNN_x2.pb'))
    sr.setModel('fsrcnn',2)
    sam=SAM(str((assets/'mobile_sam.pt').resolve()))
    rows=[]
    summary=[]
    out.mkdir(parents=True,exist_ok=True)
    for seq,train in [('M1','M2'),('M2','M1')]:
        net=YOLO(str((pesos/f'treino_{train}/weights/last.pt').resolve()))
        items=samples(data,seq)
        for method in ['original','bicubica','fsrcnn']:
            cases=[]
            pos=[]
            for idx in range(0,len(items),8):
                batch=items[idx:idx+8]
                pics=[]
                for item in batch:
                    img=item['image']
                    if method!='original':
                        small=cv2.resize(img,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                        img=(sr.upsample(small) if method=='fsrcnn' else
                             cv2.resize(small,img.shape[1::-1],interpolation=cv2.INTER_CUBIC))
                    pics.append(img)
                predictions=all_detections(net,pics,device,profile['imgsz'])
                for item,img,pred in zip(batch,pics,predictions):
                    cases.append(dict(ref=item['ref'],pred=pred))
                    box,score=next(((b,s) for b,s in pred if s>=profile['confianca']),(None,None))
                    proposal=expandir(box,img.shape,profile['margem'])
                    mask=segment(sam,img,proposal,device,imgsz=profile['sam_imgsz'])
                    overlap,dice=mask_metrics(mask,item['mask'])
                    result=dict(seq=seq,id=item['id'],variante=method,positivo=bool(item['mask'].any()),
                                confianca=score,mascara=bool(mask.any()),iou=overlap,dice=dice,
                                iou_caixa=iou(box,item['ref']))
                    rows.append(result)
                    if result['positivo']:
                        pos.append(result)
            ap=metrics(cases)
            summary.append(dict(seq=seq,variante=method,n=len(pos),mascaras=sum(p['mascara'] for p in pos),
                                iou=np.mean([p['iou'] for p in pos]),dice=np.mean([p['dice'] for p in pos]),
                                AP50=ap['AP50'],mAP50_95=ap['mAP50_95']))
    csv_save(out/'sr_resumo.csv',summary)
    csv_save(out/'sr_pareada.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ['data','assets','pesos','out']:
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    torch.set_num_threads(int(os.getenv('PLUMA_THREADS',CFG['threads'])))
    executar(**vars(parser.parse_args()))
