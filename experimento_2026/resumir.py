"""Síntese dos resultados de segmentação, geometria e propostas cruzadas."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import iou
from core import csv_save, json_save


def resumo(pasta, comparacao, inferencias, out):
    out.mkdir(parents=True, exist_ok=True)
    perfil=json.loads((comparacao/'perfil_mascara.json').read_text(encoding='utf-8'))
    tag=perfil['metodo']
    refs=pd.read_csv(comparacao/'propostas_por_quadro.csv')
    subset=refs[refs.metodo.isin([tag,'cor_SAM','cor_direta','manual_SAM','prioridade_cor_'+tag])]
    groups=subset[subset.positivo].groupby(['seq','metodo','contraste'])
    groups.agg(n=('quadro','count'),mascaras=('tem_mascara','sum'),iou=('iou','mean'),
               dice=('dice','mean')).to_csv(out/'contraste.csv')
    pred=json.loads(inferencias.read_text(encoding='utf-8'))
    boxes=[]
    series=[]
    for seq in ('M1','M2'):
        pos=tp=fp=0
        for item in pred[seq]['inferencias'][str(perfil['imgsz'])]:
            pos+=int(item['ref'] is not None)
            above=[b for b,s in item['pred'] if s>=perfil['confianca']]
            if above:
                hit=iou(above[0], item['ref'])>=.5
                tp+=int(hit)
                fp+=int(not hit)
        boxes.append(dict(seq=seq,tp=tp,fp=fp,fn=pos-tp,precisao=tp/(tp+fp) if tp+fp else None,revocacao=tp/pos))
        d=pd.read_csv(pasta/seq/'por_quadro.csv')
        good=d[d.area_px2.notna()]
        record=dict(seq=seq,quadros=len(d),mascaras=len(good),ausentes=len(d)-len(good),
                    duracao_pts_s=d.t_s.iloc[-1],metodos=d.metodo_mascara.value_counts().to_dict())
        if len(good):
            for field in ('area_px2','largura_px','altura_px','fracao','deslocamento_px','taxa_px_s'):
                values=good[field].dropna()
                if len(values):
                    record[field]=dict(mediana=float(values.median()),min=float(values.min()),max=float(values.max()))
            delta=good[['cx_px','cy_px']].iloc[-1]-good[['cx_px','cy_px']].iloc[0]
            record.update(dx_extremos_px=delta.iloc[0],dy_extremos_px=delta.iloc[1],
                          desloc_extremos_px=float(np.linalg.norm(delta)),passos_validos=int(d.taxa_px_s.count()))
        series.append(record)
    csv_save(out/'detector_operacional.csv',boxes)
    json_save(out/'series_resumo.json',series)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('pasta','comparacao','inferencias','out'):
        parser.add_argument('--'+arg,required=True,type=Path)
    resumo(**vars(parser.parse_args()))
