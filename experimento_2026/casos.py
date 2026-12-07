"""Exporta o maior IoU de caixa entre as candidatas do YOLO, inclusive abaixo do limiar."""
import argparse
import csv,json
from pathlib import Path
from PIL import Image,ImageDraw
import collections

def load(file):
    with file.open(encoding="utf-8",newline="") as h:
        return list(csv.DictReader(h))

def iou(a,b):
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analise",type=Path,required=True)
parser.add_argument("--seq",nargs="+",choices=["M1","M2"],default=["M1","M2"])
args=parser.parse_args()
for seq in args.seq:
    run=args.analise/seq
    examples=run/"exemplos"
    groups=collections.defaultdict(list)
    for row in load(run/"predicoes.csv"):
        if row["modo"]=="original":
            groups[int(row["quadro"])].append((tuple(float(row[k]) for k in ("x1","y1","x2","y2")),float(row["confianca"])))
    cases=[]
    for row in load(run/"comparacao_referencia.csv"):
        if row["variante"]=="original":
            frame=int(row["quadro"])
            reference=json.loads(row["ref_bbox_px"])
            for bbox,score in groups.get(frame,[]):
                cases.append((iou(bbox,reference),score,frame,bbox,reference))
    if not cases:
        continue
    chosen=max(cases)
    overlap,score,frame,bbox,reference=chosen
    img=Image.open(examples/f"{frame:04}_original.jpg")
    d=ImageDraw.Draw(img)
    d.rectangle(tuple(x/2 for x in reference),outline=(63,255,170),width=3)
    d.rectangle(tuple(x/2 for x in bbox),outline=(45,234,255),width=3)
    d.rectangle((0,0,535,33),fill=(30,32,25))
    d.text((10,9),f"{seq} {frame:04} | maior IoU entre candidatas | IoU {overlap:.3f} | score {score:.3f}",fill="white",font_size=15)
    img.save(examples/f"{frame:04}_melhor_candidata_avaliacao.jpg",quality=93)
    print(seq,frame,overlap,score)
