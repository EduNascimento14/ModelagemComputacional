"""Avaliação pareada de caixas, limiar, resolução de inferência e prompts SAM."""
import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import SAM, YOLO

from analyze import all_detections, compare_mask, iou, mark, metrics, pink_point, ranked_matches, segment
from core import CFG, H, ROOT, W, chroma, csv_save, frames, json_save, ref_mask, sha, tight
from train import synthetic

LIMIARES=(.001,.0025,.005,.01,.02,.03,.05,.075,.10,.15,.20,.25,.40,.60)
CONFIGS={"416":(416,None),"512":(512,None),"640":(640,None),
         "zoom_416":(416,(int(W*.30),int(H*.12),W,int(H*.82)))}
REFS=json.loads((ROOT/"referencia.json").read_text(encoding="utf-8"))


def samples(data, seq):
    """Mesmo manifesto de quadros positivos e recortes negativos da edição anterior."""
    annotated={int(i):item for i,item in REFS["anotacoes"][seq].items()}
    controls={item["frame"]:item["regiao"] for item in REFS["negativos"] if item["seq"]==seq}
    wanted=sorted(annotated.keys() | controls.keys())
    items=[]
    for i,image in frames(data/CFG["data"][seq]["file"],wanted):
        if i in annotated:
            contrast,polys=annotated[i]
            mask=ref_mask(polys)
            items.append(dict(id=f"{i:04}",quadro=i,contraste=contrast,ref=tight(mask),mask=mask,image=image))
        if i in controls:
            x1,y1,x2,y2=(x*2 for x in controls[i])
            pic=cv2.resize(image[y1:y2,x1:x2],(W,H),interpolation=cv2.INTER_AREA)
            items.append(dict(id=f"{i:04}_neg",quadro=i,contraste="controle recortado",ref=None,
                              mask=np.zeros((H,W),dtype=bool),image=pic))
    return items


def cases_from(model, items, device, size, crop=None):
    pictures=[]
    for item in items:
        im=item["image"]
        pictures.append(im if crop is None else np.ascontiguousarray(im[crop[1]:crop[3],crop[0]:crop[2]]))
    preds=[]
    for start in range(0,len(items),8):
        preds.extend(all_detections(model,pictures[start:start+8],device,imgsz=size))
    table=[]
    for item, pred in zip(items,preds):
        if crop:
            pred=[([v+(crop[0] if j%2==0 else crop[1]) for j,v in enumerate(box)],score) for box,score in pred]
        info={k:item[k] for k in ("id","quadro","contraste","ref")}
        table.append(dict(info,pred=pred))
    return table


def infer(args, fold_models):
    out={}
    val=[]
    for scene in (1,2,3):
        for idx in range(8):
            img,box=synthetic(scene,idx,idx>=2)
            val.append(dict(id=f"S{scene}_{idx}",quadro=idx,contraste="procedural",ref=box,image=img))
    for seq,weight in fold_models.items():
        model=YOLO(str(weight.resolve()))
        items=samples(args.data,seq)
        cut=CONFIGS["zoom_416"][1]
        if any(c and (c[0]<cut[0] or c[1]<cut[1] or c[2]>cut[2] or c[3]>cut[3]) for c in (r["ref"] for r in items)):
            raise ValueError("A hipótese de enquadramento recortado precisa manter as caixas de referência.")
        out[seq]=dict(checkpoint=weight.name,sha256=sha(weight),
                      inferencias={key:cases_from(model,items,args.device,*values) for key,values in CONFIGS.items()},
                      validacao=cases_from(model,val,args.device,416))
        print(f"Inferências {args.grupo} em {seq} concluídas",flush=True)
    json_save(args.out/f"inferencias_{args.grupo}.json",out)


def at_threshold(cases, conf):
    positives=sum(c["ref"] is not None for c in cases)
    scored=ranked_matches(cases,.5,conf)
    tp=int(scored.sum())
    fp=int((~scored).sum())
    selections=[next(((b,s) for b,s in c["pred"] if s>=conf),(None,None)) for c in cases]
    top_tp=sum(iou(b,c["ref"])>=.5 for c,(b,_) in zip(cases,selections))
    top_count=sum(b is not None for b,_ in selections)
    fp_ctrl=sum(c["ref"] is None and b is not None for c,(b,_) in zip(cases,selections))
    return dict(positivos=positives,controles=len(cases)-positives,tp=tp,fp=fp,fn=positives-tp,
                precisao=tp/(tp+fp) if tp+fp else None,revocacao=tp/positives,
                tp_top=top_tp,fp_top=top_count-top_tp,revocacao_top=top_tp/positives,
                precisao_top=top_tp/top_count if top_count else None,alertas_controle=fp_ctrl)


def decisions(raw):
    results={}
    for key in ("416","512","640"):
        results[key]={seq:metrics(raw["revisado"][seq]["inferencias"][key])["mAP50_95"] for seq in CFG["data"]}
    means={key:float(np.mean(list(values.values()))) for key,values in results.items()}
    allowed=[key for key in ("512","640") if means[key]>=means["416"]+.020 and
             all(results[key][seq]>=results["416"][seq]-.020 for seq in CFG["data"])]
    size=max(allowed,key=lambda k:(means[k],-int(k))) if allowed else "416"
    joined=[case for seq in CFG["data"] for case in raw["revisado"][seq]["inferencias"][size]]
    possible=[]
    for conf in (c for c in LIMIARES if .005<=c<=.25):
        result=at_threshold(joined,conf)
        p,r=result["precisao_top"] or 0,result["revocacao_top"]
        f1=2*p*r/(p+r) if p+r else 0.
        if p>=.50 and result["alertas_controle"]<=1 and result["tp_top"]>0:
            possible.append((f1,conf))
    selected=max(possible)[1] if possible else .25
    return dict(imgsz=int(size),confianca=selected,modo="exploratório em predições cruzadas",
                regra_resolucao="416 por padrão; aumento requer +0,020 mAP médio e queda individual máxima de 0,020",
                regra_limiar="entre 0,005 e 0,25, maximiza F1 top com precisão ≥ 0,50 e até 1 alerta em 6 recortes negativos; empate favorece limiar maior; sem candidato mantém 0,25",
                mAP_revisado_por_resolucao=results,limiar_atendeu_regra=bool(possible))


def load_raw(out):
    return {group:json.loads((out/f"inferencias_{group}.json").read_text(encoding="utf-8"))
            for group in ("anterior","revisado")}


def compare(args):
    raw=load_raw(args.out)
    table=[]
    sensitivity=[]
    mismatch=[]
    for group,sets in raw.items():
        for seq,run in sets.items():
            for variant,cases in run["inferencias"].items():
                full=metrics(cases)
                for conf in LIMIARES:
                    display=at_threshold(cases,conf)
                    sensitivity.append(dict(versao=group,teste=seq,entrada=variant,confianca=conf,
                                            conjunto="cruzado",**display))
                table.append(dict(versao=group,teste=seq,entrada=variant,confianca=.25,**full,
                                  **{k:v for k,v in at_threshold(cases,.25).items()
                                     if k in {"tp_top","fp_top","precisao_top","revocacao_top","alertas_controle"}}))
                for case in cases:
                    if case["ref"] is None:
                        continue
                    best=max((iou(box,case["ref"]) for box,_ in case["pred"]),default=0.)
                    matched=max((score for box,score in case["pred"] if iou(box,case["ref"])>=.5),default=None)
                    box,score=next(iter(case["pred"]),(None,None))
                    mismatch.append(dict(versao=group,teste=seq,entrada=variant,quadro=case["quadro"],
                                         contraste=case["contraste"],iou_melhor=best,confianca_maior_iou_valido=matched,
                                         iou_top=iou(box,case["ref"]),confianca_top=score,
                                         ref_width_px=2*(case["ref"][2]-case["ref"][0]),
                                         ref_area_caixa_px2=4*(case["ref"][2]-case["ref"][0])*(case["ref"][3]-case["ref"][1])))
            for conf in LIMIARES:
                sensitivity.append(dict(versao=group,teste=seq,entrada="416",confianca=conf,
                                        conjunto="validação procedural",**at_threshold(run["validacao"],conf)))
    csv_save(args.out/"detector.csv",table)
    csv_save(args.out/"limiares.csv",sensitivity)
    csv_save(args.out/"diagnostico_caixas.csv",mismatch)
    choice=decisions(raw)
    json_save(args.out/"selecao.json",choice)
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout="constrained",sharex=True)
    fig.suptitle("Sensibilidade do limiar nas referências cruzadas · entrada 416",fontsize=15)
    for row,seq in enumerate(CFG["data"]):
        for group,color in [("anterior","#266b85"),("revisado","#aa3961")]:
            rows=[r for r in sensitivity if r["conjunto"]=="cruzado" and r["teste"]==seq and
                  r["entrada"]=="416" and r["versao"]==group]
            t=[r["confianca"] for r in rows]
            axes[row,0].semilogx(t,[r["revocacao"] for r in rows],".-",color=color,label=group)
            axes[row,1].semilogx(t,[r["fp"] for r in rows],".-",color=color,label=group)
            axes[row,1].semilogx(t,[r["alertas_controle"] for r in rows],"--",color=color,lw=.8)
        axes[row,0].set_ylabel(f"{seq} · revocação")
        axes[row,1].set_ylabel(f"{seq} · falsos positivos")
        for ax in axes[row]:
            ax.axvline(.25,color="#76766a",ls=":",lw=1)
            ax.grid(alpha=.20)
    axes[0,0].legend(frameon=False,loc="upper right")
    axes[0,1].plot([],[],"--",color="#555555",label="recortes negativos com alerta")
    axes[0,1].legend(frameon=False,loc="upper right")
    axes[1,0].set_xlabel("Confiança mínima")
    axes[1,1].set_xlabel("Confiança mínima")
    fig.savefig(args.out/"sensibilidade_limiar.png",dpi=160)
    plt.close(fig)
    print(choice,flush=True)


def mask_metrics(mask, ref):
    if not ref.any():
        return ((1.,1.) if not mask.any() else (0.,0.))
    return compare_mask(mask,ref)


def choose_examples(per_frame):
    chosen={}
    for frame,review in per_frame.items():
        if review["iou"]>=.50:
            chosen.setdefault("acerto",frame)
        elif review["box"] is not None:
            chosen.setdefault("mal_localizada",frame)
        else:
            chosen.setdefault("pluma_perdida",frame)
    return chosen


def evaluate_masks(args):
    raw=load_raw(args.out)
    config=json.loads((args.out/"selecao.json").read_text(encoding="utf-8"))
    chosen_conf=config["confianca"]
    chosen_size=str(config["imgsz"])
    sam=SAM(str((args.assets/"mobile_sam.pt").resolve()))
    rows,panels=[],[]
    for seq in CFG["data"]:
        destination=args.out/seq
        destination.mkdir(parents=True,exist_ok=True)
        images={r["id"]:r for r in samples(args.data,seq)}
        cache={}
        predictions={}
        methods=[("anterior_025","anterior","416",.25,512,False),("revisado_025","revisado","416",.25,512,False),
                 ("anterior_mesmo_limiar","anterior","416",chosen_conf,512,False),
                 ("revisado_escolhido","revisado",chosen_size,chosen_conf,512,False),
                 ("revisado_256","revisado",chosen_size,chosen_conf,256,False),
                 ("revisado_ponto_512","revisado",chosen_size,chosen_conf,512,True),
                 ("revisado_ponto_256","revisado",chosen_size,chosen_conf,256,True)]
        for tag,group,size,cut,sam_size,guided in methods:
            predictions[tag]={r["id"]:r["pred"] for r in raw[group][seq]["inferencias"][size]}
        all_panels={}
        for name,item in images.items():
            if not item["mask"].any():
                continue
            ref,item_img=item["mask"],item["image"]
            display={}
            for tag,group,size,cut,sam_size,guided in methods:
                box,score=next(((box,score) for box,score in predictions[tag][name] if score>=cut),(None,None))
                key=tuple(box) if box is not None else None
                if key is None:
                    mask=np.zeros(ref.shape,dtype=bool)
                else:
                    point=pink_point(item_img,box) if guided else None
                    pair=(name,key,sam_size,tuple(point or []))
                    if pair not in cache:
                        cache[pair]=segment(sam,item_img,box,args.device,imgsz=sam_size,point=point)
                    mask=cache[pair]
                overlap,dice=mask_metrics(mask,ref)
                biou=iou(box,item["ref"])
                rows.append(dict(teste=seq,quadro=item["quadro"],contraste=item["contraste"],metodo=tag,
                                 entrada=size,confianca=cut,score=score,iou_caixa=biou,iou=overlap,dice=dice,
                                 sam_imgsz=sam_size,ponto_cromatico=guided,
                                 tem_mascara=bool(mask.any())))
                display[tag]=dict(box=box,score=score,mask=mask,iou=biou,mask_iou=overlap)
            for tag,mask in [("cromatico",chroma(item_img)),("sam_caixa_referencia",segment(sam,item_img,item["ref"],args.device))]:
                overlap,dice=mask_metrics(mask,ref)
                rows.append(dict(teste=seq,quadro=item["quadro"],contraste=item["contraste"],metodo=tag,
                                 iou=overlap,dice=dice,tem_mascara=bool(mask.any())))
                display[tag]=dict(box=None,mask=mask,mask_iou=overlap)
            all_panels[name]=display
        examples=choose_examples({k:v["revisado_escolhido"] for k,v in all_panels.items()})
        # Guarde também um exemplo de baixa confiança da versão anterior.
        before_set=raw["anterior"][seq]["inferencias"]["416"]
        localized=[(iou(box,c["ref"]),score,c["id"]) for c in before_set if c["ref"]
                   for box,score in c["pred"] if iou(box,c["ref"])>=.5]
        if localized:
            _,_,identifier=max(localized)
            examples["candidata_anterior"]=identifier
        for label,frame in examples.items():
            item=images[frame]
            view=all_panels[frame]
            original=mark(item["image"],ref=item["mask"],caption=f"{seq} quadro {item['quadro']} | referencia")
            old=view["anterior_mesmo_limiar"]
            new=view["revisado_escolhido"]
            color=view["cromatico"]
            tiles=[original,mark(item["image"],old["mask"],old["box"],item["mask"],
                                  caption=f"Anterior | IoU mascara {old['mask_iou']:.2f}"),
                   mark(item["image"],new["mask"],new["box"],item["mask"],
                        caption=f"Revisado | IoU caixa {new['iou']:.2f} | mascara {new['mask_iou']:.2f}"),
                   mark(item["image"],color["mask"],ref=item["mask"],caption=f"Cor rosa | IoU mascara {color['mask_iou']:.2f}")]
            if label=="candidata_anterior":
                case=next(c for c in before_set if c["id"]==frame)
                best=max(case["pred"],key=lambda q:iou(q[0],case["ref"]))
                tiles[1]=mark(item["image"],box=best[0],ref=item["mask"],
                              caption=f"Anterior | candidata {best[1]:.4f} | IoU caixa {iou(best[0],case['ref']):.2f}")
            canvas=np.vstack([np.hstack([cv2.resize(tile,(550,309),interpolation=cv2.INTER_AREA) for tile in tiles[i:i+2]])
                              for i in (0,2)])
            output=destination/f"{label}_{frame}.jpg"
            cv2.imwrite(str(output),canvas,[cv2.IMWRITE_JPEG_QUALITY,92])
            panels.append(dict(teste=seq,quadro=item["quadro"],tipo=label,arquivo=output.relative_to(args.out).as_posix(),
                               iou_caixa_revisado=new["iou"],confianca_revisado=new["score"]))
        # A seleção de caixas tem uma classe e até uma máscara por quadro; os recortes medem alertas.
        print(f"Segmentação comparada em {seq}, {len(all_panels)} positivos",flush=True)
    csv_save(args.out/"mascaras_por_quadro.csv",rows)
    csv_save(args.out/"exemplos.csv",panels)
    groups=[]
    for seq in CFG["data"]:
        for tag in ["anterior_025","revisado_025","anterior_mesmo_limiar","revisado_escolhido","revisado_256",
                    "revisado_ponto_512","revisado_ponto_256","cromatico","sam_caixa_referencia"]:
            data=[r for r in rows if r["teste"]==seq and r["metodo"]==tag]
            valid=[r for r in data if r["tem_mascara"]]
            groups.append(dict(teste=seq,metodo=tag,n=len(data),mascaras=len(valid),
                               IoU=float(np.mean([r["iou"] for r in data])),Dice=float(np.mean([r["dice"] for r in data])),
                               IoU_condicional=float(np.mean([r["iou"] for r in valid])) if valid else None))
    csv_save(args.out/"mascaras_resumo.csv",groups)
    candidates=[("revisado_256",256,False),("revisado_escolhido",512,False),
                ("revisado_ponto_256",256,True),("revisado_ponto_512",512,True)]
    scores={key:{r["teste"]:r["IoU"] for r in groups if r["metodo"]==key} for key,_,_ in candidates}
    means={key:float(np.mean(list(values.values()))) for key,values in scores.items()}
    allowed=[]
    for key,size,guided in candidates:
        base="revisado_256" if size==256 else "revisado_escolhido"
        if not guided or (means[key]>=means[base]+.015 and
                          all(scores[key][s]>=scores[base][s]-.025 for s in CFG["data"])):
            allowed.append((key,size,guided))
    best=max(means[key] for key,_,_ in allowed)
    eligible=[item for item in allowed if means[item[0]]>=best-.012]
    key,size,guided=min(eligible,key=lambda item:(item[1],item[2],-means[item[0]]))
    json_save(args.out/"selecao_sam.json",
              dict(sam_imgsz=size,sam_ponto_rosa=guided,condicao=key,IoU_por_configuracao=scores,
                   regra="Ponto exige ganho médio ≥0,015 à mesma resolução e queda ≤0,025 por vídeo. Entre alternativas até 0,012 da melhor IoU média, favorece 256 e caixa simples."))


def matched_mask_controls(args):
    """Completa o comparativo a mesmo limiar, resolução e tamanho do SAM."""
    raw=load_raw(args.out)
    profile=json.loads((args.out/"selecao.json").read_text(encoding="utf-8"))
    cut=profile["confianca"]
    sam=SAM(str((args.assets/"mobile_sam.pt").resolve()))
    table,summary=[],[]
    variants=[("anterior_mesma_resolucao","anterior",str(profile["imgsz"])),
              ("revisado_416_mesmo_limiar","revisado","416")]
    for seq in CFG["data"]:
        images={r["id"]:r for r in samples(args.data,seq) if r["ref"] is not None}
        for tag,group,size in variants:
            batch=[]
            for row in raw[group][seq]["inferencias"][size]:
                if row["ref"] is None:
                    continue
                item=images[row["id"]]
                box,score=next(((b,s) for b,s in row["pred"] if s>=cut),(None,None))
                mask=segment(sam,item["image"],box,args.device)
                o,d=mask_metrics(mask,item["mask"])
                batch.append(dict(teste=seq,quadro=item["quadro"],metodo=tag,entrada=size,confianca=cut,
                                  score=score,iou_caixa=iou(box,item["ref"]),iou=o,dice=d,tem_mascara=bool(mask.any())))
            table.extend(batch)
            valid=[r for r in batch if r["tem_mascara"]]
            summary.append(dict(teste=seq,metodo=tag,n=len(batch),mascaras=len(valid),
                                IoU=float(np.mean([r["iou"] for r in batch])),
                                Dice=float(np.mean([r["dice"] for r in batch])),
                                IoU_condicional=float(np.mean([r["iou"] for r in valid])) if valid else None))
    csv_save(args.out/"mascaras_controles_por_quadro.csv",table)
    csv_save(args.out/"mascaras_controles_resumo.csv",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapa",required=True,choices=["inferir","comparar","mascaras","controles_sam"])
    parser.add_argument("--data",type=Path)
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--grupo",choices=["anterior","revisado"])
    parser.add_argument("--peso-teste-m1",type=Path)
    parser.add_argument("--peso-teste-m2",type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(os.getenv("PLUMA_THREADS",CFG["threads"])))
    if args.etapa=="inferir":
        infer(args,{"M1":args.peso_teste_m1,"M2":args.peso_teste_m2})
    elif args.etapa=="comparar":
        compare(args)
    elif args.etapa=="mascaras":
        evaluate_masks(args)
    else:
        matched_mask_controls(args)


if __name__=="__main__":
    main()
