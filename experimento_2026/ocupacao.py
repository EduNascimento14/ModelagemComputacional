"""Frequência no sensor e registrada sobre o primeiro quadro, por correspondências de fundo."""
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from core import csv_save, json_save


def overlay_map(media, out, n):
    size=(media.width,media.height)
    detector=cv2.ORB_create(nfeatures=1100, fastThreshold=14)
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    total=np.zeros(size[::-1],np.uint32)
    support=np.zeros_like(total)
    sensor=np.zeros_like(total)
    footprint=np.ones(size[::-1],np.uint8)
    corners=np.array([[[0,0],[size[0]-1,0],[size[0]-1,size[1]-1],[0,size[1]-1]]],np.float32)
    identity=np.eye(2,3,dtype=float)
    evidence=[]
    for idx,img in media.frames():
        mask=cv2.imread(str(out/'mascaras'/f'{idx:06}.png'),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError('Máscara ausente no mapa de ocupação')
        mask=(mask.reshape(media.height,media.width)>0).astype(np.uint8)
        sensor+=mask
        allowed=255*(1-cv2.dilate(mask,np.ones((11,11),np.uint8)))
        points,desc=detector.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),allowed)
        transform=None
        count=0
        if idx==0:
            reference=img.copy()
            basepts,basedesc=points,desc
            transform=identity
        elif desc is not None and basedesc is not None and len(basedesc)>=2:
            pairs=matcher.knnMatch(desc,basedesc,k=2)
            good=[a for group in pairs if len(group)==2 for a,b in [group] if a.distance<.72*b.distance]
            if len(good)>=10:
                src=np.float32([points[m.queryIdx].pt for m in good])
                dst=np.float32([basepts[m.trainIdx].pt for m in good])
                mat,used=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5)
                if mat is not None:
                    count=int(used.sum())
                    inliers=src[used.ravel()>0]
                    spread=cv2.contourArea(cv2.convexHull(inliers))/(size[0]*size[1]) if count>=3 else 0
                    if count>=10 and count>=.45*len(good) and spread>=.025:
                        transform=mat
        drift=None
        if transform is not None:
            drift=float(np.linalg.norm(cv2.transform(corners,transform)-corners,axis=2).max())
            total+=cv2.warpAffine(mask,transform,size,flags=cv2.INTER_NEAREST)
            support+=cv2.warpAffine(footprint,transform,size,flags=cv2.INTER_NEAREST)
        evidence.append(dict(quadro=idx,t_s=media.times[idx],registrado=transform is not None,
                             inliers=count,desloc_cantos_px_trabalho=drift,
                             matriz_para_quadro_0=transform.tolist() if transform is not None else None))
    good=[r['desloc_cantos_px_trabalho'] for r in evidence if r['registrado']]
    p95=float(np.percentile(good,95))
    # Uma imagem sem fundo registrável continua analisável em coordenadas do sensor.
    mode='registrado' if len(good)>=.9*n and p95>2 else 'sensor'
    selected=total if mode=='registrado' else sensor
    freq=selected/n
    csv_save(out/'registro_camera.csv',evidence)
    json_save(out/'mapa.json',dict(modo=mode,denominador=n,registrados=len(good),p95_cantos_px_trabalho=p95,
              regra='Registrar se ≥90% dos quadros válidos e movimento P95 dos cantos >2 px de trabalho.',
              ausencias='Quadros sem máscara contribuem zero. No mapa registrado, quadros sem registro e áreas fora de campo também contribuem zero.',
              grade=[media.width,media.height],max_frequencia=float(freq.max())))
    np.savez_compressed(out/'ocupacao_registrada.npz',contagem_registrada=total,suporte=support,
                        contagem_sensor=sensor,denominador=n)
    fig,ax=plt.subplots(figsize=(8.3,4.8),layout='constrained')
    extent=(0,media.native_w,media.native_h,0)
    ax.imshow(cv2.cvtColor(reference,cv2.COLOR_BGR2RGB),extent=extent)
    norm=Normalize(0,1)
    ax.imshow(freq,extent=extent,cmap='inferno',norm=norm,alpha=np.where(freq>0,.25+.62*np.sqrt(freq),0.))
    ax.set(title=f'Ocupação sobre o primeiro quadro · {mode} · N = {n}',xlabel='x (px nativos)',ylabel='y (px nativos)')
    fig.colorbar(ScalarMappable(norm=norm,cmap='inferno'),ax=ax,label='Fração de todos os quadros',shrink=.8)
    fig.savefig(out/'ocupacao_sobreposta.png',dpi=170)
    plt.close(fig)
