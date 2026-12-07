"""Cenários didáticos 2D de advecção-difusão para as medições originais."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from core import CFG, csv_save, json_save

EARTH_M = 6371000.0


def puff_surface(age, u, v, rate, sigma0, diffusivity, mesh, dt):
    """Solução de Green com vento uniforme e emissão contínua integrada pelo ponto médio."""
    xx,yy=mesh
    field=np.zeros(xx.shape)
    for t in age:
        var=sigma0*sigma0+2*diffusivity*t
        delta=(xx-u*t)**2+(yy-v*t)**2
        field += rate*dt/(2*math.pi*var)*np.exp(-delta/(2*var))
    return field


def scenario(seq, source, met, end, options, explicit, out):
    u,v=float(met["u10_m_s"]),float(met["v10_m_s"])
    theta=math.radians(source["azimuth"])
    if seq in explicit:
        position=explicit[seq]
        lat,lon=float(position["lat"]),float(position["lon"])
        dsx=math.radians(lon-source["lon"])*EARTH_M*math.cos(math.radians(source["lat"]))
        dsy=math.radians(lat-source["lat"])*EARTH_M
        how=position["origem"]
    else:
        dsx=source["distance_m"]*math.sin(theta)
        dsy=source["distance_m"]*math.cos(theta)
        lat=source["lat"]+math.degrees(dsy/EARTH_M)
        lon=source["lon"]+math.degrees(dsx/(EARTH_M*math.cos(math.radians(source["lat"]))))
        how="distância câmera–fonte e azimute nominal tratados como visada e norte verdadeiro"
    releases=max(1,math.ceil(end/options.passo))
    dt=end/releases
    age=end-(np.arange(releases)+.5)*dt
    k_choices=np.array(options.difusividade)
    margin=max(6*math.sqrt(options.sigma**2+2*k_choices[-1]*end),6.)
    x=np.linspace(min(0,u*end,-dsx)-margin,max(0,u*end,-dsx)+margin,244)
    y=np.linspace(min(0,v*end,-dsy)-margin,max(0,v*end,-dsy)+margin,244)
    mesh=np.meshgrid(x,y)
    fields=[puff_surface(age,u,v,options.taxa,options.sigma,k,mesh,dt) for k in k_choices]
    labels=["Difusão baixa","Difusão nominal","Difusão alta"]
    high=max(float(field.max()) for field in fields)
    fig,axes=plt.subplots(1,3,figsize=(11.8,5.25),layout="constrained",sharex=True,sharey=True)
    fig.suptitle(f"{seq} | cenário simulado em vista superior ao fim de {end:.2f} s",fontsize=14)
    output=[]
    for ax,field,k,label in zip(axes,fields,k_choices,labels):
        display=ax.pcolormesh(x,y,field,cmap="magma",vmin=0,vmax=high,shading="auto")
        ax.scatter(0,0,s=35,marker="D",c="#7ee8ef",edgecolors="#09252b",zorder=4,label="Fonte aproximada")
        ax.scatter(-dsx,-dsy,s=35,marker="o",c="white",edgecolors="#09252b",zorder=4,label="Câmera")
        ax.arrow(0,0,u*end*.8,v*end*.8,width=.12,head_width=1.05,length_includes_head=True,
                 color="#7ee8ef",alpha=.9,zorder=3)
        ax.set(title=f"{label}\nK = {k:.2f} m²/s",xlabel="Leste da fonte (m)")
        ax.set_aspect("equal",adjustable="box")
        mass=float(np.trapezoid(np.trapezoid(field,x,axis=1),y))
        output.append(dict(seq=seq,K_m2_s=float(k),massa_integral_ua=mass,massa_emitida_ua=options.taxa*end,
                           integracao_fracao=mass/(options.taxa*end),
                           sigma_puff_mais_antigo_m=math.sqrt(options.sigma**2+2*k*end),
                           x_advectivo_m=u*end,y_advectivo_m=v*end))
    axes[0].set_ylabel("Norte da fonte (m)")
    axes[0].legend(loc="upper right",fontsize=7)
    fig.colorbar(display,ax=axes,label="Traçador por área (unidades arbitrárias/m²)",shrink=.72)
    fig.savefig(out/f"{seq}_cenario_superior.png",dpi=160)
    plt.close(fig)
    times=np.array([end/4,end/2,end])
    snapshots=[]
    for elapsed in times:
        count=max(1,math.ceil(elapsed/options.passo))
        step=elapsed/count
        ages=(np.arange(count)+.5)*step
        snapshots.append(puff_surface(ages,u,v,options.taxa,options.sigma,k_choices[1],mesh,step))
    fig,axes=plt.subplots(1,3,figsize=(11.8,5.0),layout="constrained",sharex=True,sharey=True)
    fig.suptitle(f"{seq} · cenário simulado | {source['local'].replace('T',' ')} (UTC−3)\n"
                 f"Fonte estimada {lat:.5f}°, {lon:.5f}°  ·  ERA5 a 10 m  ·  K = {k_choices[1]:.2f} m²/s",fontsize=12)
    lim=3.3*math.sqrt(options.sigma**2+2*k_choices[1]*end)
    xlim=(min(0,u*end,-dsx)-lim,max(0,u*end,-dsx)+lim)
    ylim=(min(0,v*end,-dsy)-lim,max(0,v*end,-dsy)+lim)
    norm=PowerNorm(.45,vmin=0,vmax=max(f.max() for f in snapshots))
    for ax,t,field in zip(axes,times,snapshots):
        im=ax.pcolormesh(x,y,field,cmap="magma",norm=norm,shading="auto")
        ax.scatter(0,0,marker="D",c="cyan",edgecolors="black",s=27,zorder=4,label="Fonte")
        ax.scatter(-dsx,-dsy,marker="o",c="white",edgecolors="black",s=24,zorder=4,label="Câmera")
        ax.annotate("",xy=(u*t,v*t),xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color="cyan",lw=1.6))
        ax.annotate("N",xy=(.12,.94),xytext=(.12,.73),xycoords="axes fraction",color="white",
                    ha="center",arrowprops=dict(arrowstyle="-|>",color="white"))
        bar=5.
        ax.plot([xlim[0]+1,xlim[0]+1+bar],[ylim[0]+1.4]*2,color="white",lw=2)
        ax.text(xlim[0]+1,ylim[0]+2.4,"5 m",color="white",fontsize=8)
        ax.set(title=f"t = {t:.2f} s",aspect="equal",xlabel="Leste (m)",xlim=xlim,ylim=ylim)
    axes[0].set_ylabel("Norte (m)")
    axes[-1].legend(loc="upper right",fontsize=7)
    fig.colorbar(im,ax=axes,label="Traçador (u.a./m²)",shrink=.7)
    fig.savefig(out/f"{seq}_evolucao_superior.png",dpi=175)
    plt.close(fig)
    np.savez_compressed(out/f"{seq}_evolucao.npz",tempo_s=times,x_m=x,y_m=y,campos=snapshots)
    np.savez_compressed(out/f"{seq}_campos_simulados.npz",x_leste_m=x,y_norte_m=y,campos=np.asarray(fields),K=k_choices)
    return output,dict(seq=seq,fonte_lat=lat,fonte_lon=lon,origem_posicao=how,
                       u10_m_s=u,v10_m_s=v, vento_origem=met["origem"],hora_era5_utc=met["hora_utc"],
                       duracao_s=end,passo_emissao_s=dt,emissao_ua_s=options.taxa,sigma0_m=options.sigma,
                       difusividades_m2_s=options.difusividade,
                       formula="soma q Δt exp(-r²/(2(σ₀²+2Kτ))) / (2π(σ₀²+2Kτ))",
                       natureza="simulação 2D condicional sem calibração pela imagem")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("era5","metadados","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fontes",type=Path,help="JSON de posição fornecida e origem por medição.")
    p.add_argument("--difusividade",nargs=3,type=float,default=[.10,.30,.80])
    p.add_argument("--taxa",type=float,default=1.0)
    p.add_argument("--sigma",type=float,default=.50)
    p.add_argument("--passo",type=float,default=.20)
    args=p.parse_args()
    if min([args.taxa,args.sigma,args.passo,*args.difusividade])<=0 or sorted(args.difusividade)!=args.difusividade:
        p.error("Use parâmetros positivos e difusividades ordenadas.")
    measured=json.loads(args.metadados.read_text(encoding="utf-8"))
    explicit=json.loads(args.fontes.read_text(encoding="utf-8")) if args.fontes else {}
    with args.era5.open(encoding="utf-8",newline="") as f:
        winds={r["seq"]:r for r in csv.DictReader(f)}
    args.out.mkdir(parents=True,exist_ok=True)
    sensitivity,params=[],[]
    for row in measured:
        seq=row["sequencia"]
        result,setting=scenario(seq,CFG["data"][seq],winds[seq],float(row["ultimo_pts_s"]),args,explicit,args.out)
        sensitivity.extend(result)
        params.append(setting)
    csv_save(args.out/"sensibilidade_cenario.csv",sensitivity)
    json_save(args.out/"parametros_cenario.json",params)


if __name__=="__main__":
    main()
