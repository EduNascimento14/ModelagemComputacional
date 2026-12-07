"""ERA5 por ponto público, com opção CDS para u/v nativos."""
import argparse
import csv
import json
import math
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from core import CFG, csv_save, json_save, sha

CDS = "reanalysis-era5-single-levels"
CDS_REQUEST = {
    "product_type": ["reanalysis"],
    "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature"],
    "year": "2026", "month": "11", "day": ["30"],
    "time": ["15:00", "16:00"],
    "area": [-23.0, -46.25, -23.5, -45.5],
    "data_format": "netcdf", "download_format": "unarchived"
}
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def vector(u, v):
    speed = math.hypot(u, v)
    toward = (math.degrees(math.atan2(u, v))+360)%360 if speed else None
    return speed, None if toward is None else (toward+180)%360, toward


def public(out, raw=None):
    entries=list(CFG["data"].values())
    params = dict(latitude=",".join(str(e["lat"]) for e in entries),
                  longitude=",".join(str(e["lon"]) for e in entries),start_date="2026-11-30",end_date="2026-11-30",
                  hourly="temperature_2m,wind_u_component_10m,wind_v_component_10m",
                  models="era5",wind_speed_unit="ms",timezone="GMT",elevation="nan,nan",cell_selection="nearest")
    url = ARCHIVE + "?" + urlencode(params)
    file = out / "era5_open_meteo.json"
    if raw is None:
        with urlopen(url, timeout=60) as response:
            file.write_bytes(response.read())
    else:
        file.write_bytes(raw.read_bytes())
    reports = json.loads(file.read_text(encoding="utf-8"))
    if len(reports)!=len(entries):
        raise ValueError("O número de localizações retornadas diverge da consulta.")
    return reports, dict(url=url,nome=file.name,sha256=sha(file))


def public_points(report):
    if report["utc_offset_seconds"] != 0:
        raise ValueError("A consulta precisa estar em UTC.")
    h=report["hourly"]
    rows=[]
    for hh in ("15","16"):
        i=h["time"].index(f"2026-11-30T{hh}:00")
        u,v=h["wind_u_component_10m"][i],h["wind_v_component_10m"][i]
        rows.append(dict(hora_utc=h["time"][i]+"+00:00", grade_lat=report["latitude"], grade_lon=report["longitude"],
                         grade_elev_m=report.get("elevation"), u10_m_s=u,v10_m_s=v,
                         t2m_C=h["temperature_2m"][i],origem="ERA5 via Open-Meteo, componentes u/v diretas da API"))
    return rows


def native(path, entry):
    import xarray as xr
    points=[]
    with xr.open_dataset(path) as ds:
        keys=set(ds.sizes)|set(ds.coords)
        lat="latitude" if "latitude" in keys else "lat"
        lon="longitude" if "longitude" in keys else "lon"
        time="valid_time" if "valid_time" in keys else "time"
        lon_value=entry["lon"]%360 if float(ds[lon].max())>180 else entry["lon"]
        data=ds.sel({lat:entry["lat"],lon:lon_value},method="nearest")
        for hh in ("15","16"):
            iso=f"2026-11-30T{hh}:00"
            row=data.sel({time:iso})
            points.append(dict(hora_utc=iso+"+00:00",grade_lat=float(row[lat]),grade_lon=float(row[lon]),
                               u10_m_s=float(row["u10"].squeeze()),v10_m_s=float(row["v10"].squeeze()),
                               t2m_C=float(row["t2m"].squeeze())-273.15,origem="Copernicus CDS NetCDF",
                               expver=str(row["expver"].values) if "expver" in row else None))
    return points


def summarize(points, entry, seq, t=None):
    first, last=points
    UTC=timezone.utc
    if t is None:
        t=datetime.fromisoformat(entry["local"]).replace(tzinfo=ZoneInfo(CFG["timezone"])).astimezone(UTC)
    t0=datetime.fromisoformat(first["hora_utc"])
    t1=datetime.fromisoformat(last["hora_utc"])
    a=(t-t0)/(t1-t0)
    def interpolate(key):
        return (1-a)*first[key]+a*last[key]
    u,v,T=[interpolate(key) for key in ("u10_m_s","v10_m_s","t2m_C")]
    speed,source,toward=vector(u,v)
    az=math.radians(entry["azimuth"])
    return dict(seq=seq,origem=first["origem"],hora_utc=t.isoformat(),latitude_camera=entry["lat"],
                longitude_camera=entry["lon"],grade_lat=first["grade_lat"],grade_lon=first["grade_lon"],
                peso_16Z=a,u10_m_s=u,v10_m_s=v,t2m_C=T,velocidade_m_s=speed,vento_de_deg=source,vento_para_deg=toward,
                componente_para_direita_m_s_hipotetica=u*math.cos(az)-v*math.sin(az),
                componente_para_frente_m_s_hipotetica=u*math.sin(az)+v*math.cos(az))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--meta",type=Path,help="Pasta com os CSV de PTS, para associação por quadro.")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--raw",type=Path)
    modes.add_argument("--netcdf",type=Path)
    modes.add_argument("--cds",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    json_save(args.out/"requisicao_cds.json", {"dataset":CDS,"request":CDS_REQUEST})
    if args.cds:
        import cdsapi
        path=args.out/"cds_era5.nc"
        if not path.exists():
            temp=args.out/"cds_era5.download"
            cdsapi.Client().retrieve(CDS,CDS_REQUEST).download(str(temp))
            if zipfile.is_zipfile(temp):
                with zipfile.ZipFile(temp) as z:
                    candidates=[name for name in z.namelist() if name.endswith(".nc")]
                    if len(candidates)!=1:
                        raise ValueError("O CDS retornou mais de um NetCDF. Combine u10/v10/t2m pelo tempo e use --netcdf.")
                    path.write_bytes(z.read(candidates[0]))
                temp.unlink()
            else:
                temp.replace(path)
        args.netcdf=path
    all_points, observations, manifests, paired=[],[],[],[]
    if not args.netcdf:
        reports,req=public(args.out,args.raw)
        manifests.append(req)
    for index,(seq, entry) in enumerate(CFG["data"].items()):
        if args.netcdf:
            pts=native(args.netcdf,entry)
            manifests.append(dict(sequencia=seq,nome=args.netcdf.name,sha256=sha(args.netcdf)))
        else:
            pts=public_points(reports[index])
        all_points.extend(dict(seq=seq,**p) for p in pts)
        observations.append(summarize(pts,entry,seq))
        if args.meta:
            with (args.meta/f"{seq}_quadros_pts.csv").open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    t=datetime.fromisoformat(row["utc_estimado_pelo_quicktime"])
                    paired.append(dict(quadro=row["quadro"],t_s=row["t_s"],**summarize(pts,entry,seq,t)))
    csv_save(args.out/"era5_horario.csv",all_points)
    csv_save(args.out/"era5_medido.csv",observations)
    csv_save(args.out/"era5_por_quadro.csv",paired)
    json_save(args.out/"era5_manifesto.json",manifests)


if __name__=="__main__":
    main()
