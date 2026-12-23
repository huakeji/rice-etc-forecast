"""Station and rice-type calendars from ChinaRiceCalendar rice pixels."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform, transform_bounds

BASE = Path(__file__).resolve().parents[1]
KINDS = ('Early','Middle','Late')
STAGES = ('transplanting','heading','maturity')
EARTH = 6371.0088


def haversine(lat,lon,lats,lons):
    a,b,c,d = [np.radians(x) for x in (lat,lon,lats,lons)]
    h = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 2*EARTH*np.arcsin(np.sqrt(np.clip(h,0,1)))


def window_for(src,lat,lon,radius):
    dlat=radius/110*1.1;dlon=dlat/max(math.cos(math.radians(lat)),.2)
    bounds=transform_bounds('EPSG:4326',src.crs,lon-dlon,lat-dlat,lon+dlon,lat+dlat,densify_pts=21)
    w=from_bounds(*bounds,transform=src.transform)
    col=max(0,math.floor(w.col_off));row=max(0,math.floor(w.row_off))
    stop_col=min(src.width,math.ceil(w.col_off+w.width));stop_row=min(src.height,math.ceil(w.row_off+w.height))
    if stop_col<=col or stop_row<=row:return None
    return Window(col,row,stop_col-col,stop_row-row)


def extract(sources,lat,lon):
    src=sources[0];w=window_for(src,lat,lon,50)
    if w is None:return {r:None for r in (30,50)}
    a=np.stack([s.read(1,window=w,masked=True).filled(np.nan).astype(float) for s in sources])
    rr,cc=np.indices(a.shape[1:]);rr=rr+w.row_off+.5;cc=cc+w.col_off+.5
    xx=src.transform.a*cc+src.transform.b*rr+src.transform.c
    yy=src.transform.d*cc+src.transform.e*rr+src.transform.f
    if src.crs.to_epsg()==4326:lons,lats=xx,yy
    else:
        xs,ys=transform(src.crs,'EPSG:4326',xx.ravel(),yy.ravel())
        lons=np.array(xs).reshape(xx.shape);lats=np.array(ys).reshape(yy.shape)
    distance=haversine(lat,lon,lats,lons)
    finite=np.all(np.isfinite(a)&(a>=1)&(a<=366),axis=0)
    ordered=(a[0]<a[1])&(a[1]<a[2])&((a[2]-a[0])>=60)
    good=finite&ordered
    result={}
    for radius in (30,50):
        local=distance<=radius;valid=local&good
        n=int(valid.sum())
        result[radius]={'n_joint':n,'n_transplanting':int((local&np.isfinite(a[0])&(a[0]>=1)&(a[0]<=366)).sum()),
            'n_bad_order_or_short':int((local&finite&~ordered).sum())}
        for i,stage in enumerate(STAGES):
            result[radius][stage]=float(np.median(a[i,valid])) if n else np.nan
    return result


def add_kc_support(calendar,kc,year=2020):
    lookup={k:v for k,v in kc.groupby(['station','rice_type'])}
    rows=[]
    for r in calendar.to_dict('records'):
        key=(r['station'],r['rice_type']);data=lookup.get(key)
        r['region_type_available']=data is not None
        r['supported_full_season']=False;r['supported_days']=0;r['calendar_days']=0
        r['unsupported_months']='';r['supported_day_fraction']=np.nan
        if r['detected']:
            lo=int(np.floor(r['transplanting']+.5));hi=int(np.floor(r['maturity']+.5))
            dates=pd.date_range(pd.Timestamp(year,1,1)+pd.Timedelta(days=lo-1),pd.Timestamp(year,1,1)+pd.Timedelta(days=hi-1))
            r['transplanting_doy']=lo;r['heading_doy']=int(np.floor(r['heading']+.5));r['maturity_doy']=hi
            r['calendar_days']=len(dates)
            supported=set(data.loc[data.month_supported,'month']) if data is not None else set()
            valid=np.isin(dates.month,sorted(supported))
            r['supported_days']=int(valid.sum());r['supported_full_season']=bool(valid.all())
            r['supported_day_fraction']=float(valid.mean())
            r['unsupported_months']=','.join(str(x) for x in sorted(set(dates.month)-supported))
        rows.append(r)
    return pd.DataFrame(rows)


def main(args):
    out=BASE/'calendars'/args.name;out.mkdir(parents=True,exist_ok=False)
    geo=pd.read_csv(BASE/'prepared_kc/station_metadata.csv',dtype={'station':str})
    kc=pd.read_csv(BASE/'prepared_kc/kc_station_type_month.csv',dtype={'station':str})
    raw=[];manifest=[]
    for kind in KINDS:
        files=[Path(args.source_dir)/f'{kind}_rice_{stage}_dates_{args.period}_rice_pixels.tif' for stage in STAGES]
        sources=[rasterio.open(p) for p in files]
        first=sources[0]
        for p,s in zip(files,sources):
            assert s.shape==first.shape and s.transform==first.transform and s.crs==first.crs
            manifest.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                             'crs':str(s.crs),'shape':list(s.shape),'transform':list(s.transform)})
        for station in geo.itertuples(index=False):
            values=extract(sources,station.lat,station.lon)
            for radius in (30,50):
                v=values[radius] or {'n_joint':0,'n_transplanting':0,'n_bad_order_or_short':0,**{s:np.nan for s in STAGES}}
                raw.append({'station':station.station,'rice_type':kind,'role':station.role,'rice_zone':station.rice_zone,
                            'kc_region':station.kc_region,'radius_km':radius,**v})
        for s in sources:s.close()
    raw=pd.DataFrame(raw)
    raw.to_csv(out/'both_radii.csv',index=False)
    chosen=[]
    for _,g in raw.groupby(['station','rice_type'],sort=True):
        g=g.sort_values('radius_km');ok=g[g.n_joint>=10]
        row=(ok.iloc[0] if len(ok) else g.iloc[0]).to_dict()
        row['detected']=bool(len(ok));row['calendar_source']=args.name
        if not len(ok):
            for stage in STAGES:row[stage]=np.nan
        chosen.append(row)
    selected=add_kc_support(pd.DataFrame(chosen),kc)
    selected.to_csv(out/'station_type_calendar.csv',index=False)
    detected=selected[selected.detected]
    full=detected[detected.supported_full_season]
    summary={'calendar':args.name,'period':args.period,'selection':'common valid ordered triplets, duration>=60d; >=10 pixels within30km, fallback50km per type',
        'detected_station_types':len(detected),'detected_stations':detected.station.nunique(),
        'types':detected.rice_type.value_counts().to_dict(),'radius_counts':detected.radius_km.value_counts().to_dict(),
        'no_detected_type_stations':448-detected.station.nunique(),
        'no_region_type_parameters':int((~detected.region_type_available).sum()),
        'full_kc_support_station_types':len(full),'full_kc_support_stations':full.station.nunique(),
        'full_kc_support_types':full.rice_type.value_counts().to_dict(),
        'calendar_exceeds_kc_months':int((detected.region_type_available&~detected.supported_full_season).sum()),
        'bad_triplet_count_R30':int(raw.loc[raw.radius_km==30,'n_bad_order_or_short'].sum()),
        'sources':manifest,'forecast_performance_not_read':True,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-dir',required=True);p.add_argument('--period',required=True);p.add_argument('--name',required=True)
    main(p.parse_args())
