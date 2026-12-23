"""Local adaptation summary."""
import json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'e7/summary';OUT.mkdir(parents=True,exist_ok=True)
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str});H=ROLE[ROLE.role=='holdout'].set_index('station').rice_zone
WAY=json.loads((V/'e7/start.json').read_text())['start'];SEEDS=(0,1,2)
def src(z,s):return V/('formal/tlag_y2020_s%d'%s if WAY=='national' else f'e6/tlag_{z}_{WAY}_y2020_s{s}')
rows=[]
for s in SEEDS:
 Z={}
 for z in sorted(H.unique()):
  d=np.load(src(z,s)/'outer_predictions.npz');st=d['station'].astype(str)
  for h in H.index[H==z]:
   q=st==h;Z[h]=pd.DataFrame(d['prediction'][q]-d['target'][q],index=d['origin'][q].astype(str))
 for h,e in Z.items():rows.append(dict(arm='zero-shot',data='-',seed=s,station=h,zone=H[h],sse=float((e**2).values.sum()),n=e.size))
 for arm in ('scratch','ft'):
  for tag in ('d90','d365','all'):
   for h in H.index:
    d=np.load(V/f'e7/{arm}_{tag}_s{s}/{h}/outer_predictions.npz');e=pd.DataFrame(d['prediction']-d['target'],index=d['origin'].astype(str))
    if not e.index.equals(Z[h].index):raise SystemExit(f'{arm}_{tag}_s{s}/{h}: keys differ from zero-shot')
    rows.append(dict(arm=arm,data=tag,seed=s,station=h,zone=H[h],sse=float((e**2).values.sum()),n=e.size))
A=pd.DataFrame(rows)
def pooled(keys):
 g=A.groupby(keys+['arm','data','seed']);R=np.sqrt(g.sse.sum()/g.n.sum()).rename('rmse').reset_index();return R.groupby(keys+['arm','data']).rmse.mean().reset_index()
O=pooled([]);Zn=pooled(['zone'])
St=A.assign(rmse=np.sqrt(A.sse/A.n)).groupby(['station','zone','arm','data']).rmse.mean().reset_index()
zs=St[St.arm=='zero-shot'].set_index('station').rmse;St['delta_vs_zero_shot']=St.rmse-St.station.map(zs)
TOL=0.001
g_=St[St.arm!='zero-shot'].groupby(['arm','data']).delta_vs_zero_shot
imp=pd.concat([g_.apply(lambda d:float((d<=-TOL).mean())).rename('share_improved'),g_.apply(lambda d:float((d>=TOL).mean())).rename('share_worse')],axis=1).reset_index()
O=O.merge(imp,on=['arm','data'],how='left');O['delta_vs_zero_shot']=O.rmse-float(O.loc[O.arm=='zero-shot','rmse'].iloc[0])
O.round(5).to_csv(OUT/'overall.csv',index=False);Zn.round(5).to_csv(OUT/'by_zone.csv',index=False);St.round(5).to_csv(OUT/'stations.csv',index=False)
(OUT/'summary.json').write_text(json.dumps(dict(start_way=WAY,stations=int(len(H)),rule='pooled RMSE over samples, 3-seed mean; share_improved/share_worse = stations whose 3-seed mean RMSE is lower/higher than zero-shot by at least 0.001 mm/d',
 local_window='last 90/365 issue days of the training period (targets <= 2018-12-31); early stopping on the station 2019',overall=O.round(5).to_dict('records')),indent=1))
print(O.round(4).to_string(index=False));print(Zn[Zn.data.isin(['-','all'])].pivot_table(index='zone',columns='arm',values='rmse').round(4))
