"""National, zonal and fine-tuned training summary."""
import json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'e6/summary';OUT.mkdir(parents=True,exist_ok=True)
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station');ZONES=sorted(ROLE.rice_zone.unique())
MODELS=('tlag','gru','cbm','mlp');NAME={'tlag':'Transformer+lag'};YEARS=(2020,2019);SEEDS=(0,1,2)
def se(d,zone=None):
 z=np.load(V/d/'outer_predictions.npz');st=z['station'].astype(str);k=np.isin(st,ROLE.index[ROLE.rice_zone==zone]) if zone else np.ones(len(st),bool)
 e=(z['prediction'][k]-z['target'][k])**2;return pd.DataFrame(dict(station=np.repeat(st[k],e.shape[1]),lead=np.tile(np.arange(1,e.shape[1]+1),k.sum()),se=e.ravel()))
def score(D,**tag):
 D=D.assign(role=ROLE.role.reindex(D.station).values,zone=ROLE.rice_zone.reindex(D.station).values)
 g=D.groupby(['zone','role','lead']).se;return [pd.DataFrame(dict(sse=g.sum(),n=g.size())).reset_index().assign(**tag)]
rows=[]
for y in YEARS:
 for m in MODELS:
  for s in SEEDS:
   N=se(f'formal/{m}_y{y}_s{s}')
   for z in ZONES:
    rows+=score(N[N.station.isin(ROLE.index[ROLE.rice_zone==z])],model=NAME.get(m,m),way='national',year=y,seed=s)
    for w in ('scratch','ft'):rows+=score(se(f'e6/{m}_{z}_{w}_y{y}_s{s}',z),model=NAME.get(m,m),way=w,year=y,seed=s)
 for w,p in (('national',V/f'baselines/y{y}/pred_HGB.parquet'),('scratch',V/f'e6/hgb_zone/y{y}/pred_HGB_zone.parquet')):
  P=pd.read_parquet(p);rows+=score(pd.DataFrame(dict(station=P.station.astype(str),lead=P.lead,se=(P.pred-P.y)**2)),model='hgb',way=w,year=y,seed=0)
A=pd.concat(rows,ignore_index=True)
def pooled(keys):
 g=A.groupby(keys+['role','model','way','year','seed']);R=np.sqrt(g.sse.sum()/g.n.sum()).rename('rmse').reset_index()
 return R.groupby(keys+['role','model','way','year']).rmse.mean().reset_index()
def wide(R,keys):
 W=R.pivot_table(index=keys+['model','way','year'],columns='role',values='rmse').reset_index();W['transfer_loss']=W.holdout-W.train;return W
out={}
for name,keys in (('by_zone_lead',['zone','lead']),('by_zone',['zone']),('overall',[])):
 W=wide(pooled(keys),keys);W.round(5).to_csv(OUT/f'{name}.csv',index=False);out[name]=W
O=out['overall'];best={}
for m in [NAME.get(x,x) for x in MODELS+('hgb',)]:
 q=O[(O.model==m)&(O.year==2019)];best[m]=q.loc[q.holdout.idxmin(),'way']
(OUT/'summary.json').write_text(json.dumps(dict(rmse='pooled over samples, test year, 3-seed mean (HGB deterministic)',
 years='2020 primary test; 2019 second evaluation year, configuration selected on 2019 validation in the 2020 fold',
 overall=O.round(5).to_dict('records'),lowest_2019_holdout_way_per_model=best,note_2019_way='E7 start selection uses Transformer+lag only (rice448_stage3.py, e7/start.json); chosen on 2019, before the 2020 test'),indent=1))
print(O.round(4).to_string(index=False));print('best way (2019 held-out):',best)
