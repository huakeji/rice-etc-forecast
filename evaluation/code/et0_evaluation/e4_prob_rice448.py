"""Probabilistic ET0 evaluation."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'e4/prob_report';OUT.mkdir(parents=True,exist_ok=True)
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station')
SEEDS=(0,1,2);LV=[(0.5,0.25,0.75),(0.8,0.1,0.9),(0.9,0.05,0.95)];PIT_EXP=[.05,.05,.15,.25,.25,.15,.05,.05]
SEAS={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}
def load(p):
 z=np.load(p);Q=list(z['q']);raw=z['quantiles'];cross=int((np.diff(raw,axis=-1)<0).sum());q=np.sort(raw,axis=-1)
 return z,Q,q,cross,int((raw[...,Q.index(0.05)]>raw[...,Q.index(0.95)]).sum())
def long(y,s):
 z,Q,q,cross,inv=load(V/f'e4/tlag_q_y{y}_s{s}/outer_predictions.npz');n,L=z['target'].shape;t=z['target'].astype(float)
 o=z['origin'].astype('datetime64[D]');d=o[:,None]+np.arange(L)[None];st=np.repeat(z['station'],L)
 D=pd.DataFrame(dict(station=st,lead=np.tile(np.arange(1,L+1),n),date=d.ravel(),y=t.ravel()))
 for i,tau in enumerate(Q):D[f'q{tau}']=q[:,:,i].ravel()
 D['role']=ROLE.role.reindex(D.station).values;D['zone']=ROLE.rice_zone.reindex(D.station).values;D['season']=pd.DatetimeIndex(D.date).month.map(SEAS)
 D['qs']=sum(np.maximum(tau*(D.y-D[f'q{tau}']),(tau-1)*(D.y-D[f'q{tau}'])) for tau in Q)*2/len(Q)
 for c,lo,hi in LV:D[f'cov{int(c*100)}']=((D.y>=D[f'q{lo}'])&(D.y<=D[f'q{hi}'])).astype(float);D[f'w{int(c*100)}']=D[f'q{hi}']-D[f'q{lo}']
 D['abs_err']=(D.y-D['q0.5']).abs();D['pit']=(D[[f'q{tau}' for tau in Q]].values<D.y.values[:,None]).sum(1)
 D['high']=D.y>=D.groupby(['station','lead']).y.transform(lambda v:v.quantile(0.9))
 return D,dict(year=y,seed=s,adjacent_crossings=cross,q05_gt_q95=inv,samples=int(n*L))
M=['cov50','cov80','cov90','w50','w80','w90','qs']
def agg(D,keys):
 g=D.groupby(keys);A=g[M].mean();A['n']=g.size();A['spearman_w90_abserr']=g.apply(lambda x:spearmanr(x.w90,x.abs_err).statistic);return A.reset_index()
tabs={k:[] for k in ('by_lead','by_season','by_zone','high_days','pit')};cross=[];overall=[]
for y in (2019,2020):
 for s in SEEDS:
  D,c=long(y,s);cross.append(c);tag=dict(year=y,seed=s)
  tabs['by_lead'].append(agg(D,['role','lead']).assign(**tag));tabs['by_season'].append(agg(D,['role','season']).assign(**tag))
  tabs['by_zone'].append(agg(D,['role','zone']).assign(**tag));tabs['high_days'].append(agg(D[D.high],['role','lead']).assign(**tag))
  overall.append(agg(D,['role']).assign(**tag))
  P=D.groupby('role').pit.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(8),fill_value=0)
  tabs['pit'].append(P.rename(columns=lambda b:f'bin{b}').reset_index().assign(**tag))
mean=lambda T,keys:pd.concat(T).groupby(['year']+keys).mean(numeric_only=True).drop(columns='seed').reset_index()
for k,keys in (('by_lead',['role','lead']),('by_season',['role','season']),('by_zone',['role','zone']),('high_days',['role','lead']),('pit',['role'])):
 mean(tabs[k],keys).round(5).to_csv(OUT/f'{k}.csv',index=False)
O=mean(overall,['role']);vc=[];vx=[]
for s in SEEDS:
 z,Q,q,c,i=load(V/f'e4/tlag_q_y2020_s{s}/val_predictions.npz');t=z['target'];vx.append(dict(seed=s,adjacent_crossings=c,q05_gt_q95=i))
 vc.append(((t>=q[...,Q.index(0.05)])&(t<=q[...,Q.index(0.95)])).mean(0))
vc=np.mean(vc,0)
(OUT/'summary.json').write_text(json.dumps(dict(non_crossing='sort the 7 quantiles per sample (monotone rearrangement) before any metric',
 seed_rule='3-seed mean of metrics',years={'2020':'primary test year','2019':'second evaluation year (configuration selected on 2019 validation in the 2020 fold)'},crossings_before_sorting=cross,val2019_crossings_before_sorting=vx,overall=O.round(5).to_dict('records'),pit_expected=PIT_EXP,pit_rule='bin = number of the 7 sorted quantiles strictly below the target (0-7)',
 val2019_coverage90_by_lead=vc.round(5).tolist(),val2019_coverage90=float(vc.mean())),indent=1))
print(O.round(4).to_string(index=False));print('val 2019 cov90 by lead',vc.round(4),round(float(vc.mean()),4))
