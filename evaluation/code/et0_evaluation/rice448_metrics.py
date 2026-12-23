"""Full-year ET0 metric tables and paired differences."""
import json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'writing';OUT.mkdir(exist_ok=True)
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station');SEEDS=(0,1,2);B=2000
K=np.load(V/'formal/tlag_y2020_s0/outer_predictions.npz');ST=K['station'].astype(str);OR=K['origin'].astype(str);Y=K['target'].astype(float);N=len(ST)
key=pd.MultiIndex.from_arrays([ST,OR])
def deep(d):
 z=np.load(V/d/'outer_predictions.npz');k=pd.MultiIndex.from_arrays([z['station'].astype(str),z['origin'].astype(str)]);i=k.get_indexer(key)
 if (i<0).any() or not np.allclose(z['target'][i],Y,atol=1e-5):raise SystemExit(f'{d}: keys/targets differ from formal/tlag_y2020_s0')
 return z['prediction'][i].astype(float)
def tree(name):
 P=pd.read_parquet(V/f'baselines/y2020/pred_{name}.parquet');W=P.pivot_table(index=['station','origin'],columns='lead',values='pred');W.index=W.index.set_levels([W.index.levels[0].astype(str),W.index.levels[1].astype(str)])
 return W.reindex(key).to_numpy(float)
G={}
NAME={'tlag':'Transformer+lag'}
MECH={'mean':'Transformer+lag (equal-weight pooling)','recency':'Transformer+lag (recency pooling)',
      'noage':'Transformer+lag (no issue-age embedding)','norev':'Transformer+lag (no revision features)'}
for m in ('tlag','gru','cbm','mlp'):G[NAME.get(m,m.upper())]=[deep(f'formal/{m}_y2020_s{s}') for s in SEEDS]
G['Transformer']=[deep(f'e3/tlag_cur_y2020_s{s}') for s in SEEDS]
for m in ('gru','cbm','mlp'):G[m.upper()+'+lag']=[deep(f'e3/{m}_lag_y2020_s{s}') for s in SEEDS]
for v,name in MECH.items():G[name]=[deep(f'e3mech/tlag_{v}_s{s}') for s in SEEDS]
for t in ('HGB','HGB+lag','HS-cal','PMT-cal','PMT'):G[t]=[tree(t)]

lab={}
for s in np.unique(ST):
 z=np.load(V/f'lagged_shards/station_{s}.npz');o=z['origin'].astype('datetime64[D]');d=(o[:,None]+np.arange(7)).ravel();y=z['y'].ravel()
 lab[s]=pd.Series(y,index=d).groupby(level=0).first()
CL=np.full((N,7),np.nan);PE=np.full((N,7),np.nan);o=OR.astype('datetime64[D]')
for s in np.unique(ST):
 q=ST==s;L=lab[s];h=L[(L.index>=np.datetime64('2015-03-01'))&(L.index<=np.datetime64('2018-12-31'))]
 doy=pd.DatetimeIndex(h.index).dayofyear.to_numpy();c=np.array([h.values[np.minimum(np.abs(doy-k),366-np.abs(doy-k))<=15].mean() for k in range(1,367)])
 t=o[q][:,None]+np.arange(7);CL[q]=c[pd.DatetimeIndex(t.ravel()).dayofyear.to_numpy()-1].reshape(t.shape)
 PE[q]=np.repeat(L.reindex(pd.DatetimeIndex(o[q]-1)).to_numpy()[:,None],7,1)
G['climatology']=[CL];G['persistence']=[PE]
role=ROLE.role.reindex(ST).to_numpy();zone=ROLE.rice_zone.reindex(ST).to_numpy()
lat=np.array([np.load(V/f'lagged_shards/station_{s}.npz')['x'][0,0,6] for s in np.unique(ST)]);lon=np.array([np.load(V/f'lagged_shards/station_{s}.npz')['x'][0,0,7] for s in np.unique(ST)])
blk=pd.Series([f'{int(np.floor(a/2))}_{int(np.floor(b/2))}' for a,b in zip(lat,lon)],index=np.unique(ST)).reindex(ST).to_numpy()
REF=('climatology','persistence');ok=np.isfinite(Y)&np.all([np.isfinite(p) for g,P in G.items() if g not in REF for p in P],0)
okr=ok&np.isfinite(CL)&np.isfinite(PE)
def met(p,y):
 e=p-y;r=np.corrcoef(p,y)[0,1];a=p.std()/y.std();b=p.mean()/y.mean()
 return dict(n=len(e),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(np.abs(e)),bias=e.mean(),r2=r**2,nse=1-np.sum(e**2)/np.sum((y-y.mean())**2),kge=1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2))
SUB={'all':np.ones(N,bool),'train':role=='train','holdout':role=='holdout'}
rows=[];cum=[];hig=[];stn=[]
yq=pd.DataFrame(Y).groupby(ST).transform(lambda v:v.quantile(0.9)).to_numpy();HI=Y>=yq
for g,P in G.items():
 if g in REF:continue
 for sr,q in SUB.items():
  for L in ['1-7']+list(range(1,8)):
   cols=slice(None) if L=='1-7' else [L-1];mk=ok[q][:,cols];rows.append(dict(model=g,stations=sr,lead=L,**pd.DataFrame([met(p[q][:,cols][mk],Y[q][:,cols][mk]) for p in P]).mean().to_dict()))
  c=ok[q].all(1);cum.append(dict(model=g,stations=sr,**pd.DataFrame([met(p[q][c].sum(1),Y[q][c].sum(1)) for p in P]).mean().to_dict()))
  h=ok[q]&HI[q];hig.append(dict(model=g,stations=sr,**pd.DataFrame([met(p[q][h],Y[q][h]) for p in P]).mean().to_dict()))
 se=np.mean([(p-Y)**2 for p in P],0);D=pd.DataFrame(dict(station=ST,role=role,zone=zone,sse=np.where(ok,se,0).sum(1),n=ok.sum(1))).groupby(['station','role','zone'])[['sse','n']].sum()
 stn.append(D.assign(rmse=np.sqrt(D.sse/D.n),model=g).reset_index()[['model','station','role','zone','rmse','n']])
M=pd.DataFrame(rows);M.round(5).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(cum).round(5).to_csv(OUT/'cum7.csv',index=False);pd.DataFrame(hig).round(5).to_csv(OUT/'high.csv',index=False)
S=pd.concat(stn);S.round(5).to_csv(OUT/'station_rmse.csv',index=False)
SE={g:np.where(okr if g in REF else ok,np.mean([(p-Y)**2 for p in P],0),0) for g,P in G.items()}
sk=[]
for g in G:
 for sr,q in SUB.items():
  for ref in REF:sk.append(dict(model=g,stations=sr,reference=ref,msess=1-np.where(okr,SE[g],0)[q].sum()/SE[ref][q].sum(),n=int(okr[q].sum())))
pd.DataFrame(sk).round(5).to_csv(OUT/'skill.csv',index=False)
rng=np.random.default_rng(0)
def diff(a,b,q,cols):
 bl=pd.factorize(blk[q])[0];nb=bl.max()+1
 sa=np.bincount(bl,SE[a][q][:,cols].sum(1),nb);sb=np.bincount(bl,SE[b][q][:,cols].sum(1),nb);n=np.bincount(bl,ok[q][:,cols].sum(1),nb)
 W=rng.multinomial(nb,np.ones(nb)/nb,size=B);d=np.sqrt(W@sa/(W@n))-np.sqrt(W@sb/(W@n))
 return np.sqrt(sa.sum()/n.sum())-np.sqrt(sb.sum()/n.sum()),np.percentile(d,2.5),np.percentile(d,97.5),nb
PAIRS=[(m,'Transformer+lag') for m in ('GRU','CBM','MLP','HGB','HGB+lag','HS-cal','PMT-cal','PMT')]+[('Transformer','Transformer+lag'),('GRU','GRU+lag'),('CBM','CBM+lag'),('MLP','MLP+lag'),('HGB','HGB+lag')]+[(name,'Transformer+lag') for name in MECH.values()]
dr=[]
for a,b in PAIRS:
 for sr in ('train','holdout'):
  for lg,cols in (('1-7',slice(None)),('1-3',slice(0,3)),('4-7',slice(3,7))):
   d,lo,hi,nb=diff(a,b,SUB[sr],cols);dr.append(dict(a=a,b=b,stations=sr,leads=lg,rmse_a_minus_b=d,lo95=lo,hi95=hi,blocks=nb))
DR=pd.DataFrame(dr)

for name in MECH.values():
 for sr in ('train','holdout'):
  for lg in ('1-7','1-3','4-7'):
   g=lambda a:DR[(DR.a==a)&(DR.b=='Transformer+lag')&(DR.stations==sr)&(DR.leads==lg)].rmse_a_minus_b.iloc[0]
   DR.loc[(DR.a==name)&(DR.stations==sr)&(DR.leads==lg),'gain_kept']=(g('Transformer')-g(name))/g('Transformer')
DR.round(5).to_csv(OUT/'diff.csv',index=False)
T=M[M.lead=='1-7'].pivot_table(index='model',columns='stations',values='rmse')
(OUT/'summary.json').write_text(json.dumps(dict(fold=2020,samples=int(N*7),model_samples=int(ok.sum()),skill_samples=int(okr.sum()),
 seed_rule='point metrics: 3-seed mean of per-seed metrics; differences/CI: 3-seed mean squared error per sample',
 bootstrap='2x2 deg spatial blocks of stations, 2000 resamples, seed 0, within training or held-out stations',
 rmse_1to7=T.round(4).to_dict('index')),indent=1))
print(T.round(4).sort_values('all').to_string());print(DR[DR.leads=='1-7'].round(4).to_string(index=False))
