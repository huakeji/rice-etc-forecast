"""Spatial-block bootstrap confidence intervals."""
import json,os
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'writing'
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station');SEEDS=(0,1,2);B=2000
LAT={};LON={}
for p in (V/'lagged_shards').glob('station_*.npz'):
 z=np.load(p);s=str(z['station'][0]);LAT[s],LON[s]=float(z['x'][0,0,6]),float(z['x'][0,0,7])
BLK={s:f'{int(np.floor(LAT[s]/2))}_{int(np.floor(LON[s]/2))}' for s in LAT}
def weights(blocks,seed):
 u,inv=np.unique(blocks,return_inverse=True);rng=np.random.default_rng(seed)
 return inv,len(u),rng.multinomial(len(u),np.ones(len(u))/len(u),size=B)
def bsum(inv,nb,v):return np.bincount(inv,v,nb)
def ci(x):return float(np.percentile(x,2.5)),float(np.percentile(x,97.5))
def rmse_ci(st,se,seed=0):
 inv,nb,W=weights(np.array([BLK[s] for s in st]),seed);a=bsum(inv,nb,se);n=bsum(inv,nb,np.ones_like(se))
 d=np.sqrt(W@a/(W@n));return float(np.sqrt(a.sum()/n.sum())),*ci(d),d
def rmse_ci_seeds(st,ses,seed=0):
 inv,nb,W=weights(np.array([BLK[s] for s in st]),seed);n=bsum(inv,nb,np.ones_like(ses[0]));A=[bsum(inv,nb,e) for e in ses]
 d=np.mean([np.sqrt(W@a/(W@n)) for a in A],0);return float(np.mean([np.sqrt(a.sum()/n.sum()) for a in A])),*ci(d),d
def keyset(y):
 K=np.load(V/f'formal/tlag_y{y}_s0/outer_predictions.npz');return K['station'].astype(str),K['origin'].astype(str),K['target'].astype(float)
def deep(d,key,Y):
 z=np.load(V/d/'outer_predictions.npz');k=pd.MultiIndex.from_arrays([z['station'].astype(str),z['origin'].astype(str)]);i=k.get_indexer(key)
 if (i<0).any() or not np.allclose(z['target'][i],Y,atol=1e-5):raise SystemExit(f'{d}: keys differ')
 return z['prediction'][i].astype(float)
def tree(y,name,key):
 P=pd.read_parquet(V/f'baselines/y{y}/pred_{name}.parquet');W=P.pivot_table(index=['station','origin'],columns='lead',values='pred')
 W.index=W.index.set_levels([W.index.levels[0].astype(str),W.index.levels[1].astype(str)]);return W.reindex(key).to_numpy(float)
ST,OR,Y=keyset(2020);key=pd.MultiIndex.from_arrays([ST,OR]);N=len(ST);role=ROLE.role.reindex(ST).to_numpy();zone=ROLE.rice_zone.reindex(ST).to_numpy()
NAME={'tlag':'Transformer+lag'}
G={NAME.get(m,m.upper()):[deep(f'formal/{m}_y2020_s{s}',key,Y) for s in SEEDS] for m in ('tlag','gru','cbm','mlp')}
for t in ('HGB','PMT-cal','HS-cal'):G[t]=[tree(2020,t,key)]
SE={g:np.mean([(p-Y)**2 for p in P],0) for g,P in G.items()};ok=np.isfinite(Y)&np.all([np.isfinite(v) for v in SE.values()],0)
SUB={'train':role=='train','holdout':role=='holdout','all':np.ones(N,bool)}

R=[]
for g in SE:
 for sr in ('train','holdout'):
  for L in range(7):
   m=SUB[sr]&ok[:,L];r,lo,hi,_=rmse_ci(ST[m],SE[g][m,L]);R.append(dict(model=g,stations=sr,lead=L+1,rmse=r,lo=lo,hi=hi))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_rmse_lead.csv',index=False)

o=OR.astype('datetime64[D]');lab={};rain=np.zeros((N,7),bool)
for s in np.unique(ST):
 z=np.load(V/f'lagged_shards/station_{s}.npz');so=z['origin'].astype('datetime64[D]')
 lab[s]=pd.Series(z['y'].ravel(),index=(so[:,None]+np.arange(7)).ravel()).groupby(level=0).first();q=ST==s;i=pd.Index(so).get_indexer(o[q]);rain[q]=z['x'][i,:,3]>0
CL=np.full((N,7),np.nan);PE=np.full((N,7),np.nan)
for s in np.unique(ST):
 q=ST==s;Lb=lab[s];h=Lb[(Lb.index>=np.datetime64('2015-03-01'))&(Lb.index<=np.datetime64('2018-12-31'))];doy=pd.DatetimeIndex(h.index).dayofyear.to_numpy()
 c=np.array([h.values[np.minimum(np.abs(doy-k),366-np.abs(doy-k))<=15].mean() for k in range(1,367)]);t=o[q][:,None]+np.arange(7)
 CL[q]=c[pd.DatetimeIndex(t.ravel()).dayofyear.to_numpy()-1].reshape(t.shape);PE[q]=np.repeat(Lb.reindex(pd.DatetimeIndex(o[q]-1)).to_numpy()[:,None],7,1)
okr=ok&np.isfinite(CL)&np.isfinite(PE);R=[]
for g in ('Transformer+lag','GRU','MLP','CBM','HGB','PMT-cal'):
 for sr in ('train','holdout'):
  for L in range(7):
   m=SUB[sr]&okr[:,L];inv,nb,W=weights(np.array([BLK[s] for s in ST[m]]),1)
   a=bsum(inv,nb,SE[g][m,L]);c_=bsum(inv,nb,(CL[m,L]-Y[m,L])**2);p_=bsum(inv,nb,(PE[m,L]-Y[m,L])**2)
   for ref,b in (('clim',c_),('pers',p_)):
    d=1-(W@a)/(W@b);R.append(dict(model=g,stations=sr,lead=L+1,reference=ref,ss=float(1-a.sum()/b.sum()),lo=ci(d)[0],hi=ci(d)[1]))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_skill_lead.csv',index=False)

season=pd.Series(pd.DatetimeIndex((o[:,None]+np.arange(7)).ravel()).month).map({12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}).to_numpy().reshape(N,7)
se=SE['Transformer+lag'];R=[];D=[]
Sx=np.repeat(ST[:,None],7,1)
for sr in ('all','train','holdout'):
 Q=np.repeat(SUB[sr][:,None],7,1)&ok
 inv,nb,W=weights(np.array([BLK[s] for s in Sx[Q]]),2);e=se[Q];yv=Y[Q];sea=season[Q];rf=rain[Q]
 def grp(mask):
  a=bsum(inv,nb,np.where(mask,e,0));n=bsum(inv,nb,mask.astype(float));ys=bsum(inv,nb,np.where(mask,yv,0))
  r=np.sqrt(W@a/(W@n));rel=r/((W@ys)/(W@n));return np.sqrt(a.sum()/n.sum()),np.sqrt(a.sum()/n.sum())/(ys.sum()/n.sum()),r,rel
 for s_ in ('DJF','MAM','JJA','SON'):
  out={}
  for f in (True,False):
   r0,rel0,r,rel=grp((sea==s_)&(rf==f));out[f]=(r,rel);R.append(dict(group='season_rain',stations=sr,season=s_,rain=f,rmse=r0,lo=ci(r)[0],hi=ci(r)[1],rel=rel0,rel_lo=ci(rel)[0],rel_hi=ci(rel)[1]))
  d=out[True][0]-out[False][0];dr=out[True][1]-out[False][1]
  D.append(dict(test='rain_minus_dry',stations=sr,season=s_,d_rmse_lo=ci(d)[0],d_rmse_hi=ci(d)[1],d_rel_lo=ci(dr)[0],d_rel_hi=ci(dr)[1]))
 Lx=np.repeat(np.arange(1,8)[None],N,0)[Q]
 for L in range(1,8):
  for f in (True,False):
   r0,rel0,r,rel=grp((Lx==L)&(rf==f));R.append(dict(group='lead_rain',stations=sr,lead=L,rain=f,rmse=r0,lo=ci(r)[0],hi=ci(r)[1],rel=rel0,rel_lo=ci(rel)[0],rel_hi=ci(rel)[1]))
for z_ in sorted(ROLE.rice_zone.unique()):
 draws={}
 for k,sr in enumerate(('train','holdout')):
  m=SUB[sr]&(zone==z_);Q=np.repeat(m[:,None],7,1)&ok;r,lo,hi,d=rmse_ci(Sx[Q],se[Q],seed=10+k);draws[sr]=d
  R.append(dict(group='zone',stations=sr,zone=z_,rmse=r,lo=lo,hi=hi))
 dd=draws['holdout']-draws['train'];D.append(dict(test='holdout_minus_train',zone=z_,d_rmse_lo=ci(dd)[0],d_rmse_hi=ci(dd)[1]))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_strat.csv',index=False);pd.DataFrame(D).round(5).to_csv(OUT/'ci_tests.csv',index=False)

Qz=[np.sort(np.load(V/f'e4/tlag_q_y2020_s{s}/outer_predictions.npz')['quantiles'],axis=-1) for s in SEEDS]
z0=np.load(V/'e4/tlag_q_y2020_s0/outer_predictions.npz');k0=pd.MultiIndex.from_arrays([z0['station'].astype(str),z0['origin'].astype(str)]);ix=k0.get_indexer(key)
Qs=[q[ix] for q in Qz];
yq=np.quantile(np.where(ok,Y,np.nan),0.9,axis=None)
hi_thr=pd.DataFrame(np.where(ok,Y,np.nan)).groupby(ST).transform(lambda v:np.nanquantile(v.values,0.9)).to_numpy()
COV={'90':(0,6),'80':(1,5),'50':(2,4)};R=[]
for sr in ('train','holdout'):
 Q=np.repeat(SUB[sr][:,None],7,1)&ok;inv,nb,W=weights(np.array([BLK[s] for s in Sx[Q]]),3)
 for lv,(a,b) in COV.items():
  inside=np.mean([((Y>=q[...,a])&(Y<=q[...,b])) for q in Qs],0)[Q];Lx=np.repeat(np.arange(1,8)[None],N,0)[Q]
  for L in range(1,8):
   m=(Lx==L).astype(float);c=bsum(inv,nb,inside*m);n=bsum(inv,nb,m);d=(W@c)/(W@n)
   R.append(dict(stations=sr,level=lv,group='lead',key=str(L),cov=float(c.sum()/n.sum()),lo=ci(d)[0],hi=ci(d)[1]))
 inside=np.mean([((Y>=q[...,0])&(Y<=q[...,6])) for q in Qs],0)[Q]
 for g,keys,vals in (('season',('DJF','MAM','JJA','SON'),season[Q]),('zone',tuple(sorted(ROLE.rice_zone.unique())),np.repeat(zone[:,None],7,1)[Q]),('high',('top10',),np.where((Y>=hi_thr)[Q],'top10','other'))):
  for k in keys:
   m=(vals==k).astype(float);c=bsum(inv,nb,inside*m);n=bsum(inv,nb,m)
   if n.sum()==0:continue
   d=(W@c)/np.maximum(W@n,1e-9);R.append(dict(stations=sr,level='90',group=g,key=k,cov=float(c.sum()/n.sum()),lo=ci(d)[0],hi=ci(d)[1]))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_coverage.csv',index=False)

E=pd.read_parquet(V/'e9_etc/etc_samples.parquet');E['se']=(E.etc_pred-E.etc_ref)**2;R=[]
for L in range(1,8):
 m=E.lead==L;r,lo,hi,_=rmse_ci(E.station[m].astype(str).values,E.se[m].values,seed=4);R.append(dict(group='lead',key=str(L),rmse=r,lo=lo,hi=hi,rel=r/E.etc_ref[m].mean()))
for z_,g in E.groupby('rice_zone'):
 r,lo,hi,_=rmse_ci(g.station.astype(str).values,g.se.values,seed=5);R.append(dict(group='zone',key=z_,rmse=r,lo=lo,hi=hi,rel=r/g.etc_ref.mean()))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_etc.csv',index=False)

def run_se(model,way,y=2020):
 out=np.full((N,7),np.nan)
 if way=='national':return [(p-Y)**2 for p in G[NAME.get(model,model.upper())]]
 if model=='hgb':
  P=pd.read_parquet(V/f'e6/hgb_zone/y{y}/pred_HGB_zone.parquet');W_=P.pivot_table(index=['station','origin'],columns='lead',values='pred')
  W_.index=W_.index.set_levels([W_.index.levels[0].astype(str),W_.index.levels[1].astype(str)]);return [(W_.reindex(key).to_numpy(float)-Y)**2]
 acc=[]
 for s in SEEDS:
  for z_ in sorted(ROLE.rice_zone.unique()):
   z=np.load(V/f'e6/{model}_{z_}_{way}_y{y}_s{s}/outer_predictions.npz');k=pd.MultiIndex.from_arrays([z['station'].astype(str),z['origin'].astype(str)])
   i=key.get_indexer(k);g=i>=0;out[i[g]]=(z['prediction'][g]-z['target'][g])**2
  acc.append(out.copy())
 return acc
R=[];T=[];D=[]
for mdl in ([] if os.environ.get('SKIP_E6') else ('tlag','gru','mlp','cbm','hgb')):
 WS=('national','scratch','ft') if mdl!='hgb' else ('national','scratch');SS={w:run_se(mdl,w) for w in WS}
 okc=ok&np.all([np.isfinite(e) for w in WS for e in SS[w]],0);dd={}
 for w in WS:
  for k,sr in enumerate(('train','holdout')):
   Q=np.repeat(SUB[sr][:,None],7,1)&okc;dd[w,sr]=rmse_ci_seeds(Sx[Q],[e[Q] for e in SS[w]],seed=50+k)
 for w in WS[1:]:
  for sr in ('train','holdout'):
   d=dd[w,sr][3]-dd['national',sr][3];D.append(dict(model=NAME.get(mdl,mdl),diff=f'{w}-national',stations=sr,d=dd[w,sr][0]-dd['national',sr][0],lo=ci(d)[0],hi=ci(d)[1]))
 for way in WS:
  s_=SS[way];okw=ok&np.all([np.isfinite(e) for e in s_],0);draws={};pt={}
  for k,sr in enumerate(('train','holdout')):
   Q=np.repeat(SUB[sr][:,None],7,1)&okw;r,lo,hi,d=rmse_ci_seeds(Sx[Q],[e[Q] for e in s_],seed=20+k);draws[sr]=d;pt[sr]=r
   R.append(dict(model=NAME.get(mdl,mdl),way=way,stations=sr,zone='all',rmse=r,lo=lo,hi=hi))
  tl=(draws['holdout']/draws['train']-1)*100
  hq=np.repeat(SUB['holdout'][:,None],7,1)&okw;tq=np.repeat(SUB['train'][:,None],7,1)&okw
  T.append(dict(model=NAME.get(mdl,mdl),way=way,tl_pct=float((pt['holdout']/pt['train']-1)*100),lo=ci(tl)[0],hi=ci(tl)[1]))
  if mdl=='tlag':
   for z_ in sorted(ROLE.rice_zone.unique()):
    for k,sr in enumerate(('train','holdout')):
     Q=np.repeat((SUB[sr]&(zone==z_))[:,None],7,1)&okw;r,lo,hi,_=rmse_ci_seeds(Sx[Q],[e[Q] for e in s_],seed=30+k)
     R.append(dict(model=NAME.get(mdl,mdl),way=way,stations=sr,zone=z_,rmse=r,lo=lo,hi=hi))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_transfer.csv',index=False);pd.DataFrame(T).round(4).to_csv(OUT/'ci_transfer_loss.csv',index=False);pd.DataFrame(D).round(5).to_csv(OUT/'ci_transfer_diff.csv',index=False)

R=[]
for y in (2018,2019,2020):
 s_,o_,y_=keyset(y);k_=pd.MultiIndex.from_arrays([s_,o_]);P={NAME.get(m,m.upper()):[(deep(f'formal/{m}_y{y}_s{s}',k_,y_)-y_)**2 for s in SEEDS] for m in ('tlag','gru','cbm','mlp')}
 for t in ('HGB','PMT-cal','HS-cal'):P[t]=[(tree(y,t,k_)-y_)**2]
 Sy=np.repeat(s_[:,None],7,1)
 for g,v in P.items():m_=np.all([np.isfinite(e) for e in v],0)&np.isfinite(y_);r,lo,hi,_=rmse_ci_seeds(Sy[m_],[e[m_] for e in v],seed=40);R.append(dict(year=y,model=g,rmse=r,lo=lo,hi=hi))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_cross_year.csv',index=False)

HS=ROLE[ROLE.role=='holdout'].rice_zone;W7=json.loads((V/'e7/start.json').read_text())['start']
def e7src(z,s):return V/('formal/tlag_y2020_s%d'%s if W7=='national' else f'e6/tlag_{z}_{W7}_y2020_s{s}')
E7={};st7=None
for s in SEEDS:
 zs={}
 for z in sorted(HS.unique()):
  d=np.load(e7src(z,s)/'outer_predictions.npz');st=d['station'].astype(str)
  for h in HS.index[HS==z]:q=st==h;zs[h]=(d['origin'][q].astype(str),(d['prediction'][q]-d['target'][q]))
 order=sorted(zs);E7.setdefault(('zero-shot','-'),[]).append(np.concatenate([zs[h][1].ravel() for h in order])**2)
 if st7 is None:st7=np.concatenate([np.repeat(h,zs[h][1].size) for h in order])
 for arm in ('scratch','ft'):
  for tag in ('d90','d365','all'):
   P_=[]
   for h in order:
    d=np.load(V/f'e7/{arm}_{tag}_s{s}/{h}/outer_predictions.npz')
    if not np.array_equal(d['origin'].astype(str),zs[h][0]):raise SystemExit(f'E7 {arm}_{tag}_s{s}/{h}: keys differ')
    P_.append((d['prediction']-d['target']).ravel())
   E7.setdefault((arm,tag),[]).append(np.concatenate(P_)**2)
m7=np.all([np.isfinite(e) for v in E7.values() for e in v],0);z7=HS.reindex(st7).to_numpy();R=[];D=[];dr={}
for (arm,tag),v in E7.items():
 r,lo,hi,d=rmse_ci_seeds(st7[m7],[e[m7] for e in v],seed=60);dr[arm,tag]=(r,d);R.append(dict(arm=arm,data=tag,zone='all',rmse=r,lo=lo,hi=hi))
 for z in sorted(HS.unique()):
  q=m7&(z7==z);r,lo,hi,_=rmse_ci_seeds(st7[q],[e[q] for e in v],seed=61);R.append(dict(arm=arm,data=tag,zone=z,rmse=r,lo=lo,hi=hi))
for k,(r,d) in dr.items():
 if k[0]!='zero-shot':dd=d-dr['zero-shot','-'][1];D.append(dict(arm=k[0],data=k[1],d=r-dr['zero-shot','-'][0],lo=ci(dd)[0],hi=ci(dd)[1]))
pd.DataFrame(R).round(5).to_csv(OUT/'ci_e7.csv',index=False);pd.DataFrame(D).round(5).to_csv(OUT/'ci_e7_diff.csv',index=False)
print('written',sorted(p.name for p in OUT.glob('ci_*.csv')))
