"""Observed-input diagnostic with histogram gradient boosting."""
import copy,itertools,json,math,sqlite3,time
from pathlib import Path
import numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';OUT=V/'e5_info';OUT.mkdir(exist_ok=True);t0=time.time()
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station')
HP=pd.read_csv(V/'baselines/y2020/hgb_params.csv').query("model=='HGB'").set_index('lead')
d64=np.datetime64;END_TR=d64('2018-12-31');VA0,VA1=d64('2019-01-01'),d64('2019-12-31');TE0,TE1=d64('2020-01-01'),d64('2020-12-31')
STEP,MAXIT,PAT=100,3000,300
conn=sqlite3.connect((ROOT/'data/db/rice_rl_data.db').as_uri()+'?mode=ro',uri=True);conn.execute('PRAGMA query_only=ON')
rows=[]
for p in sorted((V/'lagged_shards').glob('station_*.npz')):
 z=np.load(p);s=str(z['station'][0]);o=z['origin'].astype('datetime64[D]');tr_st=ROLE.role[s]=='train'
 tr=(o+6<=END_TR)&tr_st;va=(o>=VA0)&(o+6<=VA1)&tr_st;te=(o>=TE0)&(o+6<=TE1);keep=tr|va|te
 ob=pd.read_sql_query("SELECT date,tmax,tmin,rh,wind10,sunshine_hours FROM historical_weather_daily WHERE station_code=? AND date>='2015-01-01'",conn,params=[s])
 ob['date']=pd.to_datetime(ob.date);ob=ob.drop_duplicates('date').set_index('date')
 rows.append(dict(s=s,srole=ROLE.role[s],x=z['x'][keep],c=z['c'][keep],y=z['y'][keep],o=o[keep],role=np.where(tr[keep],'train',np.where(va[keep],'val','test')),ob=ob))
def frame(k):
 F=[]
 for r in rows:
  x,c,o=r['x'][:,k],r['c'][:,k],r['o'];ob=r['ob'].reindex(pd.to_datetime(o+k))
  d=pd.DataFrame(dict(station=r['s'],srole=r['srole'],origin=o.astype(str),role=r['role'],y=r['y'][:,k],tx=x[:,0],tn=x[:,1],dtr=x[:,2],rain=x[:,3],ss=x[:,4],sc=x[:,5],lat=x[:,6],lon=x[:,7],alt=x[:,8],w=c[:,0],v=c[:,1],zone=c[:,2],
   tmax_o=ob.tmax.to_numpy(),tmin_o=ob.tmin.to_numpy(),sun_o=ob.sunshine_hours.to_numpy(),rh_o=ob.rh.to_numpy(),wind_o=ob.wind10.to_numpy()))
  F.append(d)
 D=pd.concat(F,ignore_index=True)
 for col in ('tmax_o','tmin_o'):D.loc[~D[col].between(-50,50),col]=np.nan
 D.loc[~D.rh_o.between(0,100),'rh_o']=np.nan;D.loc[~D.sun_o.between(0,24),'sun_o']=np.nan;D.loc[D.wind_o<0,'wind_o']=np.nan
 return D
cats=['w','v','zone'];base=['tx','tn','dtr','rain','ss','sc','lat','lon','alt']+cats
G={'T':['tmax_o','tmin_o'],'S':['sun_o'],'H':['rh_o'],'W':['wind_o']}
subsets=[''.join(c) or '0' for r in range(5) for c in itertools.combinations('TSHW',r)]
res=[];E=[]
for k in range(7):
 D=frame(k);tr=D.role.eq('train');va=D.role.eq('val');te=D.role.eq('test');lr,lv=float(HP.lr[k+1]),int(HP.leaves[k+1])
 for col in cats:
  top=D.loc[tr,col].value_counts().index[:250];voc={s:i for i,s in enumerate(sorted(top))};D[col]=D[col].map(voc).astype(float)
 e={'station':D.station[te].values,'srole':D.srole[te].values,'origin':D.origin[te].values,'lead':k+1}
 for key in subsets:
  f=base+[v for g in key if g!='0' for v in G[g]];Xt,yt,Xv,yv=D.loc[tr,f],D.loc[tr,'y'],D.loc[va,f],D.loc[va,'y'].values
  m=HGBR(learning_rate=lr,max_leaf_nodes=lv,categorical_features=[i for i,c in enumerate(f) if c in cats],early_stopping=False,warm_start=True,random_state=0);b=(np.inf,0,None)
  for n in range(STEP,MAXIT+1,STEP):
   m.set_params(max_iter=n).fit(Xt,yt);v=float(np.sqrt(np.mean((m.predict(Xv)-yv)**2)))
   if v<b[0]-1e-5:b=(v,n,copy.deepcopy(m))
   elif n-b[1]>=PAT:break
  err=b[2].predict(D.loc[te,f])-D.loc[te,'y'].values;e[key]=(err**2).astype('float32')
  for sr in ('train','holdout','all'):
   q=np.ones(len(err),bool) if sr=='all' else (e['srole']==sr)
   res.append(dict(subset=key,lead=k+1,stations=sr,n=int(q.sum()),rmse=float(np.sqrt(np.mean(err[q]**2))),val_rmse=b[0],n_iter=b[1]))
 E.append(pd.DataFrame(e));print(time.strftime('%H:%M'),'lead',k+1,{s:round(r['rmse'],3) for r in res[-48:] if r['stations']=='all' for s in [r['subset']] if s in ('0','T','TS','TSH','TSHW')},flush=True)
E=pd.concat(E,ignore_index=True);E.to_parquet(OUT/'sq_errors.parquet',index=False);R=pd.DataFrame(res);R.to_csv(OUT/'subsets_by_lead.csv',index=False)
def shares(S,w):
 v={k:float((S[k]*w).sum()/w.sum()) for k in subsets};tot=v['0']-v['TSHW'];out={}
 for g in 'TSHW':
  others=[x for x in 'TSHW' if x!=g];phi=0.
  for r in range(4):
   for c in itertools.combinations(others,r):
    a=''.join(x for x in 'TSHW' if x in c) or '0';b=''.join(x for x in 'TSHW' if x in c or x==g)
    phi+=math.factorial(r)*math.factorial(3-r)/24*(v[a]-v[b])
  out[g]=phi/tot
 return out,v
T=[];L=[];rng=np.random.default_rng(0)
for sr in ('all','train','holdout'):
 Q=E if sr=='all' else E[E.srole==sr];S={k:Q[k].values.astype(float) for k in subsets};sh,v=shares(S,np.ones(len(Q)))
 codes,uniq=pd.factorize(Q.station);bs=[]
 for _ in range(1000):
  cnt=np.bincount(rng.integers(len(uniq),size=len(uniq)),minlength=len(uniq));bs.append(shares(S,cnt[codes].astype(float))[0])
 B=pd.DataFrame(bs);T+=[dict(stations=sr,group=g,share=sh[g],lo95=np.percentile(B[g],2.5),hi95=np.percentile(B[g],97.5)) for g in 'TSHW']
 L+=[dict(stations=sr,level=n,rmse=float(np.sqrt(v[k]))) for n,k in (('P','0'),('P+T','T'),('P+TS','TS'),('P+TSH','TSH'),('P+TSHW','TSHW'))]
pd.DataFrame(T).to_csv(OUT/'shapley_shares.csv',index=False);pd.DataFrame(L).to_csv(OUT/'ladder.csv',index=False)
(OUT/'summary.json').write_text(json.dumps(dict(fold=2020,hgb_params='baselines/y2020/hgb_params.csv (HGB)',early_stopping='2019 validation year, training stations',
 ladder=pd.DataFrame(L).round(4).to_dict('records'),shares=pd.DataFrame(T).round(4).to_dict('records'),seconds=time.time()-t0),indent=1))
print(pd.DataFrame(L).round(4).to_string(index=False));print(pd.DataFrame(T).round(3).to_string(index=False))
