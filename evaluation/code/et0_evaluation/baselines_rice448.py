"""Temperature-based and gradient-boosting baselines."""
import copy,json,sqlite3,sys,time
from pathlib import Path
import numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts/awm_repro'))
from compute_et0 import _ensure_refet
refet=_ensure_refet()
V=ROOT/'reports/rice448';Y=int(sys.argv[1]);OUT=V/f'baselines/y{Y}';OUT.mkdir(parents=True,exist_ok=True);t0=time.time()
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station')
L=json.loads((V/'lagged_shards/manifest.json').read_text())['lags']
d64=np.datetime64;END_TR=d64(f'{Y-2}-12-31');VA0,VA1=d64(f'{Y-1}-01-01'),d64(f'{Y-1}-12-31');TE0,TE1=d64(f'{Y}-01-01'),d64(f'{Y}-12-31')
def ra(lat,doy):
 phi=np.radians(lat);dr=1+0.033*np.cos(2*np.pi*doy/365);d=0.409*np.sin(2*np.pi*doy/365-1.39);ws=np.arccos(np.clip(-np.tan(phi)*np.tan(d),-1,1))
 return 24*60/np.pi*0.0820*dr*(ws*np.sin(phi)*np.sin(d)+np.cos(phi)*np.cos(d)*np.sin(ws))
eS=lambda t:0.6108*np.exp(17.27*t/(t+237.3))
def aT(ai):return np.select([ai<0.05,ai<0.20,ai<0.50,ai<0.65],[5.0,2.5,1.5,0.5],0.0)
def krs(ai,td,u2,rh):
 c=np.select([ai<0.20,ai<0.50,ai<1.00],[0,1,2],3);K=np.array([[.2169,-.0042,.0352,-.0011],[.3880,-.0095,.0224,-.0022],[.3958,-.0105,.0186,-.0021],[.5191,-.0104,.0188,-.0035]])[c]
 return K[...,0]+K[...,1]*td+K[...,2]*u2+K[...,3]*rh
conn=sqlite3.connect((ROOT/'data/db/rice_rl_data.db').as_uri()+'?mode=ro',uri=True);conn.execute('PRAGMA query_only=ON')
def clim(s):
 d=pd.read_sql_query("SELECT date,rain,t_mean,tmax,tmin,rh,wind10 FROM historical_weather_daily WHERE station_code=? AND date BETWEEN '1991-01-01' AND ?",conn,params=[s,f'{Y-2}-12-31'])
 if len(d)<3650:return None
 d['date']=pd.to_datetime(d.date);d['ym']=d.date.dt.to_period('M');d['m']=d.date.dt.month;d['t']=d.t_mean.fillna((d.tmax+d.tmin)/2)
 g=d.groupby('ym').agg(m=('m','first'),t=('t','mean'),nt=('t','count'),p=('rain','sum'),np_=('rain','count'),n=('date','count'))
 T=g[g.nt>=20].groupby('m').t.mean().reindex(range(1,13));P=g[g.np_>=25].assign(p=lambda x:x.p*x.n/x.np_).groupby('m').p.mean().reindex(range(1,13))
 if T.isna().any() or P.isna().any():return None
 I=((T.clip(lower=0)/5)**1.514).sum();a=6.75e-7*I**3-7.71e-5*I**2+1.7912e-2*I+0.492;cei=(16*(10*T.clip(lower=0)/I)**a).sum()
 v=d[(d.tmax>=d.tmin)&(d.rh>0)&(d.rh<=100)&(d.wind10>=0)]
 M=pd.DataFrame(dict(td=(v.tmax-v.tmin).groupby(v.m).mean(),u2=v.wind10.groupby(v.m).mean()*4.87/np.log(67.8*10-5.42),rh=v.rh.groupby(v.m).mean())).reindex(range(1,13))
 return dict(ai=float(P.sum()/cei),M=M) if not M.isna().any().any() else None
rows=[]
for p in sorted((V/'lagged_shards').glob('station_*.npz')):
 z=np.load(p);s=str(z['station'][0]);o=z['origin'].astype('datetime64[D]');tr_st=ROLE.role[s]=='train'
 tr=(o+6<=END_TR)&tr_st;va=(o>=VA0)&(o+6<=VA1)&tr_st;te=(o>=TE0)&(o+6<=TE1);keep=tr|va|te
 rows.append(dict(s=s,rz=ROLE.rice_zone[s],srole=ROLE.role[s],x=z['x'][keep],c=z['c'][keep],y=z['y'][keep],o=o[keep],role=np.where(tr[keep],'train',np.where(va[keep],'val','test')),C=clim(s)))
zM={}
for r in rows:
 if r['C'] is not None:zM.setdefault(r['rz'],[]).append((r['C']['ai'],r['C']['M'].values))
fb=0
for r in rows:
 if r['C'] is None:fb+=1;Lz=zM[r['rz']];r['C']=dict(ai=float(np.median([a for a,_ in Lz])),M=pd.DataFrame(np.median([m for _,m in Lz],0),index=range(1,13),columns=['td','u2','rh']))
def frame(k):
 F=[]
 for r in rows:
  x,c,o,C=r['x'][:,k],r['c'][:,k],r['o'],r['C'];dt=o+k;doy=(dt-dt.astype('datetime64[Y]')).astype(int)+1;mon=(dt.astype('datetime64[M]').astype(int)%12)+1
  lat,alt=float(x[0,6]),float(x[0,8]);hi,lo=np.maximum(x[:,0],x[:,1]).astype(float),np.minimum(x[:,0],x[:,1]).astype(float);Ra=ra(lat,doy);M=C['M'].loc[mon]
  rs=np.minimum(krs(C['ai'],M.td.values,M.u2.values,M.rh.values)*np.sqrt(hi-lo)*Ra,(0.75+2e-5*alt)*Ra)
  pmt=refet.Daily(tmin=lo,tmax=hi,ea=eS(lo-aT(C['ai'])),rs=rs,uz=np.maximum(M.u2.values,0.5),zw=2.0,elev=alt,lat=lat,input_units={'lat':'deg'},doy=doy,method='asce').eto()
  d=pd.DataFrame(dict(station=r['s'],rz=r['rz'],srole=r['srole'],origin=o.astype(str),role=r['role'],y=r['y'][:,k],tx=x[:,0],tn=x[:,1],dtr=x[:,2],rain=x[:,3],ss=x[:,4],sc=x[:,5],lat=x[:,6],lon=x[:,7],alt=x[:,8],w=c[:,0],v=c[:,1],zone=c[:,2],pmt=np.asarray(pmt,float)))
  d['hs']=0.0023*((d.tx+d.tn)/2+17.8)*np.sqrt(np.clip(d.tx-d.tn,0,None))*ra(lat,doy)*0.408
  for j in range(1,L+1):
   b=10+4*(j-1);av=x[:,b+3]>0
   d[f'tx{j}']=np.where(av,x[:,b],np.nan);d[f'tn{j}']=np.where(av,x[:,b+1],np.nan);d[f'r{j}']=np.where(av,x[:,b+2],np.nan);d[f'w{j}']=np.where(av,c[:,3+2*(j-1)],None);d[f'v{j}']=np.where(av,c[:,4+2*(j-1)],None)
  d['sprT']=x[:,10+4*L];d['sprt']=x[:,11+4*L];F.append(d)
 return pd.concat(F,ignore_index=True)
def calibrate(D,col,tr):
 g=D[tr].groupby('station').apply(lambda s:pd.Series(np.polyfit(s[col],s.y,1) if len(s)>=200 else [np.nan,np.nan],index=['b','a']))
 zp=D[tr].groupby('rz').apply(lambda s:pd.Series(np.polyfit(s[col],s.y,1),index=['b','a']))
 a=D.station.map(g.a);b=D.station.map(g.b);m=a.isna()|D.srole.ne('train')
 a[m]=D.rz[m].map(zp.a);b[m]=D.rz[m].map(zp.b);return a+b*D[col]
cats0=['w','v','zone'];base=['tx','tn','dtr','rain','ss','sc','lat','lon','alt']+cats0
lagc=[f'{v}{j}' for j in range(1,L+1) for v in ('tx','tn','r','w','v')]+['sprT','sprt'];lagcat=[f'{v}{j}' for j in range(1,L+1) for v in ('w','v')]
STEP,MAXIT,PAT=100,3000,300
grid=[(0.05,31),(0.05,63),(0.08,63),(0.08,127),(0.12,63),(0.12,127)];res=[];pred={};hp=[]
for k in range(7):
 D=frame(k);tr=D.role.eq('train');va=D.role.eq('val');te=D.role.eq('test')
 out={'HS-cal':calibrate(D,'hs',tr),'PMT':D.pmt,'PMT-cal':calibrate(D,'pmt',tr)}
 for c in cats0+lagcat:
  top=D.loc[tr,c].value_counts().index[:250];voc={s:i for i,s in enumerate(sorted(top))};D[c]=D[c].map(voc).astype(float)
 for name,f in [('HGB',base),('HGB+lag',base+lagc)]:
  best=None;Xt,yt,Xv,yv=D.loc[tr,f],D.loc[tr,'y'],D.loc[va,f],D.loc[va,'y'].values
  for lr,lv in grid:
   m=HGBR(learning_rate=lr,max_leaf_nodes=lv,categorical_features=[i for i,c in enumerate(f) if c in cats0+lagcat],early_stopping=False,warm_start=True,random_state=0);b=(np.inf,0,None)
   for n in range(STEP,MAXIT+1,STEP):
    m.set_params(max_iter=n).fit(Xt,yt);v=float(np.sqrt(np.mean((m.predict(Xv)-yv)**2)))
    if v<b[0]-1e-5:b=(v,n,copy.deepcopy(m))
    elif n-b[1]>=PAT:break
   if best is None or b[0]<best[0]:best=(b[0],lr,lv,b[2])
  out[name]=pd.Series(best[3].predict(D[f]),index=D.index);hp.append(dict(model=name,lead=k+1,val_rmse=best[0],lr=best[1],leaves=best[2],n_iter=int(best[3].n_iter_)))
 for name,pv in out.items():
  for sr in ('train','holdout'):
   q=te&D.srole.eq(sr);e=(pv-D.y)[q];res.append(dict(model=name,lead=k+1,stations=sr,n=int(q.sum()),rmse=float(np.sqrt(np.mean(e**2))),bias=float(e.mean())))
  pred.setdefault(name,[]).append(pd.DataFrame(dict(station=D.station[te],role=D.srole[te],origin=D.origin[te],lead=k+1,pred=pv[te].astype('float32'),y=D.y[te])))
 print(time.strftime('%H:%M'),'lead',k+1,{n:round(float(np.sqrt(np.mean(((pv-D.y)[te])**2))),3) for n,pv in out.items()},flush=True)
B=pd.DataFrame(res);B.to_csv(OUT/'by_lead.csv',index=False);pd.DataFrame(hp).to_csv(OUT/'hgb_params.csv',index=False)
for n,v in pred.items():pd.concat(v).to_parquet(OUT/f'pred_{n}.parquet',index=False)
S=B.assign(se=B.rmse**2*B.n).groupby(['model','stations']).apply(lambda g:float(np.sqrt(g.se.sum()/g.n.sum()))).unstack()
(OUT/'summary.json').write_text(json.dumps(dict(fold=Y,climatology_zone_fallback=fb,pooled_rmse=S.round(4).to_dict('index'),seconds=time.time()-t0),indent=1));print(S.round(4))
