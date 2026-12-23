"""Penman-Monteith temperature baseline (FAO-56 Rev. 1)."""
import json,sqlite3,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from compute_et0 import _ensure_refet
refet=_ensure_refet()
R=ROOT/'reports/awm_repro_20261015';OUT=R/'writing_materials/15_baselines';AUX=R/'writing_materials/15b_pmt_rev1';AUX.mkdir(parents=True,exist_ok=True)
def ra(lat,doy):
 phi=np.radians(lat);dr=1+0.033*np.cos(2*np.pi*doy/365);d=0.409*np.sin(2*np.pi*doy/365-1.39);ws=np.arccos(np.clip(-np.tan(phi)*np.tan(d),-1,1))
 return 24*60/np.pi*0.0820*dr*(ws*np.sin(phi)*np.sin(d)+np.cos(phi)*np.cos(d)*np.sin(ws))
eS=lambda t:0.6108*np.exp(17.27*t/(t+237.3))
def aT(ai):return np.select([ai<0.05,ai<0.20,ai<0.50,ai<0.65],[5.0,2.5,1.5,0.5],0.0)
def krs(ai,td,u2,rh):
 c=np.select([ai<0.20,ai<0.50,ai<1.00],[0,1,2],3);K=np.array([[.2169,-.0042,.0352,-.0011],[.3880,-.0095,.0224,-.0022],[.3958,-.0105,.0186,-.0021],[.5191,-.0104,.0188,-.0035]])[c]
 return K[...,0]+K[...,1]*td+K[...,2]*u2+K[...,3]*rh
conn=sqlite3.connect((ROOT/'data/db/rice_rl_data.db').as_uri()+'?mode=ro',uri=True)
def clim(s):
 d=pd.read_sql_query("SELECT date,rain,t_mean,tmax,tmin,rh,wind10 FROM historical_weather_daily WHERE station_code=? AND date BETWEEN '1991-01-01' AND '2018-12-31'",conn,params=[s])
 if len(d)<3650:return None
 d['date']=pd.to_datetime(d.date);d['ym']=d.date.dt.to_period('M');d['m']=d.date.dt.month;d['t']=d.t_mean.fillna((d.tmax+d.tmin)/2)
 g=d.groupby('ym').agg(m=('m','first'),t=('t','mean'),nt=('t','count'),p=('rain','sum'),np_=('rain','count'),n=('date','count'))
 T=g[g.nt>=20].groupby('m').t.mean().reindex(range(1,13));P=g[g.np_>=25].assign(p=lambda x:x.p*x.n/x.np_).groupby('m').p.mean().reindex(range(1,13))
 if T.isna().any() or P.isna().any():return None
 I=((T.clip(lower=0)/5)**1.514).sum();a=6.75e-7*I**3-7.71e-5*I**2+1.7912e-2*I+0.492;cei=(16*(10*T.clip(lower=0)/I)**a).sum()
 v=d[(d.tmax>=d.tmin)&(d.rh>0)&(d.rh<=100)&(d.wind10>=0)]
 M=v.groupby('m').agg(td=('tmax',lambda x:0),u2=('wind10','mean'),rh=('rh','mean')).reindex(range(1,13))
 M['td']=(v.tmax-v.tmin).groupby(v.m).mean().reindex(range(1,13));M['u2']=M.u2*4.87/np.log(67.8*10-5.42)
 return dict(ai=float(P.sum()/cei),P=float(P.sum()),cei=float(cei),M=M) if not M.isna().any().any() else None
rows=[];info=[];fb=0
for p in sorted((R/'lagged_shards').glob('station_*.npz')):
 z=np.load(p);o=z['origin'].astype('datetime64[D]');keep=(o+6<=np.datetime64('2018-12-31'))|((o>=np.datetime64('2019-01-01'))&(o+6<=np.datetime64('2019-12-31')))|((o>=np.datetime64('2020-01-01'))&(o+6<=np.datetime64('2020-12-31')))
 x=z['x'][keep];y=z['y'][keep];o=o[keep];s=str(z['station'][0]);zone=str(z['c'][0,0,2]);role=np.where(o+6<=np.datetime64('2018-12-31'),'train',np.where(o<np.datetime64('2020-01-01'),'val','test'))
 C=clim(s);info.append(dict(station=s,zone=zone,lat=float(x[0,0,6]),alt=float(x[0,0,8]),**({k:C[k] for k in ('ai','P','cei')} if C else {})))
 rows.append(dict(s=s,zone=zone,x=x,y=y,o=o,role=role,C=C))
I=pd.DataFrame(info);zM={}
for r in rows:
 if r['C'] is None:continue
 zM.setdefault(r['zone'],[]).append((r['C']['ai'],r['C']['M'].values))
for r in rows:
 if r['C'] is None:
  fb+=1;L=zM[r['zone']];r['C']=dict(ai=float(np.median([a for a,_ in L])),M=pd.DataFrame(np.median([m for _,m in L],0),index=range(1,13),columns=['td','u2','rh']))
F=[]
for r in rows:
 x,C=r['x'],r['C'];lat=float(x[0,0,6]);alt=float(x[0,0,8])
 for k in range(7):
  dt=r['o']+k;doy=(dt-dt.astype('datetime64[Y]')).astype(int)+1;mon=(dt.astype('datetime64[M]').astype(int)%12)+1
  tx,tn=x[:,k,0].astype(float),x[:,k,1].astype(float);hi,lo=np.maximum(tx,tn),np.minimum(tx,tn);M=C['M'].loc[mon]
  Ra=ra(lat,doy);rso=(0.75+2e-5*alt)*Ra;kr=krs(C['ai'],M.td.values,M.u2.values,M.rh.values)
  rs=np.minimum(kr*np.sqrt(hi-lo)*Ra,rso);ea=eS(lo-aT(C['ai']));u2=np.maximum(M.u2.values,0.5)
  kw=dict(tmin=lo,tmax=hi,ea=ea,rs=rs,zw=2.0,elev=alt,lat=lat,input_units={'lat':'deg'},doy=doy,method='asce')
  F.append(pd.DataFrame(dict(station=r['s'],origin=r['o'].astype(str),lead=k+1,role=r['role'],y=r['y'][:,k],pmt=refet.Daily(uz=u2,**kw).eto(),pmt2=refet.Daily(uz=np.full_like(u2,2.0),**kw).eto(),kRs=kr)))
D=pd.concat(F,ignore_index=True);tr=D.role=='train';te=D.role=='test'
g=D[tr].groupby(['station','lead']).apply(lambda s:pd.Series(np.polyfit(s.pmt,s.y,1) if len(s)>=200 else [np.nan,np.nan],index=['b','a']))
pool=D[tr].groupby('lead').apply(lambda s:pd.Series(np.polyfit(s.pmt,s.y,1),index=['b','a']))
k=pd.MultiIndex.from_frame(D[['station','lead']]);a=g.a.reindex(k).values;b=g.b.reindex(k).values;nb=np.isnan(a)
a[nb]=pool.a.reindex(D.lead[nb]).values;b[nb]=pool.b.reindex(D.lead[nb]).values;D['pmt_cal']=a+b*D.pmt
res=dict(stations=len(rows),climatology_zone_fallback=fb,ai_class_counts=I.ai.pipe(lambda s:pd.cut(s,[-1,.05,.2,.5,.65,1,99]).value_counts().sort_index().astype(int).to_dict()) if 'ai' in I else {},
 kRs_test_quantiles=D.kRs[te].quantile([.05,.5,.95]).round(3).tolist(),stations_recal_pooled=int(nb.reshape(-1).sum()>0))
for n,c in [('PMT','pmt'),('PMT-u2def','pmt2'),('PMT-cal','pmt_cal')]:
 e=(D[c]-D.y)[te];res[n]=dict(test_rmse=float(np.sqrt((e**2).mean())),test_bias=float(e.mean()),by_lead=[float(np.sqrt(((D[c]-D.y)[te&(D.lead==l)]**2).mean())) for l in range(1,8)])
 D.loc[te,['station','origin','lead']].assign(pred=D.loc[te,c].values,y=D.loc[te,'y'].values).to_parquet(OUT/f'pred_{n}.parquet',index=False)
res['ai_class_counts']={str(k):v for k,v in res['ai_class_counts'].items()};I.to_csv(AUX/'station_aridity.csv',index=False)
(AUX/'pmt_summary.json').write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1))
