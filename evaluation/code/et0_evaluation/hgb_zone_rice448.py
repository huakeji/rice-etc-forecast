"""Zone-specific histogram gradient boosting."""
import copy,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'reports/rice448';Y=int(sys.argv[1]);OUT=V/f'e6/hgb_zone/y{Y}';OUT.mkdir(parents=True,exist_ok=True);t0=time.time()
ROLE=pd.read_csv(V/'lists/station_roles.csv',dtype={'station':str}).set_index('station')
HP=pd.read_csv(V/f'baselines/y{Y}/hgb_params.csv').query("model=='HGB'").set_index('lead')
d64=np.datetime64;END_TR=d64(f'{Y-2}-12-31');VA0,VA1=d64(f'{Y-1}-01-01'),d64(f'{Y-1}-12-31');TE0,TE1=d64(f'{Y}-01-01'),d64(f'{Y}-12-31')
STEP,MAXIT,PAT=100,3000,300
rows=[]
for p in sorted((V/'lagged_shards').glob('station_*.npz')):
 z=np.load(p);s=str(z['station'][0]);o=z['origin'].astype('datetime64[D]');tr_st=ROLE.role[s]=='train'
 tr=(o+6<=END_TR)&tr_st;va=(o>=VA0)&(o+6<=VA1)&tr_st;te=(o>=TE0)&(o+6<=TE1);keep=tr|va|te
 rows.append(dict(s=s,rz=ROLE.rice_zone[s],srole=ROLE.role[s],x=z['x'][keep],c=z['c'][keep],y=z['y'][keep],o=o[keep],role=np.where(tr[keep],'train',np.where(va[keep],'val','test'))))
def frame(k):
 return pd.concat([pd.DataFrame(dict(station=r['s'],rz=r['rz'],srole=r['srole'],origin=r['o'].astype(str),role=r['role'],y=r['y'][:,k],tx=r['x'][:,k,0],tn=r['x'][:,k,1],dtr=r['x'][:,k,2],rain=r['x'][:,k,3],
  ss=r['x'][:,k,4],sc=r['x'][:,k,5],lat=r['x'][:,k,6],lon=r['x'][:,k,7],alt=r['x'][:,k,8],w=r['c'][:,k,0],v=r['c'][:,k,1],zone=r['c'][:,k,2])) for r in rows],ignore_index=True)
cats=['w','v','zone'];f=['tx','tn','dtr','rain','ss','sc','lat','lon','alt']+cats;res=[];pred=[]
for k in range(7):
 D=frame(k);lr,lv=float(HP.lr[k+1]),int(HP.leaves[k+1])
 for z in sorted(D.rz.unique()):
  Z=D[D.rz==z].copy();tr=Z.role.eq('train');va=Z.role.eq('val');te=Z.role.eq('test')
  for col in cats:
   top=Z.loc[tr,col].value_counts().index[:250];voc={s:i for i,s in enumerate(sorted(top))};Z[col]=Z[col].map(voc).astype(float)
  m=HGBR(learning_rate=lr,max_leaf_nodes=lv,categorical_features=[i for i,c in enumerate(f) if c in cats],early_stopping=False,warm_start=True,random_state=0);b=(np.inf,0,None)
  Xt,yt,Xv,yv=Z.loc[tr,f],Z.loc[tr,'y'],Z.loc[va,f],Z.loc[va,'y'].values
  for n in range(STEP,MAXIT+1,STEP):
   m.set_params(max_iter=n).fit(Xt,yt);v=float(np.sqrt(np.mean((m.predict(Xv)-yv)**2)))
   if v<b[0]-1e-5:b=(v,n,copy.deepcopy(m))
   elif n-b[1]>=PAT:break
  pv=b[2].predict(Z.loc[te,f]);e=pv-Z.loc[te,'y'].values;sr=Z.srole[te].values
  for r_ in ('train','holdout'):
   q=sr==r_;res.append(dict(zone=z,lead=k+1,stations=r_,n=int(q.sum()),rmse=float(np.sqrt(np.mean(e[q]**2))),bias=float(e[q].mean()),val_rmse=b[0],n_iter=b[1]))
  pred.append(pd.DataFrame(dict(station=Z.station[te].values,role=sr,zone=z,origin=Z.origin[te].values,lead=k+1,pred=pv.astype('float32'),y=Z.y[te].values)))
 print(time.strftime('%H:%M'),'lead',k+1,{r['zone']+r['stations'][0]:round(r['rmse'],3) for r in res if r['lead']==k+1},flush=True)
B=pd.DataFrame(res);B.to_csv(OUT/'by_zone_lead.csv',index=False);P=pd.concat(pred,ignore_index=True);P.to_parquet(OUT/'pred_HGB_zone.parquet',index=False)
S=P.assign(se=(P.pred-P.y)**2).groupby(['zone','role']).se.mean().pow(0.5).unstack()
(OUT/'summary.json').write_text(json.dumps(dict(fold=Y,rule='zone training stations, national HGB lr/leaves per lead, early stopping on Y-1',rmse_by_zone=S.round(4).to_dict('index'),seconds=time.time()-t0),indent=1));print(S.round(4))
