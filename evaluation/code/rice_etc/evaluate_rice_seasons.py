"""Rice-season ETc evaluation for early, middle and late rice."""
from pathlib import Path
import hashlib
import json
import time
import resource
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parents[1]
V=ROOT/'reports/rice448'
OUT=BASE/'evaluation'
TAU=np.array([.05,.1,.25,.5,.75,.9,.95])
LEVELS={50:(2,4),80:(1,5),90:(0,6)}
ROLES=('all','train','holdout')
CURRENT=['Transformer','GRU','MLP','CBM','HGB','PMT-cal','HS-cal']
LAG=['Transformer+lag','GRU+lag','MLP+lag','CBM+lag','HGB+lag']
B=2000


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(x) for x in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.bool_,)):return bool(value)
    if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
    return value


def dump(path,value):
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False))


def metrics(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    assert len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all()
    e=p-y; mse=np.mean(e*e); sy=y.std();sp=p.std()
    r=float(np.mean((p-p.mean())*(y-y.mean()))/(sp*sy)) if sp>0 and sy>0 else np.nan
    return {'rmse':float(np.sqrt(mse)),'mae':float(np.mean(np.abs(e))),'bias':float(e.mean()),
            'ref_mean':float(y.mean()),'relative_rmse':float(np.sqrt(mse)/y.mean()),
            'r':r,'r2':r*r,'nse':float(1-mse/(sy*sy)) if sy>0 else np.nan,
            'kge':float(1-np.sqrt((r-1)**2+(sp/sy-1)**2+(p.mean()/y.mean()-1)**2)) if sy>0 else np.nan}


def qs7(y,q):
    e=np.asarray(y)[:,None]-q
    return 2*np.maximum(TAU*e,(TAU-1)*e).mean(axis=1)


def draw_blocks(block,seed=0):
    u,inv=np.unique(block,return_inverse=True)
    n=len(u);assert n>0
    return u,inv,np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=B)


def ci(values):
    v=np.asarray(values);v=v[np.isfinite(v)]
    return {'lo95':float(np.quantile(v,.025)) if len(v) else np.nan,
            'hi95':float(np.quantile(v,.975)) if len(v) else np.nan,'valid_bootstraps':len(v)}


def groups(d,extended=False):
    for role in ROLES:
        r=np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role
        yield {'role':role,'group':'overall','key':'all'},r
        for col in ('lead','rice_type','rice_zone'):
            if col not in d:continue
            for value in sorted(d[col].unique()):
                m=r & (d[col].to_numpy()==value)
                if m.any():yield {'role':role,'group':col,'key':str(value)},m
        if extended and 'lead' in d:
            for typ in sorted(d.rice_type.unique()):
                for lead in range(1,8):
                    m=r & (d.rice_type.to_numpy()==typ) & (d.lead.to_numpy()==lead)
                    if m.any():yield {'role':role,'group':'rice_type_lead','key':f'{typ}|{lead}'},m


def identity(d,m):
    return {'n':int(m.sum()),'stations':d.loc[m,'station'].nunique(),
            'station_types':len(d.loc[m,['station','rice_type']].drop_duplicates())}


def complete_windows(d,y,p):
    assert not d.duplicated(['station','rice_type','origin','lead']).any()
    z=d[['station','rice_type','origin','role','rice_zone','block','lead']].copy()
    z['y']=y;z['p']=p
    w=z.groupby(['station','rice_type','origin'],sort=False).agg(
        n=('lead','size'),lead_min=('lead','min'),lead_max=('lead','max'),
        y=('y','sum'),p=('p','sum'),role=('role','first'),rice_zone=('rice_zone','first'),block=('block','first')).reset_index()
    return w[(w.n==7)&(w.lead_min==1)&(w.lead_max==7)].copy()


class Inputs:
    def __init__(self):
        self.manifest={};self.alignment=[]
        self.source(BASE/'evaluation_protocol.md','evaluation protocol')
        rolespath=self.source(V/'lists/station_roles.csv','station roles')
        self.roles=pd.read_csv(rolespath,dtype={'station':str}).set_index('station')
        self.geo=pd.read_csv(self.source(BASE/'prepared_kc/station_metadata.csv','本站元数据'),dtype={'station':str}).set_index('station')
        self.kc=pd.read_csv(self.source(BASE/'prepared_kc/kc_station_type_month.csv','展开站点稻型Kc'),dtype={'station':str})
        assert len(self.roles)==448 and self.roles.index.is_unique
        p=self.source(V/'formal/tlag_y2020_s0/outer_predictions.npz','canonical预测键及标签')
        with np.load(p,allow_pickle=False) as z:
            self.st=z['station'].astype(str);self.orig=z['origin'].astype(str);self.y=z['target'].copy()
        self.keys=pd.MultiIndex.from_arrays([self.st,self.orig]);assert self.keys.is_unique
        self.n=len(self.st);assert self.y.shape==(self.n,7) and np.isfinite(self.y).all()
        assert set(self.st)==set(self.roles.index)
        self.role=self.roles.role.reindex(self.st).to_numpy();self.zone=self.roles.rice_zone.reindex(self.st).to_numpy()
        self.dates=self.orig.astype('datetime64[D]')[:,None]+np.arange(7).astype('timedelta64[D]')
        self.month=pd.DatetimeIndex(self.dates.ravel()).month.to_numpy().reshape(self.n,7)
        self.doy=pd.DatetimeIndex(self.dates.ravel()).dayofyear.to_numpy().reshape(self.n,7)
        self.inyear=pd.DatetimeIndex(self.dates.ravel()).year.to_numpy().reshape(self.n,7)==2020
        self.blocks={s:f'{int(np.floor(r.lat/2))}_{int(np.floor(r.lon/2))}' for s,r in self.geo.iterrows()}
        self.point={};self.quant=None

    def source(self,path,purpose,hash_file=True):
        path=Path(path);assert path.exists(),f'缺输入：{path}'
        key=str(path)
        if key not in self.manifest:
            st=path.stat();self.manifest[key]={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'purpose':purpose}
            if hash_file:self.manifest[key]['sha256']=sha(path)
        return path

    def load_deep(self,paths,label):
        pred=np.full((self.n,7),np.nan,dtype=np.float32);filled=np.zeros(self.n,bool)
        target_max=0.;rows=0
        for zone,path in paths:
            self.source(path,label)
            with np.load(path,allow_pickle=False) as z:
                k=pd.MultiIndex.from_arrays([z['station'].astype(str),z['origin'].astype(str)])
                assert k.is_unique and z['prediction'].shape==(len(k),7)
                ix=self.keys.get_indexer(k)
                assert (ix>=0).all() and not filled[ix].any(),label
                if zone is not None:assert np.all(self.zone[ix]==zone),label
                delta=float(np.max(np.abs(z['target'].astype(float)-self.y[ix].astype(float))))
                assert delta<=1e-6,label
                assert np.isfinite(z['prediction']).all(),label
                target_max=max(target_max,delta);rows+=len(k);pred[ix]=z['prediction'];filled[ix]=True
        assert filled.all() and rows==self.n and np.isfinite(pred).all(),label
        self.alignment.append({'run':label,'issue_keys':rows,'missing':0,'duplicates':0,'extra':0,'max_target_difference':target_max})
        return pred

    def load_tree(self,path,label):
        d=pd.read_parquet(self.source(path,label),columns=['station','origin','lead','pred','y'])
        d.station=d.station.astype(str);d.origin=pd.to_datetime(d.origin).dt.strftime('%Y-%m-%d')
        assert not d.duplicated(['station','origin','lead']).any() and len(d)==self.n*7
        ix=self.keys.get_indexer(pd.MultiIndex.from_arrays([d.station,d.origin]));ld=d.lead.to_numpy(int)-1
        assert (ix>=0).all() and ((ld>=0)&(ld<7)).all()
        delta=float(np.max(np.abs(d.y.to_numpy(float)-self.y[ix,ld].astype(float))))
        assert delta<=1e-6 and np.isfinite(d.pred).all(),label
        p=np.full((self.n,7),np.nan);p[ix,ld]=d.pred.to_numpy(float);assert np.isfinite(p).all()
        self.alignment.append({'run':label,'daily_keys':len(d),'missing':0,'duplicates':0,'extra':0,'max_target_difference':delta})
        return p

    def load_models(self):
        files={'Transformer+lag':'formal/tlag_y2020_s{}','Transformer':'e3/tlag_cur_y2020_s{}',
               **{m.upper():f'formal/{m}_y2020_s{{}}' for m in ['gru','cbm','mlp']},
               **{m.upper()+'+lag':f'e3/{m}_lag_y2020_s{{}}' for m in ['gru','cbm','mlp']}}
        for model,pattern in files.items():
            self.point[model]=np.stack([self.load_deep([(None,V/pattern.format(seed)/'outer_predictions.npz')],f'{model}|{seed}') for seed in range(3)])
        for model in ['HGB','HGB+lag','PMT-cal','HS-cal']:
            self.point[model]=self.load_tree(V/f'baselines/y2020/pred_{model}.parquet',model)[None]
        assert set(self.point)==set(CURRENT+LAG)
        qseeds=[]
        for seed in range(3):
            path=self.source(V/f'e4/tlag_q_y2020_s{seed}/outer_predictions.npz',f'概率seed{seed}')
            with np.load(path,allow_pickle=False) as z:
                k=pd.MultiIndex.from_arrays([z['station'].astype(str),z['origin'].astype(str)])
                assert k.is_unique and len(k)==self.n
                ix=k.get_indexer(self.keys);assert (ix>=0).all()
                assert np.array_equal(z['target'][ix],self.y) and np.array_equal(z['q'],TAU)
                q=z['quantiles'][ix];assert q.shape==(self.n,7,7) and np.isfinite(q).all()
                qseeds.append(np.sort(q,axis=-1))
                self.alignment.append({'run':f'quantile|{seed}','issue_keys':len(k),'missing':0,'max_target_difference':0})
        self.quant=np.mean(np.stack(qseeds),axis=0,dtype=np.float32)
        self.ensemble=np.mean(self.point['Transformer+lag'],axis=0,dtype=np.float32)
        decision=json.loads(self.source(V/'e4/decision.json','interval calibration rule').read_text())
        assert decision['conformal'] is False and decision['final']=='tlag_mse' and not (V/'e4/conformal.json').exists()
        self.high_et0=pd.DataFrame(self.y.astype(float)).groupby(self.st).transform(lambda g:g.quantile(.9)).to_numpy()

    def references(self):
        self.clim=np.full((self.n,7),np.nan);self.pers=np.full((self.n,7),np.nan)
        coords=[]
        for station in np.unique(self.st):
            path=self.source(V/f'lagged_shards/station_{station}.npz','既有派生ET0标签与坐标',hash_file=False)
            with np.load(path,allow_pickle=False) as z:
                dates=z['origin'].astype('datetime64[D]')[:,None]+np.arange(7).astype('timedelta64[D]')
                labs=z['y'].ravel().copy()
                frame=pd.DataFrame({'date':dates.ravel(),'y':labs})
                grouped=frame.groupby('date').y
                assert float((grouped.max()-grouped.min()).max())<=1e-6
                label=grouped.first()
                lat,lon=z['x'][0,0,6:8]
                block=f'{int(np.floor(float(lat)/2))}_{int(np.floor(float(lon)/2))}'
                assert block==self.blocks[station],f'块坐标不一致：{station}'
                self.manifest[str(path)]['derived_origin_y_sha256']=hashlib.sha256(np.ascontiguousarray(dates).tobytes()+np.ascontiguousarray(labs).tobytes()).hexdigest()
                coords.append({'station':station,'block_match':True})
            hist=label[(label.index>=np.datetime64('2015-03-01'))&(label.index<=np.datetime64('2018-12-31'))]
            doy=pd.DatetimeIndex(hist.index).dayofyear.to_numpy()
            climate=np.array([hist.to_numpy()[np.minimum(np.abs(doy-k),366-np.abs(doy-k))<=15].mean() for k in range(1,367)])
            use=self.st==station
            self.clim[use]=climate[self.doy[use]-1]
            self.pers[use]=label.reindex(pd.DatetimeIndex(self.orig[use].astype('datetime64[D]')-1)).to_numpy()[:,None]
        assert np.isfinite(self.clim).all()
        dump(OUT/'audit/reference_full_year_values.json',{
            'note':'保留原基线算法及有限值；全年冬季派生ET0可为负，不额外截断',
            'climatology_negative_values':int((self.clim<0).sum()),
            'persistence_negative_values':int((self.pers<0).sum()),
            'persistence_missing_values':int((~np.isfinite(self.pers)).sum())})
        old=pd.read_csv(self.source(V/'writing/skill_by_lead.csv','full-year ET0 skill reference'))
        rows=[];valid=np.isfinite(self.clim)&np.isfinite(self.pers)
        for model,oldname in [('Transformer+lag','Transformer+lag'),('GRU','GRU'),('HGB','HGB'),('PMT-cal','PMT-cal')]:
            se=np.mean((self.point[model].astype(float)-self.y.astype(float))**2,axis=0)
            for role in ['train','holdout']:
                for ld in range(7):
                    mask=(self.role==role)&valid[:,ld]
                    refrow=old[(old.model==oldname)&(old.stations==role)&(old.lead==ld+1)].iloc[0]
                    for ref,base,col in [('climatology',self.clim,'ss_clim'),('persistence',self.pers,'ss_pers')]:
                        value=1-se[mask,ld].mean()/np.mean((base[mask,ld]-self.y[mask,ld])**2)
                        rows.append({'model':model,'role':role,'lead':ld+1,'reference':ref,'actual':value,'old':float(refrow[col]),'difference':value-float(refrow[col])})
        checks=pd.DataFrame(rows);assert checks.difference.abs().max()<6e-6
        checks.to_csv(OUT/'audit/baseline_check.csv',index=False)
        dump(OUT/'audit/block_coordinate_check.json',{'stations':len(coords),'all_blocks_match':True})

    def calendar(self,name,full=False):
        c=pd.read_csv(self.source(BASE/f'calendars/{name}/station_type_calendar.csv',name),dtype={'station':str})
        assert not c.duplicated(['station','rice_type']).any()
        use=c.detected & c.region_type_available & (c.supported_days>0)
        if full:use &= c.supported_full_season
        rows=[];lookup={k:g.set_index('month') for k,g in self.kc.groupby(['station','rice_type'])}
        for r in c[use].itertuples(index=False):
            ix=np.flatnonzero(self.st==r.station);k=lookup[(r.station,r.rice_type)]
            coef=k.Kc.reindex(self.month[ix].ravel()).to_numpy().reshape(len(ix),7)
            support=k.month_supported.reindex(self.month[ix].ravel()).to_numpy().reshape(len(ix),7)
            mask=self.inyear[ix] & (self.doy[ix]>=r.transplanting_doy)&(self.doy[ix]<=r.maturity_doy)&support.astype(bool)
            a,b=np.where(mask);indices=ix[a]
            rows.append(pd.DataFrame({'station':r.station,'rice_type':r.rice_type,'origin':self.orig[indices],
                'lead':b+1,'canonical_row':indices,'Kc':coef[a,b],'target':self.dates[indices,b],
                'role':self.role[indices],'rice_zone':self.zone[indices],'block':self.blocks[r.station]}))
        d=pd.concat(rows,ignore_index=True).sort_values(['station','rice_type','origin','lead']).reset_index(drop=True)
        assert not d.duplicated(['station','rice_type','origin','lead']).any()
        assert np.isfinite(d.Kc).all() and (d.Kc>0).all()
        assert (pd.to_datetime(d.target)==pd.to_datetime(d.origin)+pd.to_timedelta(d.lead-1,unit='D')).all()
        return d


def product_arrays(inp,d):
    ix=d.canonical_row.to_numpy(int);ld=d.lead.to_numpy(int)-1;k=d.Kc.to_numpy(float)
    y=inp.y[ix,ld].astype(float)*k;p=np.maximum(inp.ensemble[ix,ld],0).astype(float)*k
    q=np.maximum(inp.quant[ix,ld],0).astype(float)*k[:,None]
    assert np.isfinite(y).all() and np.isfinite(p).all() and np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
    return y,p,q


def reproduce_old(inp):
    path=inp.source(V/'e9_etc/etc_samples.parquet','single-season product samples')
    old=pd.read_parquet(path);old.station=old.station.astype(str);old.origin=old.origin.astype(str)
    assert len(old)==469518 and not old.duplicated(['station','origin','lead']).any()
    old['canonical_row']=inp.keys.get_indexer(pd.MultiIndex.from_arrays([old.station,old.origin]))
    assert (old.canonical_row>=0).all();old['rice_type']=old.sheet;old['block']=old.station.map(inp.blocks)
    y,p,q=product_arrays(inp,old)
    assert np.array_equal(y,old.etc_ref.to_numpy()) and np.max(np.abs(p-old.etc_pred))<1e-12
    qdelta=float(np.max(np.abs(q-old[[f'etc_q{x:g}' for x in TAU]].to_numpy())))
    assert qdelta<1e-12
    prior=json.loads(inp.source(V/'e9_etc/summary.json','single-season product summary').read_text())['results']
    rows=[]
    for role in ROLES:
        m=np.ones(len(old),bool) if role=='all' else old.role.to_numpy()==role
        actual=metrics(y[m],p[m]);coverage=float(((y[m]>=q[m,0])&(y[m]<=q[m,6])).mean())
        w=complete_windows(old.loc[m],y[m],p[m]);weekly=metrics(w.y,w.p)
        oldr=prior[role]
        assert abs(actual['rmse']-oldr['overall']['rmse'])<1e-12 and abs(coverage-oldr['overall']['cov90'])<1e-12
        assert len(w)==oldr['cumulative_7day']['issues'] and abs(weekly['rmse']-oldr['cumulative_7day']['rmse_mm'])<1e-12
        high=y[m]>=np.quantile(y[m],.9);hi=metrics(y[m][high],p[m][high])
        assert abs(hi['rmse']-oldr['top10']['rmse'])<1e-12
        rows.append({'role':role,'n':int(m.sum()),'rmse':actual['rmse'],'cov90':coverage,'weekly_n':len(w),'weekly_rmse':weekly['rmse'],'top10_rmse':hi['rmse'],'passed':True})
    dump(OUT/'audit/product_check.json',{'roles':rows,'quantile_max_difference':qdelta,'all_passed':True})
    print(json.dumps({'stage':'old_product_reproduced','n':len(old),'rmse':rows[0]['rmse'],'cov90':rows[0]['cov90']},ensure_ascii=False),flush=True)


def product_summary(inp,d,out,with_ci=False):
    out.mkdir(parents=True,exist_ok=False)
    d.to_parquet(out/'sample_index.parquet',index=False)
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(d[['station','rice_type','origin','lead','Kc']],index=False).values.tobytes()).hexdigest()
    dump(out/'coverage.json',{'daily_samples':len(d),'stations':d.station.nunique(),'station_types':len(d[['station','rice_type']].drop_duplicates()),
        'by_role':d.groupby('role').agg(samples=('station','size'),stations=('station','nunique')).reset_index().to_dict('records'),
        'by_type':d.groupby('rice_type').agg(samples=('station','size'),stations=('station','nunique')).reset_index().to_dict('records'),
        'by_zone':d.groupby('rice_zone').agg(samples=('station','size'),stations=('station','nunique')).reset_index().to_dict('records'),
        'sample_key_kc_fingerprint':fingerprint})
    y,p,q=product_arrays(inp,d);ix=d.canonical_row.to_numpy(int);ld=d.lead.to_numpy(int)-1;k=d.Kc.to_numpy(float)
    prob={f'cov{lev}':((y>=q[:,a])&(y<=q[:,b])).astype(float) for lev,(a,b) in LEVELS.items()}
    prob.update(width90=q[:,6]-q[:,0],qs7=qs7(y,q))
    high=inp.y[ix,ld]>=inp.high_et0[ix,ld]
    refs={'climatology':inp.clim[ix,ld]*k,'persistence':inp.pers[ix,ld]*k}
    valid=np.isfinite(refs['climatology'])&np.isfinite(refs['persistence'])
    daily=[];pr=[];hpr=[];skill=[];cis=[]
    for tags,m in groups(d,extended=True):
        ident=identity(d,m);daily.append({**tags,**ident,**metrics(y[m],p[m])})
        pr.append({**tags,**ident,**{key:float(a[m].mean()) for key,a in prob.items()}})
        h=m&high
        if h.any():hpr.append({**tags,**identity(d,h),**{key:float(a[h].mean()) for key,a in prob.items()}})
        common=m&valid
        if common.any():
            for reference,base in refs.items():
                ss=1-np.sum((p[common]-y[common])**2)/np.sum((base[common]-y[common])**2)
                skill.append({**tags,'reference':reference,**identity(d,common),'total_n':int(m.sum()),'missing_baseline_n':int((m&~valid).sum()),'mse_skill':ss,
                              'baseline_rmse':float(np.sqrt(np.mean((base[common]-y[common])**2))),
                              'negative_baseline_values':int((base[common]<0).sum())})
        if with_ci and tags['group']!='rice_type_lead':
            u,inv,W=draw_blocks(d.block.to_numpy()[m]);count=np.bincount(inv,minlength=len(u));den=W@count
            sse=np.bincount(inv,weights=(p[m]-y[m])**2,minlength=len(u))
            cis.append({**tags,'metric':'rmse','estimate':np.sqrt(sse.sum()/count.sum()),**ci(np.sqrt((W@sse)/den)),**ident,'blocks':len(u)})
            for key in ['cov50','cov80','cov90']:
                sums=np.bincount(inv,weights=prob[key][m],minlength=len(u))
                cis.append({**tags,'metric':key,'estimate':sums.sum()/count.sum(),**ci((W@sums)/den),**ident,'blocks':len(u)})
            if common.any():
                u,inv,W=draw_blocks(d.block.to_numpy()[common]);sse=np.bincount(inv,weights=(p[common]-y[common])**2,minlength=len(u))
                for reference,base in refs.items():
                    rb=np.bincount(inv,weights=(base[common]-y[common])**2,minlength=len(u))
                    cis.append({**tags,'metric':'skill_'+reference,'estimate':1-sse.sum()/rb.sum(),**ci(1-(W@sse)/(W@rb)),**identity(d,common),'blocks':len(u)})
    for name,rows in [('product_daily',daily),('product_probability',pr),('product_probability_high_et0',hpr),('product_skill',skill),('product_ci',cis)]:
        if rows:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    highrows=[]
    for role in ROLES:
        m=np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role
        threshold=float(np.quantile(y[m],.9));h=m & (y>=threshold)
        highrows.append({'role':role,'threshold_etc_q90':threshold,**identity(d,h),**metrics(y[h],p[h]),**{key:float(a[h].mean()) for key,a in prob.items()}})
    pd.DataFrame(highrows).to_csv(out/'product_high_etc.csv',index=False)
    w=complete_windows(d,y,p);weekly=[]
    for tags,m in groups(w):
        if m.any():weekly.append({**tags,**identity(w,m),**metrics(w.y.to_numpy()[m],w.p.to_numpy()[m])})
    pd.DataFrame(weekly).to_csv(out/'product_cumulative7.csv',index=False)
    pair=d[['station','rice_type','role']].copy();pair['se']=(p-y)**2;pair['err']=p-y;pair['ref']=y
    pair['cov90']=prob['cov90'];pair['qs7']=prob['qs7']
    pair=pair.groupby(['station','rice_type','role']).agg(n=('se','size'),mse=('se','mean'),bias=('err','mean'),ref_mean=('ref','mean'),cov90=('cov90','mean'),qs7=('qs7','mean')).reset_index()
    pair.to_csv(out/'station_type_product_metrics.csv',index=False)
    weights=[]
    for role in ROLES:
        m=np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role
        z=pair if role=='all' else pair[pair.role==role]
        for label,ms,rm,bias,cov,qs in [('station_type_equal',z.mse.mean(),z.ref_mean.mean(),z.bias.mean(),z.cov90.mean(),z.qs7.mean()),
            ('rice_type_equal',float(pd.DataFrame({'type':d.loc[m,'rice_type'],'se':(p[m]-y[m])**2}).groupby('type').se.mean().mean()),
             float(pd.DataFrame({'type':d.loc[m,'rice_type'],'ref':y[m]}).groupby('type').ref.mean().mean()),
             float(pd.DataFrame({'type':d.loc[m,'rice_type'],'err':p[m]-y[m]}).groupby('type').err.mean().mean()),
             float(pd.DataFrame({'type':d.loc[m,'rice_type'],'cov':prob['cov90'][m]}).groupby('type')['cov'].mean().mean()),
             float(pd.DataFrame({'type':d.loc[m,'rice_type'],'qs':prob['qs7'][m]}).groupby('type').qs.mean().mean()))]:
            weights.append({'role':role,'weighting':label,'rmse':np.sqrt(ms),'ref_mean':rm,'relative_rmse':np.sqrt(ms)/rm,'bias':bias,'cov90':cov,'qs7':qs})
    pd.DataFrame(weights).to_csv(out/'product_weight_sensitivity.csv',index=False)
    return y,p,q


def model_summaries(inp,d,out,paired=True):
    ix=d.canonical_row.to_numpy(int);ld=d.lead.to_numpy(int)-1;k=d.Kc.to_numpy(float);y0=inp.y[ix,ld].astype(float)
    per=[];se={};counts={}
    for model in CURRENT+LAG:
        source=inp.point[model][:,ix,ld].astype(float)
        for quantity,y,pp in [('et0',y0,source),('etc',y0*k,np.maximum(source,0)*k)]:
            se[model,quantity]=np.mean((pp-y)**2,axis=0)
            for tags,m in groups(d):
                for seed,p in enumerate(pp):per.append({'model':model,'input':'current' if model in CURRENT else 'lag','quantity':quantity,'seed':seed,**tags,**identity(d,m),**metrics(y[m],p[m])})
    rows=pd.DataFrame(per);rows.to_csv(out/'model_metrics_per_seed.csv',index=False)
    cols=['model','input','quantity','role','group','key','n','stations','station_types']
    metriccols=['rmse','mae','bias','ref_mean','relative_rmse','r','r2','nse','kge']
    mean=rows.groupby(cols,dropna=False)[metriccols].mean().reset_index();mean.to_csv(out/'model_metrics_seed_mean.csv',index=False)
    if not paired:return
    pairs=[(m,'Transformer','current_same_input') for m in CURRENT if m!='Transformer']
    pairs += [(m,'Transformer+lag','lag_same_input') for m in LAG if m!='Transformer+lag']
    pairs += [(m,m+'+lag','within_learner') for m in ['Transformer','GRU','MLP','CBM','HGB']]
    pairs += [('MLP','Transformer+lag','cross_input_product_context')]
    result=[]
    for role in ['train','holdout']:
        for leadgroup in ['1-7','1-3','4-7']:
            m=(d.role.to_numpy()==role)
            if leadgroup=='1-3':m &= d.lead.to_numpy()<=3
            elif leadgroup=='4-7':m &= d.lead.to_numpy()>=4
            u,inv,W=draw_blocks(d.block.to_numpy()[m]);n=np.bincount(inv,minlength=len(u));den=W@n
            for quantity in ['et0','etc']:
                sums={model:np.bincount(inv,weights=se[model,quantity][m],minlength=len(u)) for model in inp.point}
                for a,b,comparison in pairs:
                    aa=sums[a];bb=sums[b]
                    value=np.sqrt(aa.sum()/n.sum())-np.sqrt(bb.sum()/n.sum())
                    boot=np.sqrt((W@aa)/den)-np.sqrt((W@bb)/den)
                    result.append({'a':a,'b':b,'comparison':comparison,'quantity':quantity,'role':role,'leads':leadgroup,'a_minus_b':value,**ci(boot),'n':int(n.sum()),'blocks':len(u)})
    pd.DataFrame(result).to_csv(out/'model_paired_ci.csv',index=False)


def strategies(inp,d,out):
    ix=d.canonical_row.to_numpy(int);ld=d.lead.to_numpy(int)-1;k=d.Kc.to_numpy(float);y=inp.y[ix,ld].astype(float)*k
    rows=[];squared={};mapping={'tlag':'Transformer+lag','gru':'GRU','mlp':'MLP','cbm':'CBM','hgb':'HGB'}
    for code,model in mapping.items():
        for way in ['national','scratch']+([] if code=='hgb' else ['ft']):
            if way=='national':pred=inp.point[model]
            elif code=='hgb':pred=inp.load_tree(V/'e6/hgb_zone/y2020/pred_HGB_zone.parquet','HGB|zone-scratch')[None]
            else:
                pred=np.stack([inp.load_deep([(z,V/f'e6/{code}_{z}_{way}_y2020_s{s}/outer_predictions.npz') for z in sorted(inp.roles.rice_zone.unique())],f'{model}|{way}|{s}') for s in range(3)])
            pp=np.maximum(pred[:,ix,ld].astype(float),0)*k
            squared[model,way]=(pp-y)**2
            for tags,m in groups(d):
                for seed,p in enumerate(pp):rows.append({'model':model,'strategy':way,'seed':seed,**tags,**identity(d,m),**metrics(y[m],p[m])})
    df=pd.DataFrame(rows);df.to_csv(out/'strategy_metrics_per_seed.csv',index=False)
    ids=['model','strategy','role','group','key','n','stations','station_types']
    df.groupby(ids,dropna=False)[['rmse','mae','bias','ref_mean','relative_rmse','r','r2','nse','kge']].mean().reset_index().to_csv(out/'strategy_metrics_seed_mean.csv',index=False)
    result=[];draw={};points={};block_counts={}
    for role,seed in [('train',50),('holdout',51)]:
        m=d.role.to_numpy()==role;u,inv,W=draw_blocks(d.block.to_numpy()[m],seed)
        n=np.bincount(inv,minlength=len(u));den=W@n;block_counts[role]=len(u)
        for (model,way),array in squared.items():
            sums=np.stack([np.bincount(inv,weights=a[m],minlength=len(u)) for a in array])
            points[model,way,role]=float(np.sqrt(sums.sum(axis=1)/n.sum()).mean())
            draw[model,way,role]=np.sqrt((W@sums.T)/den[:,None]).mean(axis=1)
            if way!='national':
                value=points[model,way,role]-points[model,'national',role]
                delta=draw[model,way,role]-draw[model,'national',role]
                result.append({'model':model,'comparison':way+'-national','role':role,'estimate':value,**ci(delta),'blocks':len(u),'n':int(m.sum())})
    for model,way in squared:
        delta=draw[model,way,'holdout']-draw[model,way,'train']
        result.append({'model':model,'comparison':'holdout-train:'+way,'role':'independent_groups','estimate':points[model,way,'holdout']-points[model,way,'train'],**ci(delta),'blocks':np.nan,'n':len(d)})
    pd.DataFrame(result).to_csv(out/'strategy_paired_ci.csv',index=False)
    dump(out/'strategy_bootstrap.json',{'resamples':B,'seed_by_role':{'train':50,'holdout':51},'aggregation':'逐seed RMSE均值；同role策略配对；train/holdout独立重采样，train与holdout分别重采样','blocks':block_counts})


def common_comparison(inp,a,b,name):
    ka=pd.MultiIndex.from_frame(a[['station','rice_type']]);kb=pd.MultiIndex.from_frame(b[['station','rice_type']])
    common=ka.unique().intersection(kb.unique());aa=a[ka.isin(common)].reset_index(drop=True);bb=b[kb.isin(common)].reset_index(drop=True)
    result=[]
    for label,d in [('reference',aa),('alternative',bb)]:
        y,p,q=product_arrays(inp,d)
        for role in ROLES:
            m=np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role
            result.append({'comparison':name,'side':label,'role':role,**identity(d,m),**metrics(y[m],p[m]),
                           'cov90':float(((y[m]>=q[m,0])&(y[m]<=q[m,6])).mean()),'width90':float((q[m,6]-q[m,0]).mean()),'qs7':float(qs7(y[m],q[m]).mean())})
    return result


def main():
    t=time.monotonic();OUT.mkdir(exist_ok=False);(OUT/'audit').mkdir()
    inp=Inputs();inp.load_models();reproduce_old(inp);inp.references()
    schemes=[('main','pixels_2013_2017',False),('pixels_2003_2022','pixels_2003_2022',False),
             ('county_2020','county_2020',False),('county_2013_2017','county_2013_2017',False),
             ('main_complete_season','pixels_2013_2017',True)]
    data={};common=[]
    for name,calendar,full in schemes:
        d=inp.calendar(calendar,full);data[name]=d
        y,p,q=product_summary(inp,d,OUT/name,with_ci=name=='main')
        model_summaries(inp,d,OUT/name,paired=name=='main')
        print(json.dumps({'stage':name,'n':len(d),'stations':d.station.nunique(),'pairs':len(d[['station','rice_type']].drop_duplicates()),
            'rmse':metrics(y,p)['rmse'],'cov90':float(((y>=q[:,0])&(y<=q[:,6])).mean()),'minutes':round((time.monotonic()-t)/60,2)},ensure_ascii=False),flush=True)
        if name!='main':common += common_comparison(inp,data['main'],d,'main_vs_'+name)
    common += common_comparison(inp,data['county_2013_2017'],data['county_2020'],'county_2013_2017_vs_2020_county')
    pd.DataFrame(common).to_csv(OUT/'common_station_type_comparisons.csv',index=False)
    strategies(inp,data['main'],OUT/'main')
    dump(OUT/'audit/prediction_alignment.json',{'runs':inp.alignment,'all_passed':True,'canonical_issue_keys':inp.n,'canonical_daily_keys':inp.n*7,'target_tolerance':1e-6})
    for path,info in inp.manifest.items():
        s=Path(path).stat();assert s.st_size==info['bytes'] and s.st_mtime_ns==info['mtime_ns'],f'输入期间变更：{path}'
    dump(OUT/'audit/source_manifest.json',inp.manifest)
    dump(OUT/'audit/completion.json',{'status':'COMPLETED_PENDING_INDEPENDENT_AUDIT','minutes':(time.monotonic()-t)/60,
        'protocol_sha256':sha(BASE/'evaluation_protocol.md'),'code_sha256':sha(Path(__file__)),
        'max_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'no_training':True,'no_raw_weather':True,
        'main_calendar':'pixels_2013_2017','product_bootstrap_seed':0,'model_pair_bootstrap_seed':0,'resamples':B,
        'aggregation':{'model_table':'逐seed指标均值','paired_model':'逐样本seed平均SE后RMSE差','product':'float32三seed预测均值后clip并乘Kc','strategy':'逐seed RMSE均值及其空间块分布'},
        'source_inputs_unchanged_by_size_mtime':True})
    print(json.dumps({'stage':'completed','minutes':round((time.monotonic()-t)/60,2),'aligned_runs':len(inp.alignment)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
