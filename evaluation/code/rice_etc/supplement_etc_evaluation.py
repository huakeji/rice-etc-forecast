"""Seasonal probability scores, skill scores and interval summaries."""
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('rice_evaluation',Path(__file__).with_name('evaluate_rice_seasons.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=m.OUT/'main'


def main():
    inp=m.Inputs();inp.load_models()
    d=pd.read_parquet(OUT/'sample_index.parquet');ix=d.canonical_row.to_numpy(int);ld=d.lead.to_numpy(int)-1;k=d.Kc.to_numpy(float)
    y,p,q=m.product_arrays(inp,d)
    clim=np.full((inp.n,7),np.nan);pers=np.full((inp.n,7),np.nan)
    for station in np.unique(inp.st):
        path=inp.source(m.V/f'lagged_shards/station_{station}.npz','observation-derived ET0',hash_file=False)
        with np.load(path,allow_pickle=False) as z:
            dates=z['origin'].astype('datetime64[D]')[:,None]+np.arange(7).astype('timedelta64[D]')
            label=pd.Series(z['y'].ravel(),index=dates.ravel()).groupby(level=0).first()
        hist=label[(label.index>=np.datetime64('2015-03-01'))&(label.index<=np.datetime64('2018-12-31'))]
        doy=pd.DatetimeIndex(hist.index).dayofyear.to_numpy()
        climate=np.array([hist.to_numpy()[np.minimum(np.abs(doy-day),366-np.abs(doy-day))<=15].mean() for day in range(1,367)])
        use=inp.st==station;clim[use]=climate[inp.doy[use]-1]
        pers[use]=label.reindex(pd.DatetimeIndex(inp.orig[use].astype('datetime64[D]')-1)).to_numpy()[:,None]
    refs={'climatology':clim[ix,ld]*k,'persistence':pers[ix,ld]*k}
    valid=np.isfinite(refs['climatology'])&np.isfinite(refs['persistence'])
    se={model:np.mean((np.maximum(a[:,ix,ld].astype(float),0)*k-y)**2,axis=0) for model,a in inp.point.items()}
    skills=[]
    for tags,mask in m.groups(d):
        common=mask&valid
        if not common.any():continue
        u,inv,W=m.draw_blocks(d.block.to_numpy()[common])
        bases={ref:np.bincount(inv,weights=(a[common]-y[common])**2,minlength=len(u)) for ref,a in refs.items()}
        for model,squared in se.items():
            a=np.bincount(inv,weights=squared[common],minlength=len(u))
            for reference,b in bases.items():
                skills.append({'model':model,**tags,**m.identity(d,common),'missing_baseline_n':int((mask&~valid).sum()),
                    'reference':reference,'mse_skill':1-a.sum()/b.sum(),**m.ci(1-(W@a)/(W@b)),'blocks':len(u)})
    pd.DataFrame(skills).to_csv(OUT/'model_skill.csv',index=False)
    prob={f'cov{lev}':((y>=q[:,a])&(y<=q[:,b])).astype(float) for lev,(a,b) in m.LEVELS.items()}
    prob.update(width90=q[:,6]-q[:,0],qs7=m.qs7(y,q))
    season=pd.to_datetime(d.target).dt.month.map({12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}).to_numpy()
    seasonrows=[];pitrows=[];highrows=[];highcis=[];high=inp.y[ix,ld]>=inp.high_et0[ix,ld]
    thresholds={role:float(np.quantile(y[np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role],.9)) for role in m.ROLES}
    for role in m.ROLES:
        rolemask=np.ones(len(d),bool) if role=='all' else d.role.to_numpy()==role
        pit=(q[rolemask]<y[rolemask,None]).sum(axis=1)
        pitrows.append({'role':role,'n':int(rolemask.sum()),**{f'bin_{j}':float(np.mean(pit==j)) for j in range(8)}})
        for s in ['DJF','MAM','JJA','SON']:
            use=rolemask&(season==s)
            if use.any():seasonrows.append({'role':role,'season':s,**m.identity(d,use),**{key:float(a[use].mean()) for key,a in prob.items()}})
    for tags,mask in m.groups(d):
        use=mask&(y>=thresholds[tags['role']])
        if use.any():highrows.append({**tags,'threshold_etc_q90':thresholds[tags['role']],**m.identity(d,use),**m.metrics(y[use],p[use])})
        use=mask&high
        if use.any():
            u,inv,W=m.draw_blocks(d.block.to_numpy()[use]);count=np.bincount(inv,minlength=len(u));s=np.bincount(inv,weights=prob['cov90'][use],minlength=len(u))
            highcis.append({**tags,'metric':'cov90_high_et0','estimate':s.sum()/count.sum(),**m.ci((W@s)/(W@count)),**m.identity(d,use),'blocks':len(u)})
    pd.DataFrame(seasonrows).to_csv(OUT/'product_probability_season.csv',index=False)
    pd.DataFrame(pitrows).to_csv(OUT/'product_quantile_pit.csv',index=False)
    pd.DataFrame(highrows).to_csv(OUT/'product_high_etc_by_group.csv',index=False)
    pd.DataFrame(highcis).to_csv(OUT/'product_probability_high_et0_ci.csv',index=False)
    w=m.complete_windows(d,y,p);weekly=[]
    for tags,mask in m.groups(w):
        u,inv,W=m.draw_blocks(w.block.to_numpy()[mask]);count=np.bincount(inv,minlength=len(u));sse=np.bincount(inv,weights=(w.p.to_numpy()[mask]-w.y.to_numpy()[mask])**2,minlength=len(u))
        weekly.append({**tags,'metric':'cumulative7_rmse','estimate':np.sqrt(sse.sum()/count.sum()),**m.ci(np.sqrt((W@sse)/(W@count))),**m.identity(w,mask),'blocks':len(u)})
    pd.DataFrame(weekly).to_csv(OUT/'product_cumulative7_ci.csv',index=False)
    m.dump(m.OUT/'audit/supplement_completion.json',{'status':'COMPLETED','model_skill_rows':len(skills),'season_probability_rows':len(seasonrows),
        'high_point_rows':len(highrows),'weekly_ci_rows':len(weekly),'bootstrap_seed':0,'resamples':m.B,
        'source_manifest':inp.manifest,'code_sha256':m.sha(Path(__file__)),'production_helper_sha256':m.sha(Path(m.__file__)),
        'no_raw_weather':True,'evaluation_outputs_not_overwritten':True})
    print(json.dumps({'stage':'supplement_complete','model_skill_rows':len(skills),'high_point_rows':len(highrows),'weekly_ci_rows':len(weekly)},ensure_ascii=False))


if __name__=='__main__':main()
