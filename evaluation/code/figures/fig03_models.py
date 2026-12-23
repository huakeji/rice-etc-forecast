"""Fig. 3, ET0 model comparisons."""
from pathlib import Path
import hashlib, json, sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import plot_style as S
S.setup()
S.M=Path('PROJECT_ROOT/reports/rice448/writing')
S.AUDIT=HERE.parent/'audit';S.AUDIT.mkdir(exist_ok=True)
def _save(fig,name):
    for ext in ('png','pdf'):fig.savefig(Path(S.FIGDIR)/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=0.03)
    fig.savefig(S.AUDIT/f'{name}_preview.png',dpi=160,bbox_inches='tight',pad_inches=0.03)
S.save=_save
CI=__import__('pandas').read_csv('PROJECT_ROOT/results/et0_full_year/ci_rmse_lead_fig3.csv')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

M=pd.read_csv(S.M/'metrics.csv')
D=pd.read_csv(S.M/'diff.csv')
DL=pd.read_csv(S.M/'diff_lagged.csv')
CURRENT=['Transformer','GRU','MLP','CBM','HGB','PMT-cal','HS-cal']
LAG=['Transformer+lag','GRU+lag','MLP+lag','CBM+lag','HGB+lag']
LABEL={'Transformer':'Transformer','Transformer+lag':'Transformer+lag'}
def label(m):return LABEL.get(m,m)
def family(m):return 'Transformer+lag' if m.startswith('Transformer+lag') else m.removesuffix('+lag')

fig=plt.figure(figsize=(S.W2,184*S.MM))
plotted=[]
line_records=[]
axes=[]
for row,(roster,group,y0,letters) in enumerate([(CURRENT,'Current issue only',.705,'ab'),(LAG,'Current + six earlier issues',.395,'cd')]):
    row_axes=[]
    for col,sr in enumerate(['train','holdout']):
        ax=fig.add_axes([.09+col*.515,y0,.38,.205]);row_axes.append(ax);axes.append(ax)
        for m in roster:
            q=M[(M.model==m)&(M.stations==sr)&(M.lead!='1-7')].assign(l=lambda d:d.lead.astype(int)).sort_values('l')
            assert q.l.tolist()==list(range(1,8)) and q.rmse.notna().all()
            f=family(m)
            c=CI[(CI.model==m)&(CI.stations==sr)].sort_values('lead')
            assert c.lead.tolist()==list(range(1,8))
            assert ((c.lo.values<=q.rmse.values+2e-3)&(q.rmse.values<=c.hi.values+2e-3)).all(),m
            ax.fill_between(q.l,c.lo.values,c.hi.values,color=S.MODEL_COL[f],alpha=.11,lw=0,zorder=(4 if f=='Transformer+lag' else 2))
            ax.plot(q.l,q.rmse,color=S.MODEL_COL[f],marker=S.MODEL_MK[f],
                lw=1.45 if f=='Transformer+lag' else .9,ms=3.6 if f=='Transformer+lag' else 3.0,
                ls='--' if m in ['PMT-cal','HS-cal'] else '-',mec='white',mew=.35,label=label(m),zorder=5 if f=='Transformer+lag' else 3)
            rec=dict(panel=letters[col],input_group='current' if row==0 else 'lag',source='metrics.csv',model=m,
                display_name=label(m),stations=sr,leads=q.l.tolist(),rmse=q.rmse.tolist(),n=q.n.astype(int).tolist(),lo=c.lo.tolist(),hi=c.hi.tolist())
            plotted.append(rec)
            for z in q.itertuples():line_records.append(dict(panel=letters[col],input_group=rec['input_group'],model=m,display_name=label(m),stations=sr,lead=int(z.l),rmse=z.rmse,n=int(z.n)))
        ax.set_ylim(.60,1.02);ax.set_xlim(.65,7.35);ax.set_xticks(range(1,8));ax.set_xlabel('Lead (d)',labelpad=2)
        ax.set_title(f'{group}\n{S.ROLE_LAB[sr]} (2020)',fontsize=7.5,pad=5)
        if col==0:ax.set_ylabel(f'RMSE of {S.ET0} ({S.UNIT})')
        else:ax.tick_params(labelleft=False)
        S.panel(ax,letters[col],x=-.12,y=1.055,ha='left')
    h,l=row_axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',ncol=len(roster),bbox_to_anchor=(.54,.993 if row==0 else .665),
               columnspacing=1.05,fontsize=6.8,handletextpad=.4)

OFF={'train':.13,'holdout':-.13}
pairs=[]
def dot(ax,r,y,m,sr,panel,source):
    x,lo,hi=map(float,[r.rmse_a_minus_b,r.lo95,r.hi95]);assert lo<=x<=hi
    f=family(m)
    ax.errorbar(x,y+OFF[sr],xerr=[[x-lo],[hi-x]],fmt=S.MODEL_MK[f],color=S.MODEL_COL[f],
        mfc=S.MODEL_COL[f] if sr=='train' else 'white',mec=S.MODEL_COL[f],ms=3.8,mew=.8,elinewidth=.9,capsize=1.7,capthick=.6,zorder=3)
    rec=dict(panel=panel,source=source,model=m,display_name=label(m),stations=sr,a=r.a,b=r.b,leads=r.leads,
             difference=x,lo=lo,hi=hi,blocks=int(r.blocks))
    plotted.append(rec);pairs.append(rec)

ex=fig.add_axes([.155,.088,.325,.185])
rows=['GRU+lag','MLP+lag','CBM+lag','HGB+lag']
for i,m in enumerate(rows):
    tab,src=(D,'diff.csv') if m=='HGB+lag' else (DL,'diff_lagged.csv')
    for sr in ['train','holdout']:
        q=tab[(tab.a==m)&(tab.b=='Transformer+lag')&(tab.stations==sr)&(tab.leads=='1-7')]
        assert len(q)==1
        dot(ex,q.iloc[0],len(rows)-1-i,m,sr,'e',src)
ex.set_yticks(range(4));ex.set_yticklabels(rows[::-1]);ex.set_ylim(-.6,3.6)
ex.set_xlim(-.006,.026);ex.set_xticks([0,.01,.02]);ex.axvline(0,color='#888888',lw=.5,ls='--')
ex.set_xlabel(f'RMSE difference ({S.UNIT})',labelpad=3)
ex.set_title('Lag models minus Transformer+lag',fontsize=7.2,pad=7)
ex.tick_params(axis='y',length=0)
S.panel(ex,'e',x=-.32,y=1.055,ha='left')

fx=fig.add_axes([.685,.088,.305,.185])
within=[('Transformer','Transformer+lag','Transformer'),('GRU','GRU+lag','GRU'),('MLP','MLP+lag','MLP'),('CBM','CBM+lag','CBM'),('HGB','HGB+lag','HGB')]
for i,(a,b,m) in enumerate(within):
    for sr in ['train','holdout']:
        q=D[(D.a==a)&(D.b==b)&(D.stations==sr)&(D.leads=='1-7')]
        assert len(q)==1
        dot(fx,q.iloc[0],len(within)-1-i,m,sr,'f','diff.csv')
fx.set_yticks(range(5));fx.set_yticklabels([label(p[2]) for p in within][::-1]);fx.set_ylim(-.6,4.6)
fx.set_xlim(-.012,.031);fx.set_xticks([-.01,0,.01,.02,.03]);fx.axvline(0,color='#888888',lw=.5,ls='--')
fx.set_xlabel(f'RMSE reduction ({S.UNIT})',labelpad=3)
fx.set_title('Current-only RMSE −\nRMSE with earlier issues',fontsize=7.2,pad=7)
fx.tick_params(axis='y',length=0)
S.panel(fx,'f',x=-.30,y=1.055,ha='left')
fig.legend(handles=[Line2D([],[],ls='',marker='o',color='#555555',ms=4,label='Training stations'),
                    Line2D([],[],ls='',marker='o',color='#555555',mfc='white',ms=4,label='Held-out stations')],
           loc='lower center',ncol=2,bbox_to_anchor=(.56,.0),fontsize=7,columnspacing=2)

assert len(line_records)==168 and len(pairs)==18
for ax,panel in [(ex,'e'),(fx,'f')]:
    lo,hi=ax.get_xlim()
    assert all(lo<=p['lo']<=p['difference']<=p['hi']<=hi for p in pairs if p['panel']==panel)
S.save(fig,'Fig03_model_comparison')
pd.DataFrame(line_records).to_csv(S.AUDIT/'fig03_curve_values.csv',index=False)
pd.DataFrame(pairs).to_csv(S.AUDIT/'fig03_paired_values.csv',index=False)
evidence=dict(inputs={n:hashlib.sha256((S.M/n).read_bytes()).hexdigest() for n in ['metrics.csv','diff.csv','diff_lagged.csv']},
    curves=24,curve_points=168,paired_intervals=18,plotted=plotted,
    point_estimator='Arithmetic mean of seed-specific RMSE from metrics.csv; deterministic HGB and calibrated methods have one run.',
    paired_estimator='Frozen paired RMSE differences from seed-averaged sample squared errors; 2-degree spatial-block bootstrap 95% CIs.',
    lead_ci='ci_rmse_lead_fig3.csv (rice448_ci.py method, all 12 curves; original 7 reproduced exactly)',
    audit_scope='Exact reuse of frozen summaries; no prediction arrays, meteorological data, model fitting or bootstrap recomputation.')
(S.AUDIT/'fig03_evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False))
