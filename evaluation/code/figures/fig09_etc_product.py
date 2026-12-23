"""Fig. 9, rice ETc product."""
from pathlib import Path
import hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('PROJECT_ROOT')
E = ROOT/'rice_seasons/evaluation'
assert json.loads((E/'FINAL_STATE.json').read_text())['status'] == 'COMPLETED_AND_VERIFIED'
SRC = {n: E/'main'/f'{n}.csv' for n in ('product_daily', 'product_ci', 'product_cumulative7', 'product_cumulative7_ci', 'product_probability')}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
before = {k: sha(p) for k, p in SRC.items()}
D, CI, C7, C7CI, P = (pd.read_csv(SRC[k], dtype={'key': str}) for k in SRC)

for f in Path('~/.local/share/fonts').expanduser().rglob('Times*New*Roman*.ttf'):
    font_manager.fontManager.addfont(str(f))
font_manager.findfont('Times New Roman', fallback_to_default=False)
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 7.5, 'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .5,
    'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.width': .5, 'ytick.major.width': .5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 6.3, 'lines.linewidth': 1., 'lines.markersize': 2.8,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.unicode_minus': True})
COL = {90: '#332288', 80: '#44AA99', 50: '#999933', 'qs7': '#CC6677', 'rmse': '#444444'}
TCOL = {'Early': '#2a78d6', 'Middle': '#eb6834', 'Late': '#1baf7a'}
RS = {'train': ('-', 'o'), 'holdout': ('--', 's')}
L = np.arange(1, 8); TYPES = ['Early', 'Middle', 'Late']
UNIT = r'mm d$^{-1}$'
def row(df, role, group, key): r = df[(df.role == role) & (df.group == group) & (df.key == str(key))]; assert len(r) == 1; return r.iloc[0]
def cirow(df, role, group, key, metric): r = df[(df.role == role) & (df.group == group) & (df.key == str(key)) & (df.metric == metric)]; assert len(r) == 1; return r.iloc[0]
def role_legend(ax, **kw):
    ax.legend(handles=[Line2D([], [], color='k', lw=.9, ls='-', marker='o', ms=2.6, label='Training stations'),
                       Line2D([], [], color='k', lw=.9, ls='--', marker='s', ms=2.6, label='Held-out stations')] + kw.pop('extra', []), **kw)
def panel(ax, s, x=-.13): ax.text(x, 1.02, f'({s})', transform=ax.transAxes, fontsize=8.5, fontweight='bold', ha='left', va='bottom')
rec = []

fig = plt.figure(figsize=(190/25.4, 112/25.4))
gs = fig.add_gridspec(2, 2, hspace=.55, wspace=.42, left=.065, right=.94, top=.94, bottom=.10)


ax = fig.add_subplot(gs[0, 0])
for role, (ls, mk) in RS.items():
    y = np.array([row(D, role, 'lead', l).rmse for l in L]); c = [cirow(CI, role, 'lead', l, 'rmse') for l in L]
    assert np.allclose([r.estimate for r in c], y, atol=1e-9)
    lo, hi = np.array([r.lo95 for r in c]), np.array([r.hi95 for r in c])
    ax.fill_between(L, lo, hi, color=COL['rmse'], alpha=.13 if role == 'train' else .07, lw=0, zorder=1)
    ax.plot(L, y, ls=ls, marker=mk, color=COL['rmse'], ms=2.8, mec='white', mew=.25, lw=1.)
    rec += [dict(panel='a', role=role, lead=int(l), rmse=float(v), lo95=float(a), hi95=float(b)) for l, v, a, b in zip(L, y, lo, hi)]
ax.set_xticks(L); ax.set_xlim(.7, 7.3); ax.set_ylim(.9, 1.4); ax.set_xlabel('Lead (d)')
ax.set_ylabel(f'Daily ET$_\\mathrm{{c}}$ RMSE ({UNIT})')
role_legend(ax, loc='upper left', ncol=2, fontsize=6.3, columnspacing=1., handlelength=2., borderaxespad=.2)
panel(ax, 'a')


sub = gs[0, 1].subgridspec(1, 2, wspace=.5)
for j, (df, cdf, metric, ylab, ylim) in enumerate([
        (D, CI, 'rmse', f'Daily RMSE ({UNIT})', (0.98, 1.27)),
        (C7, C7CI, 'cumulative7_rmse', 'Seven-day cumulative RMSE (mm)', (4.0, 6.2))]):
    bx = fig.add_subplot(sub[0, j])
    for role, off in (('train', -.15), ('holdout', .15)):
        for i, t in enumerate(TYPES):
            v = row(df, role, 'rice_type', t).rmse; c = cirow(cdf, role, 'rice_type', t, metric)
            assert abs(c.estimate - v) < 1e-9
            bx.errorbar(i + off, v, yerr=[[v - c.lo95], [c.hi95 - v]], fmt='none', ecolor='#444444', elinewidth=.6, capsize=1.4, capthick=.6, zorder=1)
            bx.plot(i + off, v, ls='', marker='o' if role == 'train' else 's', ms=3.6, color=TCOL[t], mfc=TCOL[t] if role == 'train' else 'white', mew=.8, zorder=2)
            rec.append(dict(panel='b', scale='daily' if j == 0 else 'seven_day', role=role, rice_type=t, rmse=float(v), lo95=float(c.lo95), hi95=float(c.hi95)))
    bx.set_xticks(range(3)); bx.set_xticklabels(TYPES, fontsize=6.6); bx.tick_params(axis='x', length=0)
    bx.set_xlim(-.6, 2.6); bx.set_ylim(*ylim); bx.set_ylabel(ylab, labelpad=2)
    if j == 0:
        panel(bx, 'b', x=-.33)
        bx.legend(handles=[Line2D([], [], ls='', marker='o', color='#555555', ms=3.6, label='Training stations'),
                           Line2D([], [], ls='', marker='s', color='#555555', mfc='white', ms=3.6, label='Held-out stations')],
                  loc='lower left', fontsize=6.3, ncol=1, handletextpad=.2, borderaxespad=.2)


cx = fig.add_subplot(gs[1, 0])
for lev in (90, 80, 50):
    m = f'cov{lev}'; cx.axhline(lev, color=COL[lev], lw=.6, ls=(0, (4, 2)), alpha=.9, zorder=1)
    for role, (ls, mk) in RS.items():
        y = np.array([row(P, role, 'lead', l)[m] for l in L]); c = [cirow(CI, role, 'lead', l, m) for l in L]
        assert np.allclose([r.estimate for r in c], y, atol=1e-12)
        lo, hi = np.array([r.lo95 for r in c]), np.array([r.hi95 for r in c])
        cx.fill_between(L, lo*100, hi*100, color=COL[lev], alpha=.13 if role == 'train' else .07, lw=0, zorder=1)
        cx.plot(L, y*100, ls=ls, marker=mk, color=COL[lev], ms=2.8, mec='white', mew=.25, lw=1.)
        rec += [dict(panel='c', role=role, lead=int(l), metric=m, value=float(v), lo95=float(a), hi95=float(b)) for l, v, a, b in zip(L, y, lo, hi)]
    cx.text(7.25, {90: 93, 80: 84, 50: 54.5}[lev], f'{lev}% interval', ha='right', va='bottom', fontsize=6.3, color=COL[lev])
cx.set_ylim(32, 100); cx.set_yticks(range(40, 101, 10)); cx.set_ylabel('Empirical coverage (%)')
role_legend(cx, extra=[Line2D([], [], color='k', lw=.6, ls=(0, (4, 2)), label='Nominal')], loc='lower left', ncol=3, fontsize=6.3, columnspacing=1., handlelength=2., borderaxespad=.2)
panel(cx, 'c')


dx = fig.add_subplot(gs[1, 1]); dx2 = dx.twinx()
for role, (ls, mk) in RS.items():
    for a, m, col in ((dx, 'width90', COL[90]), (dx2, 'qs7', COL['qs7'])):
        y = np.array([row(P, role, 'lead', l)[m] for l in L])
        a.plot(L, y, ls=ls, marker=mk, color=col, ms=2.8, mec='white', mew=.25, lw=1.)
        rec += [dict(panel='d', role=role, lead=int(l), metric=m, value=float(v)) for l, v in zip(L, y)]
dx.set_ylabel(f'90% ET$_\\mathrm{{c}}$ interval width ({UNIT})', color=COL[90])
dx2.set_ylabel(f'QS7 ({UNIT})', color=COL['qs7'], labelpad=2)
dx.set_ylim(2.4, 4.1); dx.set_yticks([2.5, 3., 3.5, 4.]); dx2.set_ylim(.40, .60); dx2.set_yticks([.40, .45, .50, .55, .60])
dx.tick_params(axis='y', colors=COL[90]); dx2.tick_params(axis='y', colors=COL['qs7'])
dx2.spines['right'].set_visible(True); dx2.spines['right'].set_linewidth(.5)
dx.legend(handles=[Line2D([], [], color=COL[90], lw=1., label='90% width'), Line2D([], [], color=COL['qs7'], lw=1., label='QS7'),
                   Line2D([], [], color='k', lw=.9, ls='-', marker='o', ms=2.6, label='Training'),
                   Line2D([], [], color='k', lw=.9, ls='--', marker='s', ms=2.6, label='Held-out')],
          loc='upper left', ncol=2, fontsize=6.3, columnspacing=1., handlelength=2., borderaxespad=.2)
panel(dx, 'd')
for a in (cx, dx):
    a.set_xticks(L); a.set_xlim(.7, 7.3); a.set_xlabel('Lead (d)')


ho = lambda m, l: row(P, 'holdout', 'lead', l)[m]
assert f"{ho('cov90',1)*100:.1f}" == '84.7' and f"{ho('cov90',7)*100:.1f}" == '90.3'
assert f"{ho('width90',1):.2f}" == '2.66' and f"{ho('width90',7):.2f}" == '3.96'

fig.canvas.draw(); r = fig.canvas.get_renderer()
for t in fig.findobj(matplotlib.text.Text):
    if t.get_visible() and t.get_text():
        b = t.get_window_extent(r); assert b.x0 >= -1 and b.y0 >= -1 and b.x1 <= fig.bbox.width+1 and b.y1 <= fig.bbox.height+1, t.get_text()
for ext in ('png', 'pdf'):
    fig.savefig(HERE.parent/'out'/f'Fig09_etc_product.{ext}', dpi=600, bbox_inches='tight', pad_inches=.03)
fig.savefig(HERE.parent/'audit'/'Fig09_preview.png', dpi=170, bbox_inches='tight', pad_inches=.03)
pd.DataFrame(rec).to_csv(HERE.parent/'audit'/'fig09_plotted_values.csv', index=False)
assert before == {k: sha(p) for k, p in SRC.items()}
(HERE.parent/'audit'/'fig09_audit.json').write_text(json.dumps(dict(sources={k: dict(path=str(p), sha256=before[k]) for k, p in SRC.items()},
    plotted_points=len(rec), layout='(a) RMSE by lead (b) rice type daily | seven-day RMSE (c) coverage 50/80/90 (d) width90 + QS7; style copied from Fig. 8'), ensure_ascii=False, indent=1))
print('points', len(rec))
