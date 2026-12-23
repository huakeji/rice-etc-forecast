"""Lead-wise RMSE confidence intervals."""
from pathlib import Path
import json
import numpy as np, pandas as pd
ROOT = Path('PROJECT_ROOT'); V = ROOT/'reports/rice448'
OUT = Path(__file__).resolve().parent
ROLE = pd.read_csv(V/'lists/station_roles.csv', dtype={'station': str}).set_index('station'); SEEDS = (0, 1, 2); B = 2000
LAT, LON = {}, {}
for p in (V/'lagged_shards').glob('station_*.npz'):
    z = np.load(p); s = str(z['station'][0]); LAT[s], LON[s] = float(z['x'][0, 0, 6]), float(z['x'][0, 0, 7])
BLK = {s: f'{int(np.floor(LAT[s]/2))}_{int(np.floor(LON[s]/2))}' for s in LAT}
def weights(blocks, seed):
    u, inv = np.unique(blocks, return_inverse=True); rng = np.random.default_rng(seed)
    return inv, len(u), rng.multinomial(len(u), np.ones(len(u))/len(u), size=B)
def bsum(inv, nb, v): return np.bincount(inv, v, nb)
def rmse_ci(st, se, seed=0):
    inv, nb, W = weights(np.array([BLK[s] for s in st]), seed); a = bsum(inv, nb, se); n = bsum(inv, nb, np.ones_like(se))
    d = np.sqrt(W@a/(W@n)); return float(np.sqrt(a.sum()/n.sum())), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
K = np.load(V/'formal/tlag_y2020_s0/outer_predictions.npz'); ST = K['station'].astype(str); OR = K['origin'].astype(str); Y = K['target'].astype(float)
key = pd.MultiIndex.from_arrays([ST, OR]); N = len(ST); role = ROLE.role.reindex(ST).to_numpy()
def deep(d):
    z = np.load(V/d/'outer_predictions.npz'); k = pd.MultiIndex.from_arrays([z['station'].astype(str), z['origin'].astype(str)]); i = k.get_indexer(key)
    if (i < 0).any() or not np.allclose(z['target'][i], Y, atol=1e-5): raise SystemExit(f'{d}: keys differ')
    return z['prediction'][i].astype(float)
def tree(name):
    P = pd.read_parquet(V/f'baselines/y2020/pred_{name}.parquet'); W = P.pivot_table(index=['station', 'origin'], columns='lead', values='pred')
    W.index = W.index.set_levels([W.index.levels[0].astype(str), W.index.levels[1].astype(str)]); return W.reindex(key).to_numpy(float)
NAME = {'tlag': 'Transformer+lag'}
G = {NAME.get(m, m.upper()): [deep(f'formal/{m}_y2020_s{s}') for s in SEEDS] for m in ('tlag', 'gru', 'cbm', 'mlp')}
for t in ('HGB', 'PMT-cal', 'HS-cal', 'HGB+lag'): G[t] = [tree(t)]
G['Transformer'] = [deep(f'e3/tlag_cur_y2020_s{s}') for s in SEEDS]
for m in ('gru', 'cbm', 'mlp'): G[m.upper()+'+lag'] = [deep(f'e3/{m}_lag_y2020_s{s}') for s in SEEDS]
SE = {g: np.mean([(p-Y)**2 for p in P], 0) for g, P in G.items()}
OLD7 = ['Transformer+lag', 'GRU', 'CBM', 'MLP', 'HGB', 'PMT-cal', 'HS-cal']
def run(models, ok):
    R = []
    for g in models:
        for sr in ('train', 'holdout'):
            for L in range(7):
                m = (role == sr) & ok[:, L]; r, lo, hi = rmse_ci(ST[m], SE[g][m, L])
                R.append(dict(model=g, stations=sr, lead=L+1, rmse=r, lo=lo, hi=hi, n=int(m.sum())))
    return pd.DataFrame(R)
fin = lambda gs: np.isfinite(Y) & np.all([np.isfinite(SE[g]) for g in gs], 0)

chk = run(OLD7, fin(OLD7)).round(5)
old = pd.read_csv(V/'writing/ci_rmse_lead.csv')
m = chk.merge(old, on=['model', 'stations', 'lead'], suffixes=('', '_old'))
maxdiff = float(max((m[c]-m[c+'_old']).abs().max() for c in ['rmse', 'lo', 'hi']))
assert len(m) == len(old) == 98 and maxdiff <= 1e-5, maxdiff

ALL = ['Transformer', 'GRU', 'MLP', 'CBM', 'HGB', 'PMT-cal', 'HS-cal', 'Transformer+lag', 'GRU+lag', 'MLP+lag', 'CBM+lag', 'HGB+lag']
ok12 = fin(ALL)
res = run(ALL, ok12); res.round(5).to_csv(OUT/'ci_rmse_lead_fig3.csv', index=False)

m2 = res.round(5).merge(old, on=['model', 'stations', 'lead'], suffixes=('', '_old'))
(OUT/'ci_audit.json').write_text(json.dumps(dict(
    method='rice448_ci.py rmse_ci: 2-deg station blocks, 2000 resamples, multinomial weights seed 0, squared error averaged over 3 seeds',
    old_table_reproduction_maxabs=maxdiff, n_rows=len(res),
    mask_rows_dropped_common_vs_old7=int((fin(OLD7) & ~ok12).sum()),
    old7_under_common_mask_maxabs=float(max((m2[c]-m2[c+'_old']).abs().max() for c in ['rmse', 'lo', 'hi']))), indent=1))
print(open(OUT/'ci_audit.json').read())
