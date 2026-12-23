"""Fig. 10, eddy-covariance comparison."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = Path('PROJECT_ROOT')
EC = ROOT / 'ec_matched'
sys.path.insert(0, str(HERE))
import plot_style as S
S.setup()
OUT = HERE.parent / 'out'; OUT.mkdir(exist_ok=True)
AUD = HERE.parent / 'audit'; AUD.mkdir(exist_ok=True)

summary = json.loads((ROOT / 'reports/rice448/e10_ec/summary.json').read_text())
checks = json.loads((EC / 'audit/source_array_checks.json').read_text())
season_months = {c['site']: c['original_in_season_months'] for c in checks['original_kc']}
SITES = {'Jurong': '58238', 'Changling': '54041'}
assert summary['sites'] == SITES

metrics = pd.read_csv(EC / 'evaluation/metrics.csv', dtype={'year': str})
daily = pd.read_csv(EC / 'private_data/ec_daily.csv', parse_dates=['date'])
daily = daily[daily.scenario == 'screen_on'].copy()
main = metrics[(metrics.scenario == 'screen_on') & (metrics.year == 'all')]


kc = {}
for site in SITES:
    g = daily[daily.site == site].groupby(daily.date.dt.month).kc.unique()
    assert all(len(v) == 1 for v in g), 'Kc not unique per month'
    kc[site] = {int(m): float(v[0]) for m, v in g.items()}
    assert sorted(kc[site]) == season_months[site], (site, sorted(kc[site]))


def continuous_series(site, year):
    runs = summary['runs'][site][str(year)]
    preds, base = [], None
    for seed, rel in enumerate(runs):
        res = json.loads((ROOT / rel / 'result.json').read_text())
        assert res['seed'] == seed and res['outer_year'] == year and res['model'] == 'tlag'
        with np.load(ROOT / rel / 'outer_predictions.npz', allow_pickle=False) as z:
            st, og = z['station'].astype(str), z['origin'].astype(str)
            idx = np.flatnonzero(st == SITES[site])
            p, y, o = z['prediction'][idx], z['target'][idx], og[idx]
        if base is None:
            base = (o, y)
        else:
            assert np.array_equal(o, base[0]) and np.array_equal(y, base[1], equal_nan=True)
        preds.append(p)
    p = np.mean(preds, axis=0); assert p.dtype == np.float32
    origins = pd.to_datetime(base[0]); y = base[1]
    rows = []
    for lead in (1, 7):
        d = pd.DataFrame(dict(lead=lead, origin=origins, date=origins + pd.Timedelta(days=int(lead) - 1),
                              et0_fcst=p[:, lead - 1], et0_obs=y[:, lead - 1]))
        d = d[(d.date.dt.year == year) & d.date.dt.month.isin(season_months[site])].copy()
        d['kc'] = d.date.dt.month.map(kc[site])
        d['etc_fcst'] = d.kc * d.et0_fcst.clip(lower=0)
        d['etc_ref'] = d.kc * d.et0_obs
        rows.append(d)
    d = pd.concat(rows)
    assert not d.duplicated(['lead', 'date']).any()
    return d


SC = {'Jurong': '#0072B2', 'Changling': '#D55E00'}
fig = plt.figure(figsize=(S.W2, 114 * S.MM))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=.52, wspace=.46, left=.065, right=.99, top=.88, bottom=.09)
series_audit, numeric_audit = [], []
for k, (site, year) in enumerate([('Jurong', 2019), ('Changling', 2020)]):
    ax = fig.add_subplot(gs[k, :2])
    d = continuous_series(site, year)
    one = d[d.lead == 1].set_index('date').sort_index()
    seven = d[d.lead == 7].set_index('date').sort_index()

    ec1 = daily[(daily.site == site) & (daily.fold == year) & (daily.lead == 1)].set_index('date').sort_index()
    ec7 = daily[(daily.site == site) & (daily.fold == year) & (daily.lead == 7)].set_index('date').sort_index()
    for ec, mine in [(ec1, one), (ec7, seven)]:
        m = mine.loc[ec.index]
        np.testing.assert_allclose(m.etc_fcst, ec.etc_fcst, rtol=0, atol=1e-6)
        np.testing.assert_allclose(m.etc_ref, ec.etc_ref, rtol=0, atol=1e-6)

    lo = pd.Timestamp(year, min(season_months[site]), 1)
    hi = pd.Timestamp(year, max(season_months[site]), 1) + pd.offsets.MonthEnd(0)
    cal = pd.date_range(lo, hi, freq='D')
    one = one.reindex(cal); seven = seven.reindex(cal)
    ref = one.etc_ref.combine_first(seven.etc_ref)
    both = one.etc_ref.notna() & seven.etc_ref.notna()
    assert np.allclose(one.etc_ref[both], seven.etc_ref[both], atol=1e-7)

    ecall = daily[(daily.site == site) & (daily.fold == year)]
    assert ecall.groupby('date').et_corr.nunique().max() == 1
    ec_pts = ecall.groupby('date').et_corr.first().reindex(cal)
    ax.plot(cal, ref, color='#777777', linestyle='--', linewidth=.8, zorder=2)
    ax.plot(cal, one.etc_fcst, color=SC[site], linewidth=1.0, zorder=3)
    ax.plot(cal, seven.etc_fcst, color=SC[site], linewidth=.8, linestyle=':', zorder=3)
    ax.plot(cal, ec_pts, color='black', linestyle='', marker='o', markersize=2.4, zorder=4)

    for values, color, marker in [(ref, '#777777', 's'), (one.etc_fcst, SC[site], 'o'), (seven.etc_fcst, SC[site], 'x')]:
        valid = values.notna(); iso = valid & ~valid.shift(1, fill_value=False) & ~valid.shift(-1, fill_value=False)
        ax.plot(values.index[iso], values[iso], color=color, linestyle='', marker=marker, markersize=1.8, markeredgewidth=.5)
    allv = pd.concat([ref, one.etc_fcst, seven.etc_fcst, ec_pts]).dropna()
    assert allv.min() >= 0 and allv.max() <= 12, allv.max()
    ax.set_ylabel(f'ET ({S.UNIT})'); ax.set_ylim(0, 12); ax.set_yticks(range(0, 13, 2)); ax.set_xlim(lo - pd.Timedelta(days=1), hi + pd.Timedelta(days=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')); ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.text(.01, .97, f'{site} {year}', transform=ax.transAxes, ha='left', va='top', fontsize=7.5)
    S.panel(ax, 'ab'[k], x=-.07, y=1.02, ha='left')
    series_audit.append(dict(site=site, year=year, season=f'{lo.date()}..{hi.date()}', calendar_days=len(cal),
                             lead1_forecast_days=int(one.etc_fcst.notna().sum()), lead7_forecast_days=int(seven.etc_fcst.notna().sum()),
                             reference_days=int(ref.notna().sum()), ec_points=int(ec_pts.notna().sum()),
                             lead1_missing_dates=[str(x.date()) for x in cal[one.etc_fcst.isna()]],
                             lead7_missing_dates=[str(x.date()) for x in cal[seven.etc_fcst.isna()]],
                             reference_missing_dates=[str(x.date()) for x in cal[ref.isna()]],
                             ec_dates_matched_to_saved_evaluation=dict(lead1=len(ec1), lead7=len(ec7), atol=1e-6)))

for j, (col, yl) in enumerate([('bias', f'Bias vs EC ET ({S.UNIT})'), ('rmse', f'RMSE vs EC ET ({S.UNIT})')]):
    ax = fig.add_subplot(gs[j, 2]); limits = []
    for site in SC:
        q = main[(main.site == site) & (main.comparison == 'Kc*ET0_fcst vs EC')].sort_values('lead')
        r = main[(main.site == site) & (main.comparison == 'Kc*ET0_obs vs EC')].sort_values('lead')
        assert q.lead.tolist() == r.lead.tolist() == list(range(1, 8)) and q.n.tolist() == r.n.tolist()
        for data, ls, fill in [(q, '-', SC[site]), (r, '--', 'white')]:
            line, = ax.plot(data.lead, data[col], color=SC[site], linestyle=ls, marker='o', markerfacecolor=fill,
                            markeredgewidth=.7, markersize=3, linewidth=1)
            np.testing.assert_array_equal(line.get_ydata(), data[col].to_numpy())
            numeric_audit.extend({'site': site, 'metric': col, 'lead': int(x.lead), 'comparison': x.comparison,
                                  'value': float(getattr(x, col)), 'n': int(x.n)} for x in data.itertuples())
            limits.extend(data[col])
    if col == 'bias': ax.axhline(0, color='#999999', linewidth=.4)
    low, high = min(limits), max(limits); pad = max((high - low) * .16, .025)
    ax.set_ylim(min(low - pad, -.25) if col == 'bias' else max(0, low - pad), max(high + pad, .62) if col == 'bias' else high + pad)
    ax.set_xticks(range(1, 8)); ax.set_xlim(.7, 7.3); ax.set_xlabel('Lead (d)'); ax.set_ylabel(yl)
    S.panel(ax, 'cd'[j], x=-.25, y=1.02, ha='left')

left = [Line2D([], [], color='black', marker='o', ls='', ms=2.5, label='EC ET'),
        Line2D([], [], color='#777777', ls='--', lw=.8, label=f'$K_\\mathrm{{c}}$ × observation-derived {S.ET0}'),
        Line2D([], [], color='#444444', lw=1, label='Forecast, lead 1'),
        Line2D([], [], color='#444444', ls=':', lw=1, label='Forecast, lead 7')]
fig.legend(handles=left, loc='upper left', bbox_to_anchor=(.05, 1.01), ncol=2, fontsize=6.5, columnspacing=1.4, handlelength=2)
right = [Line2D([], [], color=SC[s], lw=1, label=s) for s in SC] + [
    Line2D([], [], color='#444444', marker='o', ms=3, lw=1, label='Forecast'),
    Line2D([], [], color='#444444', ls='--', marker='o', mfc='white', ms=3, lw=1, label='Observation-driven estimate')]
fig.legend(handles=right, loc='upper right', bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=6.3, columnspacing=1.0, handlelength=2)
for ext in ['png', 'pdf']:
    fig.savefig(OUT / f'Fig10_ec_validation.{ext}', dpi=600, bbox_inches='tight', pad_inches=.03)
fig.savefig(AUD / 'Fig10_preview.png', dpi=190, bbox_inches='tight', pad_inches=.03)
plt.close(fig)
(AUD / 'ec_figure_audit.json').write_text(json.dumps(dict(
    change='(a)(b) forecasts and Kc×observed ET0 drawn over the full Kc-supported season; EC points only on retained dates; (c)(d) unchanged',
    kc_months=season_months, time_series=series_audit, metric_values_checked=len(numeric_audit),
    output_sha256={e: hashlib.sha256((OUT / f'Fig10_ec_validation.{e}').read_bytes()).hexdigest() for e in ['png', 'pdf']}),
    ensure_ascii=False, indent=1) + '\n')
print(json.dumps(series_audit, ensure_ascii=False)[:3000])
