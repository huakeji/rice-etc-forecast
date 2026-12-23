"""Fig. S3, monthly crop coefficients."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_style as S
S.setup()
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('PROJECT_ROOT')
W = ROOT / 'rice_seasons'
TYPES = ['Early', 'Middle', 'Late']
COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
cal = pd.read_csv(W / 'calendars/pixels_2013_2017/station_type_calendar.csv', dtype={'station': str})
kc = pd.read_csv(W / 'prepared_kc/kc_station_type_month.csv', dtype={'station': str})
selected = cal[cal.detected & cal.region_type_available]
records = []
for row in selected.itertuples():
    start = int(np.floor(row.transplanting + .5)); end = int(np.floor(row.maturity + .5))
    months = pd.date_range(pd.Timestamp('2020-01-01') + pd.Timedelta(days=start - 1), periods=end - start + 1).month.unique()
    d = kc[(kc.station == row.station) & (kc.rice_type == row.rice_type) & kc.month_supported & kc.month.isin(months)]
    records.append(d[['station', 'rice_type', 'month', 'Kc']])
used = pd.concat(records, ignore_index=True)
assert not used.duplicated(['station', 'rice_type', 'month']).any()
summary = used.groupby(['rice_type', 'month']).Kc.agg(median='median', q25=lambda x: x.quantile(.25),
                                                     q75=lambda x: x.quantile(.75), stations='size').reset_index()
summary.to_csv(HERE.parent / 'audit' / 'figS3_kc_monthly_values.csv', index=False)
fig, axes = plt.subplots(1, 3, figsize=(S.W2, 58 * S.MM), sharey=True)
for i, (kind, color, ax) in enumerate(zip(TYPES, COLORS, axes)):
    d = summary[summary.rice_type == kind].sort_values('month'); n = used.loc[used.rice_type == kind, 'station'].nunique()
    ax.fill_between(d.month, d.q25, d.q75, color=color, alpha=.15, lw=0)
    ax.plot(d.month, d['median'], color=color, lw=1.3, marker=['o', 's', '^'][i], ms=4)
    ax.set_title(f'{kind} rice (n = {n})', fontsize=7.5, pad=4)
    ax.set_xticks(d.month, [str(int(x)) for x in d.month]); ax.set_xlabel('Month')
    ax.set_ylim(.5, 1.7); ax.grid(axis='y', color='#e7e7e7', lw=.5); ax.set_axisbelow(True)
    S.panel(ax, 'abc'[i], x=-.04 if i else -.16, y=1.02, ha='left')
axes[0].set_ylabel(r'Crop coefficient, $K_\mathrm{c}$')
fig.subplots_adjust(wspace=.14, bottom=.19, left=.07, right=.99, top=.9)
S.save(fig, 'FigS3_kc_monthly')
