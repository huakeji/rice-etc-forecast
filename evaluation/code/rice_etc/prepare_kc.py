"""Monthly rice crop coefficients by station, rice type and month."""
from pathlib import Path
import hashlib
import json
import math
import re
import sqlite3
import numpy as np
import pandas as pd
import openpyxl

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
UP = Path('KC_SOURCE_DIR')
DB = ROOT/'data/db/rice_rl_data.db'
TYPES = {'Early':'早稻','Middle':'中稻','Late':'晚稻'}
U2 = 4.87/math.log(67.8*10-5.42)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
    out = {}
    for ws in wb:
        rows = list(ws.values)
        months = [(c,int(v[:-1])) for c,v in enumerate(rows[0])
                  if isinstance(v,str) and re.fullmatch(r'\d+月',v)]
        label = next(i for i,r in enumerate(rows) if len(r)>2 and r[2]=='T修正')
        for c,m in months:
            coefficients = [float(rows[label+1][c+k]) for k in range(5)]
            reference = [float(rows[label+3][c+k]) for k in range(5)]
            out[(ws.title,m)] = dict(zip(['d','b','c','a','h'],coefficients),
                                    **dict(zip(['Kc','T0','RH0','DT0','U0'],reference)))
    wb.close()
    return out


def formula(p, row):
    return p['Kc']+(p['a']*(row.W*U2-p['U0'])+p['b']*(row.RH-p['RH0'])+
        p['c']*(row.DT-p['DT0'])+p['d']*(row.T-p['T0']))*(p['h']/3)**.3


def main():
    out = BASE/'prepared_kc'
    out.mkdir(parents=True,exist_ok=False)
    paths = {'roles': ROOT/'reports/rice448/lists/station_roles.csv',
             'mapping':UP/'分析/kc_站点对接.csv', 'product':UP/'分析/kc_站点逐月_新.csv',
             'old_final':UP/'分析/kc_全站逐月.csv','parameters':UP/'资料_Kc/kc_parameters.xlsx'}
    identities = {k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}
    roles = pd.read_csv(paths['roles'],dtype={'station':str})
    mapping = pd.read_csv(paths['mapping'],dtype={'station_code':str})
    old = pd.read_csv(paths['old_final'],dtype={'station_code':str})
    product = pd.read_csv(paths['product'],dtype={'station_code':str})
    assert not roles.station.duplicated().any() and len(roles)==448
    geo = roles.merge(mapping, left_on='station',right_on='station_code',validate='1:1',suffixes=('','_legacy'))
    assert len(geo)==448
    region = old[['station_code','sheet']].drop_duplicates()
    assert not region.station_code.duplicated().any()
    geo = geo.merge(region.rename(columns={'sheet':'old_sheet'}),on='station_code',validate='1:1')
    geo['kc_region'] = geo.old_sheet.str[:2]
    keep = ['station','rice_zone','role','lat','lon','altitude_m','kc_region','old_sheet','covered']
    geo[keep].to_csv(out/'station_metadata.csv',index=False)
    par = parameters(paths['parameters'])
    pindex = product.set_index(['station_code','sheet','month']).Kc
    assert pindex.index.is_unique
    con = sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    met_cache = {}
    met_notes = []
    def climate(station):
        if station not in met_cache:
            q = '''SELECT CAST(substr(date,6,2) AS INTEGER) AS month,
                   avg(t_mean) AS T, avg(rh) AS RH, avg(sunshine_hours) AS DT,
                   avg(wind10) AS W, min(date) AS first_date, max(date) AS last_date,
                   count(*) AS days, count(t_mean) AS valid_T, count(rh) AS valid_RH,
                   count(sunshine_hours) AS valid_DT, count(wind10) AS valid_W
                   FROM historical_weather_daily
                   WHERE station_code IN (?,?) AND date < '2018-01-01'
                   GROUP BY month ORDER BY month'''
            d = pd.read_sql_query(q,con,params=(station,station+'.0'))
            valid = len(d)==12 and np.isfinite(d[['T','RH','DT','W']].to_numpy()).all()
            met_notes.append({'station':station,'months':len(d),'complete_finite':bool(valid),
                'first_date':d.first_date.min() if len(d) else None,
                'last_date':d.last_date.max() if len(d) else None,
                'minimum_valid_days_per_variable_month':int(d[['valid_T','valid_RH','valid_DT','valid_W']].min().min()) if len(d) else 0})
            if not valid:
                raise ValueError(f'2018年前本站气候不完整，不自动使用测试年份: {station}')
            met_cache[station] = {int(r.month):r for r in d.itertuples(index=False)}
        return met_cache[station]
    rows, unsupported = [], []
    for station in geo.itertuples(index=False):
        for kind,suffix in TYPES.items():
            sheet = station.kc_region+suffix
            months = sorted(m for s,m in par if s==sheet)
            if not months:
                unsupported.append({'station':station.station,'rice_type':kind,'kc_region':station.kc_region,'reason':'no_region_type_parameters'})
                continue
            values = {}
            methods = {}
            for m in months:
                key = (station.station,sheet,m)
                if key in pindex.index:
                    values[m] = float(pindex.loc[key]);methods[m]='station_parameters'
                else:
                    values[m] = float(formula(par[(sheet,m)],climate(station.station)[m]))
                    methods[m]='station_climate_pre2018'
                assert np.isfinite(values[m]) and values[m]>0, (key,values[m])
            for m in range(1,13):
                src = min(months,key=lambda x:(abs(x-m),x))
                rows.append({'station':station.station,'rice_type':kind,'sheet':sheet,'month':m,
                             'month_source':src,'month_supported':m==src,'Kc':values[src],'method':methods[src]})
    con.close()
    result = pd.DataFrame(rows)
    assert not result.duplicated(['station','rice_type','month']).any()
    result.to_csv(out/'kc_station_type_month.csv',index=False)
    pd.DataFrame(unsupported).to_csv(out/'unsupported_region_types.csv',index=False)
    pd.DataFrame(met_notes).to_csv(out/'climate_coverage.csv',index=False)

    reference = old[old.station_code.isin(roles.station)].copy()
    reference['rice_type']=reference.sheet.str[2:].map({v:k for k,v in TYPES.items()})
    merged = reference.merge(result,left_on=['station_code','rice_type','month'],right_on=['station','rice_type','month'],validate='1:1',suffixes=('_old','_new'))
    assert len(merged)==5376
    differences = np.abs(merged.Kc_old-merged.Kc_new)
    audit = {'rows':len(result),'stations':result.station.nunique(),
             'station_types':len(result[['station','rice_type']].drop_duplicates()),
             'types':result[['station','rice_type']].drop_duplicates().rice_type.value_counts().to_dict(),
             'unsupported_region_types':len(unsupported),'climate_stations':len(met_cache),
             'base_max_abs_difference':float(differences.max()),
             'base_exact_to_1e_10':bool((differences<1e-10).all()),
             'month_source_matches':bool((merged.month_src==merged.month_source).all()),
             'kc_min':float(result.Kc.min()),'kc_max':float(result.Kc.max()),
             'sources':identities,'database_read_only':str(DB),
             'climate_rule':'all available records before 2018, all twelve months finite; no future-year fallback',
             'unsupported_month_rule':'month_source records nearest existing month; main evaluation policy is frozen separately',
             'code_sha256':sha(Path(__file__))}
    assert audit['base_exact_to_1e_10'], audit['base_max_abs_difference']
    assert audit['month_source_matches']
    assert all(sha(Path(v['path']))==v['sha256'] for v in identities.values())
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in audit.items() if k not in ('sources','database_read_only')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
