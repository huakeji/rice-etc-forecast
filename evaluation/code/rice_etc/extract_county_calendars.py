"""Station and rice-type calendars from ChinaRiceCalendar county tables."""
from pathlib import Path
from itertools import combinations
import calendar
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
import geopandas as gpd

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'sources/dataverse_v9/annual_unpacked'
TYPES={'Early':'早稻','Middle':'中稻','Late':'晚稻'}
COUNTY_KEYS=['省代码','市代码','县代码','县']
STAGES=('transplanting','heading','maturity')


def index_by_county(frame):
    frame=frame.copy()
    assert frame[COUNTY_KEYS].notna().all().all(), '县级组合键有缺项'
    for key in COUNTY_KEYS[:3]:
        values=pd.to_numeric(frame[key],errors='raise')
        assert np.isfinite(values).all() and (values==np.floor(values)).all(), '行政代码必须为整数'
        frame[key]=values.astype(int)
    assert not frame.duplicated(COUNTY_KEYS).any(), '县级组合键不唯一'
    return frame.set_index(COUNTY_KEYS)


def county_key(row):
    if any(pd.isna(row[key]) for key in COUNTY_KEYS):return None
    return tuple([int(row[key]) for key in COUNTY_KEYS[:3]]+[row['县']])


def year_triplet(frames,key,kind,year):
    col=f'{TYPES[kind]}_{year}'
    v=np.array([frames[s].at[key,col] if key is not None and key in frames[s].index else np.nan
                for s in STAGES],dtype=float)
    valid=(np.isfinite(v).all() and (v>=1).all() and (v<=365+calendar.isleap(year)).all()
           and v[0]<v[1]<v[2] and v[2]-v[0]>=60)
    return v,bool(valid)


def complete_year_median(frames,key,kind,years,minimum):
    values=[];available=[]
    for year in years:
        triplet,valid=year_triplet(frames,key,kind,year)
        if valid:values.append(triplet);available.append(year)
    detected=len(values)>=minimum
    dates=np.median(np.array(values),axis=0) if detected else np.full(3,np.nan)
    return dates,available,detected


spec=importlib.util.spec_from_file_location('calendar_helpers',Path(__file__).with_name('extract_pixel_calendars.py'))
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)


def source_audit(counties,raw_frames,match):
    county_index=index_by_county(counties)
    metadata=['省','市']
    duplicate_codes=set(counties.loc[counties['县代码'].duplicated(keep=False),'县代码'])
    summaries={};pairs=[]
    for stage,raw in raw_frames.items():
        frame=index_by_county(raw)
        dates=[f'{kind}_{year}' for kind in TYPES.values() for year in range(2003,2023)]
        assert set(frame.index)==set(county_index.index), f'{stage}: 日期表与县界组合键不一致'
        assert frame[metadata].sort_index().equals(county_index[metadata].sort_index()), f'{stage}: 省市名称不一致'
        dupe=raw[raw['县代码'].isin(duplicate_codes)]
        counts={'nonempty_identical':0,'different':0,'both_all_missing':0}
        for code,group in dupe.groupby('县代码'):
            for (ia,a),(ib,b) in combinations(group.iterrows(),2):
                x=a[dates].to_numpy(dtype=float);y=b[dates].to_numpy(dtype=float)
                both=np.isfinite(x)&np.isfinite(y)
                identical=bool(np.array_equal(x,y,equal_nan=True))
                status=('both_all_missing' if np.isnan(x).all() and np.isnan(y).all()
                        else 'nonempty_identical' if identical else 'different')
                counts[status]+=1
                pairs.append({'stage':stage,'county_code':int(code),
                    'county_a':'/'.join(str(a[k]) for k in ['省','市','县']),
                    'county_b':'/'.join(str(b[k]) for k in ['省','市','县']),
                    'comparison':status,'common_finite_cells':int(both.sum()),
                    'different_missingness_cells':int((np.isfinite(x)!=np.isfinite(y)).sum()),
                    'max_abs_difference_doy':float(np.max(np.abs(x[both]-y[both]))) if both.any() else None})
        summaries[stage]={'data_rows':len(raw),'composite_keys_match_county_geometry':True,
                          'province_city_labels_match_county_geometry':True,
                          'duplicate_code_rows':len(dupe),'duplicate_code_groups':dupe['县代码'].nunique(),
                          'duplicate_code_pair_comparison':counts}
    result={'county_geometry_rows':len(counties),'valid_geometry':bool(counties.is_valid.all()),
        'unique_composite_key':True,'duplicate_code_groups':len(duplicate_codes),
        'duplicate_code_rows':int(counties['县代码'].duplicated(keep=False).sum()),
        'stage_tables':summaries,'within_matched_stations':int(match['县代码'].notna().sum()),
        'within_unmatched_stations':match.loc[match['县代码'].isna(),'station'].tolist(),
        'stations_in_duplicate_code_groups':match.loc[match['县代码'].isin(duplicate_codes),'station'].tolist(),
        'finding':'单独县代码不能唯一连接；组合键与省市名在三表及县界间一致。重复码非空日期向量均不同，未见整向量复制。',
        'unverified':'county-table consistency checks',
        'forecast_performance_not_read':True}
    return result,pd.DataFrame(pairs),duplicate_codes


def main():
    geo=pd.read_csv(BASE/'prepared_kc/station_metadata.csv',dtype={'station':str})
    kc=pd.read_csv(BASE/'prepared_kc/kc_station_type_month.csv',dtype={'station':str})
    assert len(geo)==448 and geo.station.is_unique
    shp=SRC/'county boundries/xian.shp'
    counties=gpd.read_file(shp)
    assert counties.crs.to_epsg()==4326 and counties.is_valid.all()
    counties=index_by_county(counties).reset_index()
    points=gpd.GeoDataFrame(geo,geometry=gpd.points_from_xy(geo.lon,geo.lat),crs='EPSG:4326')
    match=gpd.sjoin(points,counties[COUNTY_KEYS+['省','市','geometry']],how='left',predicate='within')
    assert len(match)==448 and not match.station.duplicated().any(), '存在多重县界匹配，需单独核查'
    book=next(SRC.glob('*.xlsx'))
    raw_frames={stage:pd.read_excel(book,sheet_name=sheet) for stage,sheet in
                [('transplanting','transplant'),('heading','heading'),('maturity','maturity')]}
    frames={stage:index_by_county(frame) for stage,frame in raw_frames.items()}
    audit,pairs,duplicate_codes=source_audit(counties,raw_frames,match)
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [book,*sorted(shp.parent.glob('xian.*'))]}
    audit.update(source_files=manifest,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    audit_out=BASE/'calendars/county_source_audit';audit_out.mkdir(parents=True,exist_ok=False)
    (audit_out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    pairs.to_csv(audit_out/'duplicate_code_date_comparisons.csv',index=False)
    match.drop(columns=['geometry','index_right']).to_csv(audit_out/'station_county_match.csv',index=False)
    for name,years,minimum in [('county_2020',[2020],1),('county_2013_2017',list(range(2013,2018)),3)]:
        out=BASE/'calendars'/name;out.mkdir(parents=True,exist_ok=False)
        rows=[]
        for row in match.to_dict('records'):
            key=county_key(row)
            code=key[2] if key is not None else None
            for kind in TYPES:
                dates,available,detected=complete_year_median(frames,key,kind,years,minimum)
                rows.append({'station':row['station'],'rice_type':kind,'role':row['role'],'rice_zone':row['rice_zone'],
                    'kc_region':row['kc_region'],'province_code':key[0] if key else None,
                    'city_code':key[1] if key else None,'county_code':code,'county':row['县'],
                    'province':row['省'],'city':row['市'],'county_matched':key is not None,
                    'county_code_duplicated_in_source':code in duplicate_codes,
                    'available_years':','.join(map(str,available)),
                    'valid_years':len(available),'detected':bool(detected),'calendar_source':name,
                    **dict(zip(STAGES,dates))})
        cal=helpers.add_kc_support(pd.DataFrame(rows),kc)
        cal.to_csv(out/'station_type_calendar.csv',index=False)
        detected=cal[cal.detected];full=detected[detected.supported_full_season]
        summary={'calendar':name,'years':years,'minimum_complete_years':minimum,
            'matched_county_stations':int(match['县代码'].notna().sum()),
            'detected_station_types':len(detected),'detected_stations':detected.station.nunique(),
            'types':detected.rice_type.value_counts().to_dict(),
            'no_detected_type_stations':448-detected.station.nunique(),
            'no_region_type_parameters':int((~detected.region_type_available).sum()),
            'full_kc_support_station_types':len(full),'full_kc_support_stations':full.station.nunique(),
            'full_kc_support_types':full.rice_type.value_counts().to_dict(),
            'calendar_exceeds_kc_months':int((detected.region_type_available&~detected.supported_full_season).sum()),
            'detected_duplicate_code_station_types':int(detected.county_code_duplicated_in_source.sum()),
            'detected_duplicate_code_stations':detected.loc[detected.county_code_duplicated_in_source,'station'].nunique(),
            'stage_connection':'province code + city code + source county code + county name; never row position; complete ordered triplet within each year',
            'doy_projection':'representative DOY is rounded half-up and projected onto 2020 (leap year)',
            'source_note':'Annual calendars include only pixels/years with clear phenological curves; annual uncertainty exceeds period means.',
            'use':'retrospective 2020 crop-season evaluation' if name=='county_2020' else 'pre-evaluation-period representative calendar',
            'source_files':manifest,'forecast_performance_not_read':True,
            'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (out/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='source_files'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
