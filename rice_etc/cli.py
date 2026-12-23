"""Command line / 命令行.

  rice-etc forecast 江陵                  seven-day forecast for a county or city (downloads today's forecast)
  rice-etc forecast 江陵 武汉 --out fc.csv several places, saved as CSV
  rice-etc update --file places.txt       download and save today's forecasts only (run daily, e.g. from cron)
  rice-etc search jiangling               look up places and weather.com.cn codes
  rice-etc site --name 示范区 --lat 30.3 --lon 112.2 --alt 30 --code 101200802
                                        a site outside the station list
  rice-etc json --input messages.json     forecasts from your own messages (no download)
Add --lang en for English output (default: Chinese).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import pandas as pd

from . import __version__, archive, service, weather_cn
from .features import Message, Station

COLS = {"zh": {"place": "地点", "issue_date": "发布日期", "lead": "预见期(天)", "valid_date": "预报日期", "eto": "ET0", "kc": "Kc",
               "rice_season": "水稻季", "etc": "ETc"},
        "en": {}}
TEXT = {
    "zh": dict(place="地点", station="代表站", zone="稻作区", kcst="Kc 取自", km="公里", issues="可用往期报文", model="模型",
               full="滞后融合模型（当期 + 往期报文）", cur="当期报文模型（尚无往期报文；每天运行 update 可提高精度）",
               unit="单位：mm/d；ETc = Kc × ET0，为充分供水条件下的水稻需水量，不是灌水量；q05–q95 为 5%–95% 分位数。",
               saved="已保存", unknown="未登录的天气/风力文字比例"),
    "en": dict(place="Place", station="station", zone="rice zone", kcst="Kc from station", km="km", issues="earlier issues available",
               model="model", full="lag-fusion model (current + earlier issues)",
               cur="current-issue model (no earlier issue yet; run `update` daily for better accuracy)",
               unit="Units mm/d; ETc = Kc x ET0 is the requirement of a well-watered rice crop, not an irrigation amount; q05-q95 are quantiles.",
               saved="saved", unknown="share of unknown weather/wind texts")}


def _header(df: pd.DataFrame, lang: str) -> str:
    t = TEXT[lang]
    p = df.attrs.get("place")
    lines = []
    if p is not None:
        lines.append(f"{t['place']}: {p.name} {p.province} ({p.lat:.2f}N, {p.lon:.2f}E, {p.alt:.0f} m) | {t['station']} {p.station or '-'} | "
                     f"{t['zone']} {p.rice_zone} | {t['kcst']} {p.kc_station} ({p.kc_distance_km:.0f} {t['km']})")
        lines += [f"  ! {n[lang] if isinstance(n, dict) else n}" for n in p.notes]
    lines.append(f"{t['issues']}: {df.attrs.get('earlier_issues', 0)}/6 | {t['model']}: "
                 f"{t['full'] if df.attrs.get('model') == 'transformer_lag' else t['cur']}")
    if df.attrs.get("unknown_text_share", 0) > 0.2:
        lines.append(f"  ! {t['unknown']}: {df.attrs['unknown_text_share']:.0%}")
    return "\n".join(lines)


def _show(df: pd.DataFrame, lang: str) -> str:
    return df.rename(columns=COLS[lang]).to_string(index=False, na_rep="-")


def _places(a) -> list:
    names = list(a.places or [])
    if getattr(a, "file", None):
        names += [l.strip() for l in open(a.file, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rice-etc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("forecast", "update"):
        s = sub.add_parser(name)
        s.add_argument("places", nargs="*", help="county or city names, e.g. 江陵 武汉 (pinyin also works)")
        s.add_argument("--file", help="text file with one place per line")
        s.add_argument("--province", help="province, if a name is ambiguous (e.g. 湖北)")
        s.add_argument("--lang", choices=["zh", "en"], default="zh")
        if name == "forecast":
            s.add_argument("--date", help="issue date YYYY-MM-DD of a saved forecast (implies --offline)")
            s.add_argument("--offline", action="store_true", help="use saved forecasts only, no download")
            s.add_argument("--kc-file", help="own crop coefficients: CSV with month, Kc[, season]")
            s.add_argument("--out", help="save the table (.csv or .json)")
    s = sub.add_parser("search")
    s.add_argument("name")
    s = sub.add_parser("site")
    for k in ("name", "code"):
        s.add_argument(f"--{k}", required=True)
    for k in ("lat", "lon", "alt"):
        s.add_argument(f"--{k}", type=float, required=True)
    s.add_argument("--zone", help="climate-zone token (CC, SC, NC, NEC, NWC, QTP); default: nearest rice station")
    s.add_argument("--kc-file")
    s.add_argument("--out")
    s.add_argument("--lang", choices=["zh", "en"], default="zh")
    s = sub.add_parser("json")
    s.add_argument("--input", required=True)
    s.add_argument("--out")
    s.add_argument("--lang", choices=["zh", "en"], default="zh")
    a = ap.parse_args(argv)

    if a.cmd == "search":
        local = service.places().candidates(a.name)
        for r in local.itertuples():
            print(f"{r.name}\t{r.province}\tstation {r.station}\t{r.lat:.2f}N {r.lon:.2f}E {r.alt:.0f} m\t{r.climate_zone}")
        try:
            for h in weather_cn.search(a.name)[:10]:
                print(f"{h['name']}\t{h['name_en']}\t{h['province']}\tweather.com.cn {h['code']}")
        except Exception as e:
            print("weather.com.cn search failed:", e, file=sys.stderr)
        return 0

    if a.cmd == "update":
        failed = 0
        for n in _places(a):
            try:
                p = service.locate(n, a.province)
                d = service.update(p)
                print(f"{TEXT[a.lang]['saved']}: {p.name} {d} -> {archive.home()}")
                for note in p.notes:
                    print(f"  ! {note[a.lang] if isinstance(note, dict) else note}")
            except Exception as e:
                failed += 1
                print(f"{n}: {e}", file=sys.stderr)
        return 1 if failed else 0

    tables = []
    failed = 0
    if a.cmd == "forecast":
        issue = date.fromisoformat(a.date) if a.date else None
        kc = service.read_kc(a.kc_file) if a.kc_file else None
        offline = bool(a.offline or a.date)
        for n in _places(a):
            try:
                p = service.locate(n, a.province, online=not offline)
                df = service.forecast(p, issue, download=not offline, kc=kc)
            except Exception as e:
                failed += 1
                print(f"{n}: {e}", file=sys.stderr)
                continue
            print(_header(df, a.lang)); print(_show(df, a.lang)); print()
            tables.append(df)
    elif a.cmd == "site":
        p = service.custom_site(a.name, a.lat, a.lon, a.alt, a.code, a.zone)
        df = service.forecast(p, kc=service.read_kc(a.kc_file) if a.kc_file else None)
        print(_header(df, a.lang)); print(_show(df, a.lang))
        tables.append(df)
    elif a.cmd == "json":
        data = json.load(open(a.input, encoding="utf-8"))
        for obj in data if isinstance(data, list) else [data]:
            s_ = obj["site"]
            if "name" in s_ and "lat" not in s_:
                p = service.locate(s_["name"], s_.get("province"))
            else:
                p = service.custom_site(s_.get("name", "site"), s_["lat"], s_["lon"], s_["alt"], "", s_.get("zone"))
            msgs = {date.fromisoformat(m["date"]): Message(m["weather"], m["high"], m["low"], m["wind"]) for m in obj["messages"]}
            df = service.forecaster().forecast(p.model_station(), date.fromisoformat(obj["issue_date"]), msgs, kc=p.kc)
            df.insert(0, "place", p.name); df.attrs.update(place=p)
            print(_header(df, a.lang)); print(_show(df, a.lang)); print()
            tables.append(df)
    if tables:
        print(TEXT[a.lang]["unit"])
        if getattr(a, "out", None):
            out = pd.concat(tables, ignore_index=True)
            if a.out.endswith(".json"):
                out.to_json(a.out, orient="records", force_ascii=False, indent=1)
            else:
                out.to_csv(a.out, index=False, encoding="utf-8-sig")
    return 1 if failed or not tables else 0


if __name__ == "__main__":
    sys.exit(main())
