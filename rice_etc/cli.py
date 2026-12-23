"""Seven-day forecasts for counties and cities in China.

  rice-etc forecast wuhan --lang en
  rice-etc forecast wuhan changsha --out fc.csv --lang en
  rice-etc update --file examples/places.txt --lang en
  rice-etc search wuhan --lang en
  rice-etc site --name demo --lat 30.3 --lon 112.2 --alt 30 --code 101200802 --lang en
  rice-etc json --input examples/example_messages.json --lang en

The default output language is Chinese.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import pandas as pd

from . import __version__, archive, service, weather_cn
from .features import Message
from .language import ZH
from .places import _prov

COLS = {"zh": ZH["columns"], "en": {}}
TEXT = {
    "zh": ZH["labels"],
    "en": dict(place="Place", station="station", zone="rice zone", kcst="Kc from station", km="km", issues="earlier issues available",
               model="model", full="lag-fusion model (current + earlier issues)",
               cur="current-issue model (run `update` daily to build the archive)",
               unit="Units are mm/d. ETc = Kc x ETo gives crop water requirements under adequate water supply. q05-q95 are quantiles.",
               saved="saved", unknown="share of unknown weather/wind texts")}


def _name(place, lang):
    if lang == "zh":
        return place.name
    if place.name_en:
        return place.name_en
    if place.station and getattr(place, "weather_code", ""):
        return place.weather_code
    return place.name


def _province(name, lang):
    return ZH["province_names"].get(_prov(name), name) if lang == "en" else name


def _header(df: pd.DataFrame, lang: str) -> str:
    t = TEXT[lang]
    p = df.attrs.get("place")
    lines = []
    if p is not None:
        lines.append(f"{t['place']}: {_name(p, lang)} {_province(p.province, lang)} ({p.lat:.2f}N, {p.lon:.2f}E, {p.alt:.0f} m) | {t['station']} {p.station or '-'} | "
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
        with open(a.file, encoding="utf-8") as stream:
            names.extend(line.strip() for line in stream if line.strip() and not line.startswith("#"))
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rice-etc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("forecast", "update"):
        s = sub.add_parser(name)
        s.add_argument("places", nargs="*", help="county or city names, e.g. wuhan changsha (Chinese names also work)")
        s.add_argument("--file", help="text file with one place per line")
        s.add_argument("--province", help="province in Chinese for ambiguous place names")
        s.add_argument("--lang", choices=["zh", "en"], default="zh")
        if name == "forecast":
            s.add_argument("--date", help="issue date YYYY-MM-DD of a saved forecast (implies --offline)")
            s.add_argument("--offline", action="store_true", help="use saved forecasts only, no download")
            s.add_argument("--kc-file", help="own crop coefficients: CSV with month, Kc[, season]")
            s.add_argument("--out", help="save the table (.csv or .json)")
    s = sub.add_parser("search")
    s.add_argument("name")
    s.add_argument("--lang", choices=["zh", "en"], default="zh")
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
            print(f"{_name(r, a.lang)}\t{_province(r.province, a.lang)}\tstation {r.station}\t{r.lat:.2f}N {r.lon:.2f}E {r.alt:.0f} m\t{r.climate_zone}")
        try:
            for h in weather_cn.search(a.name)[:10]:
                label = h["name_en"] or h["code"]
                if a.lang == "zh":
                    label = f"{h['name']}\t{label}"
                print(f"{label}\t{_province(h['province'], a.lang)}\tweather.com.cn {h['code']}")
        except Exception as e:
            print("weather.com.cn search failed:", e, file=sys.stderr)
        return 0

    if a.cmd == "update":
        failed = 0
        for n in _places(a):
            try:
                p = service.locate(n, a.province)
                d = service.update(p)
                print(f"{TEXT[a.lang]['saved']}: {_name(p, a.lang)} {d} -> {archive.home()}")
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
            df["place"] = _name(p, a.lang)
            print(_header(df, a.lang)); print(_show(df, a.lang)); print()
            tables.append(df)
    elif a.cmd == "site":
        p = service.custom_site(a.name, a.lat, a.lon, a.alt, a.code, a.zone)
        df = service.forecast(p, kc=service.read_kc(a.kc_file) if a.kc_file else None)
        df["place"] = _name(p, a.lang)
        print(_header(df, a.lang)); print(_show(df, a.lang))
        tables.append(df)
    elif a.cmd == "json":
        with open(a.input, encoding="utf-8") as stream:
            data = json.load(stream)
        for obj in data if isinstance(data, list) else [data]:
            s_ = obj["site"]
            if "name" in s_ and "lat" not in s_:
                p = service.locate(s_["name"], s_.get("province"))
            else:
                p = service.custom_site(s_.get("name", "site"), s_["lat"], s_["lon"], s_["alt"], "", s_.get("zone"))
            msgs = {date.fromisoformat(m["date"]): Message(m["weather"], m["high"], m["low"], m["wind"]) for m in obj["messages"]}
            df = service.forecaster().forecast(p.model_station(), date.fromisoformat(obj["issue_date"]), msgs, kc=p.kc)
            df.insert(0, "place", _name(p, a.lang))
            df.attrs.update(place=p)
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
