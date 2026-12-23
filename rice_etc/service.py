"""One-call forecasts for a county or city: find the place, download today's public forecast from weather.com.cn,
add the saved earlier issues, and return the seven-day ETo and rice ETc forecast."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from . import archive, weather_cn
from .places import Place, Places
from .language import ZH
from .predict import Forecaster

_places: Places | None = None
_fc: Forecaster | None = None


def places() -> Places:
    global _places
    if _places is None:
        _places = Places()
    return _places


def forecaster() -> Forecaster:
    global _fc
    if _fc is None:
        _fc = Forecaster()
    return _fc


def _codes() -> dict:
    p = archive.home() / "codes.json"
    try:
        c = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except ValueError:
        return {}   # damaged cache: looked up again
    return {k: v for k, v in c.items() if isinstance(v, str) and weather_cn.CODE_RE.fullmatch(v)} if isinstance(c, dict) else {}


def _save_code(key: str, code: str) -> None:
    if not weather_cn.CODE_RE.fullmatch(code):
        return
    c = _codes()
    c[key] = code
    p = archive.home() / "codes.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def weather_code(place: Place, online: bool = True) -> str:
    """weather.com.cn location code of a place (looked up once online, then cached). online=False uses the
    cache only."""
    key = f"{place.province}/{place.name}"
    if place.weather_code:
        if not weather_cn.CODE_RE.fullmatch(place.weather_code):
            raise ValueError(f"not a weather.com.cn location code: {place.weather_code!r}")
        return place.weather_code
    if key in _codes():
        return _codes()[key]
    if not online:
        raise LookupError(f"no cached weather.com.cn code for {place.name}; run `rice-etc update {place.name}` first")
    hits = []
    for q in (place.name, place.name_en):   # the Chinese-name search of weather.com.cn misses some cities; pinyin as fallback
        if q and not hits:
            hits = [h for h in weather_cn.search(q) if h["name"] == place.name and h["province"].startswith(place.province[:2])]
    if not hits:
        raise LookupError(f"no weather.com.cn location found for {place.name} ({place.province})")
    _save_code(key, hits[0]["code"])
    return hits[0]["code"]


def locate(name: str, province: str | None = None, online: bool = True) -> Place:
    """Chinese name of a county or city (with or without an administrative suffix), or its pinyin (e.g. "jiangling").
    online=False resolves from the station list and the local cache only."""
    P = places()
    try:
        return P.resolve(name, province)
    except KeyError:
        pass
    if not online:
        from .places import _prov, _strip
        sc = _seat_cache()
        keys = [k for k in sc if k.split("/")[-1] in (name, _strip(name)) and (not province or k.startswith(_prov(province) + "/"))]
        if len(keys) > 1:
            raise LookupError(f"{name} is ambiguous in the local cache: {', '.join(keys)}; give the province")
        cached = sc.get(keys[0]) if keys else None
        if cached:
            name = keys[0].split("/")[-1]
            p = P.resolve(cached["seat"], cached["province"])
            p.notes.append(dict(zh=ZH["notes"]["seat"].format(name, p.name),
                                en=f"Using the coordinates, elevation and climate zone of {p.name_en} station ({p.station})."))
            p.name, p.weather_code, p.name_en = name, cached["code"], cached.get("name_en", "")
            return p
        raise KeyError(f"{name}: not in the station list (offline)")
    hits = weather_cn.search(name)
    if not hits:
        from .places import _strip
        hits = weather_cn.search(_strip(name))
    if province:
        from .places import _prov
        hits = [h for h in hits if _prov(h["province"]) == _prov(province)]
    for h in hits:
        try:
            p = P.resolve(h["name"], h["province"])
            p.weather_code = h["code"]
            _save_code(f"{p.province}/{p.name}", h["code"])
            return p
        except (KeyError, LookupError):
            continue
    for h in hits:   # a county without its own station: use the station of its prefecture seat (code ending in 01)
        for seat in weather_cn.search(h["code"][:7] + "01"):
            try:
                p = P.resolve(seat["name"], seat["province"])
            except (KeyError, LookupError):
                continue
            p.notes.append(dict(zh=ZH["notes"]["seat"].format(h['name'], p.name),
                                en=f"Using the coordinates, elevation and climate zone of {p.name_en} station ({p.station})."))
            _save_seat(h["name"], p.name, p.province, h["code"], h.get("name_en", ""))
            p.name_en = h.get("name_en", "")
            p.name, p.weather_code = h["name"], h["code"]
            return p
    raise KeyError(f"{name}: not in the station list; give the coordinates with --lat --lon --alt and a weather.com.cn code with --code")


def _seat_cache() -> dict:
    p = archive.home() / "seats.json"
    try:
        c = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return c if isinstance(c, dict) else {}
    except ValueError:
        return {}


def _save_seat(county: str, seat: str, province: str, code: str, name_en: str = "") -> None:
    from .places import _prov
    c = _seat_cache()
    c[f"{_prov(province)}/{county}"] = dict(seat=seat, province=province, code=code, name_en=name_en)
    p = archive.home() / "seats.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def custom_site(name: str, lat: float, lon: float, alt: float, code: str, climate_zone: str | None = None) -> Place:
    """A site outside the station list: its rice zone, climate zone and Kc come from the nearest rice station."""
    return places().make(name, "", lat, lon, alt, climate_zone, "", code)


def read_kc(path: str | Path) -> dict:
    """CSV with columns month, Kc and optionally season (1 = crop season) -> {month: (Kc, season)}."""
    k = pd.read_csv(path)
    return {int(r.month): (float(r.Kc), int(getattr(r, "season", 1))) for r in k.itertuples()}


def update(place: Place, issue: date | None = None) -> date:
    """Download and save today's forecast of a place."""
    code = weather_code(place)
    issue, msg = weather_cn.fetch_message(code, issue)
    archive.save(code, issue, msg)
    if len(msg.weather) < 15:
        place.notes.append(dict(zh=ZH["notes"]["seven"],
                                en="15-day page unavailable. Saved days 1 to 7."))
    return issue


def forecast(place: Place, issue: date | None = None, download: bool = True, kc: dict | None = None) -> pd.DataFrame:
    """Seven-day forecast of a place for an issue date (default: today, downloaded now)."""
    code = weather_code(place, online=download)
    if download:
        issue = update(place, issue)
    issue = issue or weather_cn.china_today()
    msgs = archive.window(code, issue)
    if issue not in msgs:
        raise FileNotFoundError(f"no saved forecast of {place.name} for {issue}; run without --offline or `rice-etc update` first")
    out = forecaster().forecast(place.model_station(), issue, msgs, kc=place.kc if kc is None else kc)
    out.insert(0, "place", place.name)
    out.attrs.update(place=place)
    return out
