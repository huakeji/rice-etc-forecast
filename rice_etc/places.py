"""Places (counties and cities) and their model settings.

`data/places.csv` lists 2311 national meteorological stations of China with the county or city they represent (and its
pinyin, used to look up the weather.com.cn code when the Chinese name search fails),
coordinates, altitude and climate-zone token (blank where not assigned; the nearest rice station's zone is then used). `data/rice_stations.csv` marks the 448 rice stations of the six rice
zones (first-level rice cropping regions of Mei et al., 1988) and `data/kc_station_month.csv` gives their monthly rice crop coefficients. A place takes its coordinates,
altitude and climate zone from its own station, and its rice zone and crop coefficients from the nearest rice station
(the station itself where the place is a rice station).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .features import Station

DATA = Path(__file__).resolve().parent / "data"
MODEL_ZONES = {"CC", "SC", "NC", "NEC", "NWC", "QTP"}   # climate zones represented in training
RICE_ZONES = {"R1": "South China 华南", "R2": "Central China 华中", "R3": "Southwest Plateau 西南高原",
              "R4": "North China 华北", "R5": "Northeast China 东北", "R6": "Northwest China 西北"}   # rice cropping regions, Mei et al. (1988)
FAR_KM = 150.0


@dataclass
class Place:
    name: str
    province: str
    lat: float
    lon: float
    alt: float
    climate_zone: str
    rice_zone: str
    kc_station: str
    kc_distance_km: float
    station: str = ""
    weather_code: str = ""
    name_en: str = ""
    kc: dict = field(default_factory=dict)    # month -> (Kc, rice-season flag)
    notes: list = field(default_factory=list)   # [{'zh': ..., 'en': ...}]

    def model_station(self) -> Station:
        return Station(self.station or self.name, self.lat, self.lon, self.alt, self.climate_zone)


def _km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(a))


def _prov(name: str) -> str:
    n = re.sub(r"\s+", "", str(name or ""))
    for suf in ("壮族自治区", "回族自治区", "维吾尔自治区", "自治区", "特别行政区", "省", "市"):
        if n.endswith(suf) and len(n) > len(suf):
            return n[: -len(suf)]
    return n


def _strip(name: str) -> str:
    n = re.sub(r"\s+", "", str(name))
    for suf in ("特别行政区", "自治县", "自治州", "地区", "新区", "市", "县", "区", "旗"):
        if len(n) > len(suf) and n.endswith(suf):
            return n[: -len(suf)]
    return n


class Places:
    def __init__(self, data_dir: str | Path = DATA):
        d = Path(data_dir)
        self.places = pd.read_csv(d / "places.csv", dtype={"station": str})
        self.places["key"] = self.places.name.map(_strip)
        rice = pd.read_csv(d / "rice_stations.csv", dtype={"station": str})
        self.rice = rice.merge(self.places[["station", "lat", "lon", "climate_zone"]], on="station")
        kc = pd.read_csv(d / "kc_station_month.csv", dtype={"station": str})
        self.kc = {s: {int(r.month): (float(r.Kc), int(r.rice_season_month)) for r in g.itertuples()} for s, g in kc.groupby("station")}

    def candidates(self, name: str, province: str | None = None) -> pd.DataFrame:
        p = self.places
        if province:
            p = p[p.province.map(_prov) == _prov(province)]
        n = re.sub(r"\s+", "", name)
        for q in (p[p.name == n], p[p.name == _strip(n)], p[p.key == _strip(n)]):   # exact, then without suffix (南昌市 -> 南昌, not 南昌县)
            if len(q):
                return q
        return p.iloc[:0]

    def make(self, name: str, province: str, lat: float, lon: float, alt: float, climate_zone: str | None = None,
             station: str = "", weather_code: str = "", name_en: str = "") -> Place:
        d = [(_km(lat, lon, r.lat, r.lon), r) for r in self.rice.itertuples()]
        dist, near = min(d, key=lambda t: t[0])
        notes = []
        climate_zone = climate_zone if isinstance(climate_zone, str) else None
        zone = climate_zone if climate_zone in MODEL_ZONES else None
        if zone is None:
            zone = near.climate_zone
            if climate_zone:
                notes.append(dict(zh=f"气候区 {climate_zone} 不在训练范围内，改用最近水稻站的 {zone}",
                                  en=f"climate zone {climate_zone} not represented in training; using {zone} of the nearest rice station"))
            else:
                notes.append(dict(zh=f"没有气候区记录，使用最近水稻站的 {zone}", en=f"no climate-zone record; using {zone} of the nearest rice station"))
        if dist > FAR_KM:
            notes.append(dict(zh=f"最近的水稻站在 {dist:.0f} 公里外，稻作区和 Kc 仅供参考",
                              en=f"nearest rice station is {dist:.0f} km away: rice zone and Kc are only indicative here"))
        return Place(name, province, float(lat), float(lon), float(alt), zone, near.rice_zone, near.station, round(dist, 1),
                     station, weather_code, name_en, self.kc.get(near.station, {}), notes)

    def resolve(self, name: str, province: str | None = None, weather_code: str = "") -> Place:
        """Find a place by its Chinese name (e.g. "江陵", "江陵县"), optionally with the province ("湖北")."""
        q = self.candidates(name, province)
        if len(q) == 0:
            raise KeyError(name)
        if len(q) > 1:
            raise LookupError(f"{name} is ambiguous: " + ", ".join(f"{r.name} ({r.province})" for r in q.itertuples()) + "; give the province")
        r = q.iloc[0]
        return self.make(r["name"], r.province, r.lat, r.lon, r.alt, r.climate_zone, r.station, weather_code, r.name_en)
