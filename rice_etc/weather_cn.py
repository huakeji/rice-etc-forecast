"""Download the public city forecast of weather.com.cn (中国天气网) and turn it into a forecast message.

A message holds, for keys "1".."15", the weather phrase, the daily maximum and minimum temperature and the
wind-force text of the issue day ("1") and the following 14 days. Days 1-7 come from the 7-day page
(www.weather.com.cn/weather/<code>.shtml) and days 8-15 from the 15-day page (.../weather15d/<code>.shtml).
The wind text is written as in the forecast archive the models were trained on, where everything from the first
"<" (as in "<3级", below force 3) was dropped: "3-4级转<3级" becomes "3-4级转"; "<3级" and "<3级转3-4级" become "".

Network access is needed, and the parser depends on the page layout of weather.com.cn; if the site changes its
layout, `fetch_message` raises `ForecastUnavailable` and messages can still be supplied as JSON.
"""
from __future__ import annotations

import html as html_lib
import json
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

from .features import Message

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
CHINA_TZ = timezone(timedelta(hours=8))


class ForecastUnavailable(RuntimeError):
    """The forecast could not be downloaded or parsed."""


def china_today() -> date:
    return datetime.now(CHINA_TZ).date()


def _get(url: str, timeout: float = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://www.weather.com.cn/",
                                               "Accept-Language": "zh-CN,zh;q=0.9"})
    try:
        import certifi   # CA bundle (dependency); some Python installations lack system certificates
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    if os.environ.get("RICE_ETC_INSECURE_TLS") == "1":   # explicit opt-out only, for broken CA set-ups
        ctx = ssl._create_unverified_context()
    for attempt in range(3):   # retry transient network errors
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                raw = r.read()
            break
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def search(name: str, timeout: float = 10) -> list[dict]:
    """Search weather.com.cn locations by Chinese name or pinyin. Returns [{code, name, name_en, province}, ...]
    for county- and city-level locations (9-digit codes) in mainland China."""
    text = _get("https://toy1.weather.com.cn/search?cityname=" + urllib.parse.quote(name.strip()), timeout)
    m = re.search(r"\((\[.*\])\)", text, re.S)
    items = json.loads(m.group(1)) if m else []
    out = []
    for it in items:
        f = str(it.get("ref", "")).split("~")
        if len(f) >= 10 and re.fullmatch(r"101\d{6}", f[0]):
            out.append(dict(code=f[0], name=f[2], name_en=f[3], province=f[9]))
    return out


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", fragment or ""))).strip()


def _num(text: str):
    m = re.search(r"-?\d+", text or "")
    return int(m.group()) if m else None


def _wind(text: str) -> str:
    """Wind-force text as in the training archive: everything from the first "<" on is dropped
    ("3-4级转<3级" -> "3-4级转", "<3级" and "<3级转3-4级" -> "")."""
    return html_lib.unescape(text or "").split("<")[0].strip()


def parse_7d(page: str) -> list[dict]:
    """Days 1-7 of the 7-day page: [{day, weather, high, low, wind}] (day = day of month)."""
    body = page[page.find('id="7d"'):]
    days = []
    for li in re.findall(r'<li class="sky[^"]*"[^>]*>(.*?)</li>', body, re.S)[:7]:
        h1 = re.search(r"<h1>(.*?)</h1>", li, re.S)
        wea = re.search(r'<p[^>]*class="wea"[^>]*>(.*?)</p>', li, re.S)
        tem = re.search(r'<p class="tem">(.*?)</p>', li, re.S)
        win = re.search(r'<p class="win">.*?<i>(.*?)</i>', li, re.S)
        hi = re.search(r"<span>(.*?)</span>", tem.group(1), re.S) if tem else None
        lo = re.search(r"<i>(.*?)</i>", tem.group(1), re.S) if tem else None
        days.append(dict(day=_num(_clean(h1.group(1))) if h1 else None, weather=_clean(wea.group(1)) if wea else "",
                         high=_num(_clean(hi.group(1))) if hi else None, low=_num(_clean(lo.group(1))) if lo else None,
                         wind=_wind(win.group(1)) if win else ""))
    m = re.search(r'id="hidden_title" value="[^"]*?(-?\d+)/(-?\d+)°C"', page)   # today's low/high, also late in the day
    if days and m and days[0]["high"] is None:
        days[0]["high"] = int(m.group(2))
    if days and m and days[0]["low"] is None:
        days[0]["low"] = int(m.group(1))
    return days


def parse_15d(page: str) -> list[dict]:
    """Days 8-15 of the 15-day page: [{day, weather, high, low, wind}]."""
    body = page[page.find('id="15d"'):]
    days = []
    for li in re.findall(r"<li[^>]*>\s*(<span class=\"time\">.*?)</li>", body, re.S)[:8]:
        t = re.search(r'<span class="time">(.*?)</span>', li, re.S)
        wea = re.search(r'<span class="wea">(.*?)</span>', li, re.S)
        tem = re.search(r'<span class="tem">(.*?)</span>', li, re.S)
        win = re.search(r'<span class="wind1">(.*?)</span>', li, re.S)
        hi = re.search(r"<em>(.*?)</em>", tem.group(1), re.S) if tem else None
        lo = _clean(re.sub(r"<em>.*?</em>", "", tem.group(1))) if tem else ""
        day = re.search(r"（(\d+)日）", _clean(t.group(1))) if t else None
        days.append(dict(day=int(day.group(1)) if day else None, weather=_clean(wea.group(1)) if wea else "",
                         high=_num(_clean(hi.group(1))) if hi else None, low=_num(lo.replace("/", "")), wind=_wind(win.group(1)) if win else ""))
    return days


def to_message(days: list[dict]) -> Message:
    keys = [str(k) for k in range(1, len(days) + 1)]
    return Message(weather={k: d["weather"] for k, d in zip(keys, days)}, high={k: d["high"] for k, d in zip(keys, days)},
                   low={k: d["low"] for k, d in zip(keys, days)}, wind={k: d["wind"] for k, d in zip(keys, days)})


CODE_RE = re.compile(r"101\d{6}")


def page_run(page: str) -> datetime | None:
    """Forecast run stated by the page (hidden field fc_..._update_time = YYYYMMDDHH, China time)."""
    m = re.search(r'id="fc_[a-z0-9_]*update_time" value="(\d{10})"', page)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d%H")
    except ValueError:
        return None


def page_date(page: str) -> date | None:
    r = page_run(page)
    return r.date() if r else None


def _current(page: str, issue: date, now: datetime | None = None) -> bool:
    """The page must come from a run of the issue day. The evening run (from 17 h) of the day before is accepted
    only while fetching today's forecast before 08 h China time, when the morning run is not yet published."""
    run = page_run(page)
    if run is None:
        return False
    if run.date() == issue:
        return True
    now = now or datetime.now(CHINA_TZ)
    if now.tzinfo is not None:
        now = now.astimezone(CHINA_TZ).replace(tzinfo=None)
    return run.date() == issue - timedelta(days=1) and run.hour >= 17 and now.date() == issue and now.hour < 8


def fetch_message(code: str, issue: date | None = None, timeout: float = 15, now: datetime | None = None) -> tuple[date, Message]:
    """Download today's 15-day forecast of a weather.com.cn location code (e.g. "101200101" for Wuhan).
    Both pages must come from a forecast run of the issue day (page field fc_..._update_time); the previous evening's
    run is accepted only before 08 h of the issue day. Days 1-7 must be complete and dated issue..issue+6; days 8-15 are added
    only when the 15-day page is dated issue+7..issue+14 (otherwise the message has 7 days, enough for that day)."""
    if not CODE_RE.fullmatch(str(code)):
        raise ValueError(f"not a weather.com.cn location code: {code!r}")
    issue = issue or china_today()
    try:
        page7 = _get(f"https://www.weather.com.cn/weather/{code}.shtml", timeout)
    except Exception as e:
        raise ForecastUnavailable(f"7-day page of {code}: {e}") from e
    d7 = parse_7d(page7)
    expect7 = [(issue + timedelta(days=k)).day for k in range(7)]
    if len(d7) < 7 or [d["day"] for d in d7] != expect7:
        raise ForecastUnavailable(f"7-day page of {code}: days {[d['day'] for d in d7]} do not match {issue} .. {issue + timedelta(days=6)}")
    if "今天" not in page7[page7.find('id="7d"'):][:2000] or not _current(page7, issue, now):
        raise ForecastUnavailable(f"7-day page of {code} is dated {page_date(page7)}, not {issue}")
    if any(not d["weather"] or d["high"] is None or d["low"] is None for d in d7):
        raise ForecastUnavailable(f"7-day page of {code}: weather or temperature missing")
    try:
        page15 = _get(f"https://www.weather.com.cn/weather15d/{code}.shtml", timeout)
        d15 = parse_15d(page15) if _current(page15, issue, now) else []
    except Exception:
        d15 = []
    expect15 = [(issue + timedelta(days=k)).day for k in range(7, 15)]
    if [d["day"] for d in d15] != expect15 or any(not d["weather"] or d["high"] is None or d["low"] is None for d in d15):
        d15 = []   # days 8-15 are only used as earlier issues on later days
    return issue, to_message(d7 + d15)
