import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import patch
from datetime import date
from pathlib import Path

import numpy as np

from rice_etc import Forecaster, Message, Places, archive, build_sequence, rain_level
from rice_etc import weather_cn
from rice_etc.weather_cn import ForecastUnavailable, _wind, parse_15d, parse_7d, to_message
from rice_etc import cli

ROOT = Path(__file__).resolve().parents[1]
INPUT = json.loads((ROOT / "tests/fixtures/zh.json").read_text(encoding="utf-8"))


def setUpModule():
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    env = patch.dict(os.environ, RICE_ETC_HOME=folder.name)
    env.start()
    unittest.addModuleCleanup(env.stop)


def re_first_high(page):
    import re
    li = re.findall(r'<li class="sky[^"]*"[^>]*>(.*?)</li>', page, re.S)[0]
    return re.search(r'<p class="tem">\s*<span>', li)


def example(i=0):
    obj = json.loads((ROOT / "examples/example_messages.json").read_text(encoding="utf-8"))[i]
    msgs = {date.fromisoformat(m["date"]): Message(m["weather"], m["high"], m["low"], m["wind"]) for m in obj["messages"]}
    return obj, date.fromisoformat(obj["issue_date"]), msgs


class Parsing(unittest.TestCase):
    def test_rain_level(self):
        self.assertEqual(rain_level(INPUT["clear"]), 0.0)
        self.assertEqual(rain_level(INPUT["cloudy_light"]), 2.0)
        self.assertEqual(rain_level(INPUT["rain_storm"]), 5.0)

    def test_wind_text_as_in_training_archive(self):
        self.assertEqual(_wind(INPUT["wind_change"]), INPUT["wind_prefix"])
        self.assertEqual(_wind(INPUT["calm"]), "")
        self.assertEqual(_wind(INPUT["calm_change"]), "")
        self.assertEqual(_wind(INPUT["windy"]), INPUT["windy"])

    def test_weather_pages(self):
        d7 = parse_7d((ROOT / "tests/fixtures/weather_7d.html").read_text(encoding="utf-8"))
        d15 = parse_15d((ROOT / "tests/fixtures/weather_15d.html").read_text(encoding="utf-8"))
        self.assertEqual(len(d7), 7)
        self.assertEqual(len(d15), 8)
        self.assertTrue(all(d["weather"] and d["high"] is not None and d["low"] is not None for d in d7 + d15))
        m = to_message(d7 + d15)
        self.assertEqual(sorted(map(int, m.weather)), list(range(1, 16)))

    def test_today_high_from_hidden_title(self):
        page = (ROOT / "tests/fixtures/weather_7d.html").read_text(encoding="utf-8")
        self.assertIsNone(re_first_high(page))            # late in the day the page lists only today's low
        self.assertEqual(parse_7d(page)[0]["high"], 23)   # filled from the hidden title "17/23°C"

    def test_fetch_checks_dates_and_codes(self):
        p7 = (ROOT / "tests/fixtures/weather_7d.html").read_text(encoding="utf-8")
        p15 = (ROOT / "tests/fixtures/weather_15d.html").read_text(encoding="utf-8")
        orig = weather_cn._get
        weather_cn._get = lambda url, timeout=15: p15 if "weather15d" in url else p7
        try:
            issue, m = weather_cn.fetch_message("101200101", date(2026, 10, 25))
            self.assertEqual(len(m.weather), 15)
            with self.assertRaises(ForecastUnavailable):   # page of another day
                weather_cn.fetch_message("101200101", date(2026, 10, 24))
            with self.assertRaises(ForecastUnavailable):   # same day of month, other month
                weather_cn.fetch_message("101200101", date(2026, 9, 25))
            with self.assertRaises(ForecastUnavailable):   # same day sequence (25..31), other month and year
                weather_cn.fetch_message("101200101", date(2027, 1, 25))
            with self.assertRaises(ValueError):
                weather_cn.fetch_message("../etc", date(2026, 10, 25))
        finally:
            weather_cn._get = orig


class PageTime(unittest.TestCase):
    def test_previous_evening_run_only_before_8h(self):
        from datetime import datetime
        page = (ROOT / "tests/fixtures/weather_7d.html").read_text(encoding="utf-8")   # run 2026-10-25 20 h
        self.assertTrue(weather_cn._current(page, date(2026, 10, 25), datetime(2026, 10, 25, 21)))
        self.assertTrue(weather_cn._current(page, date(2026, 10, 26), datetime(2026, 10, 26, 0, 30)))
        self.assertFalse(weather_cn._current(page, date(2026, 10, 26), datetime(2026, 10, 26, 12)))
        self.assertFalse(weather_cn._current(page, date(2026, 10, 27), datetime(2026, 10, 27, 1)))


class Offline(unittest.TestCase):
    def test_offline_never_searches(self):
        from rice_etc import service
        orig = weather_cn.search
        weather_cn.search = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used"))
        try:
            place = service.locate(INPUT["changsha"], online=False)
            with self.assertRaises(LookupError):          # no cached code: clear error, no search
                service.forecast(place, date(2020, 7, 15), download=False)
            _, issue, msgs = example()
            service._save_code(f"{place.province}/{place.name}", "101250101")
            for d, m in msgs.items():
                archive.save("101250101", d, m)
            out = service.forecast(place, issue, download=False)
            self.assertEqual(len(out), 7)
        finally:
            weather_cn.search = orig


class PlacesAndArchive(unittest.TestCase):
    def test_resolve(self):
        p = Places().resolve(INPUT["wuhan"])
        self.assertEqual(p.station, "57494")
        self.assertEqual(p.rice_zone, "R2")
        self.assertEqual(len(p.kc), 12)
        self.assertEqual(Places().resolve(INPUT["wuhan_city"]).station, "57494")

    def test_place_table(self):
        p = Places().places
        self.assertTrue(p.lat.between(15, 54).all() and p.lon.between(73, 136).all())
        self.assertTrue((p.alt < 5000).all())
        self.assertFalse(p.name.str.contains(r"\s").any())
        self.assertEqual(Places().resolve(INPUT["nanchang"]).station, "58606")   # exact city name wins over county
        with self.assertRaises(LookupError):
            Places().resolve(INPUT["dongxiang"])                                   # Jiangxi and Gansu
        self.assertEqual(Places().resolve(INPUT["dongxiang"], INPUT["jiangxi"]).station, "58618")
        self.assertEqual(Places().resolve(INPUT["dongxiang"], INPUT["jiangxi_full"]).station, "58618")       # province suffix
        self.assertEqual(Places().resolve(INPUT["wuhan"], INPUT["hubei_full"]).station, "57494")
        self.assertEqual(Places().resolve(INPUT["nanchang_city"]).station, "58606")              # city suffix
        self.assertNotEqual(Places().resolve(INPUT["nanchang_county"]).station, "58606")

    def test_custom_site_uses_nearest_rice_station(self):
        p = Places().make("x", "", 30.3, 112.2, 30.0, None)
        self.assertIn(p.climate_zone, {"CC", "SC", "NC", "NEC", "NWC", "QTP"})
        self.assertTrue(p.kc)

    def test_archive_roundtrip(self):
        _, issue, msgs = example()
        archive.save("000000000", issue, msgs[issue])
        self.assertEqual(archive.load("000000000", issue).weather, msgs[issue].weather)
        self.assertIn(issue, archive.window("000000000", issue))
        with self.assertRaises(ValueError):
            archive.save("../x", issue, msgs[issue])
        p = archive.save("000000001", issue, msgs[issue])
        p.write_text("{broken", encoding="utf-8")
        self.assertIsNone(archive.load("000000001", issue))                # corrupt file = missing issue
        p.write_text(json.dumps(dict(date="1999-01-01", weather={}, high={}, low={}, wind={})), encoding="utf-8")
        self.assertIsNone(archive.load("000000001", issue))                # wrong date / incomplete message


class Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fc = Forecaster()
        cls.place = Places().resolve(INPUT["wuhan"])

    def test_forecast_table(self):
        _, issue, msgs = example()
        out = self.fc.forecast(self.place.model_station(), issue, msgs, kc=self.place.kc)
        self.assertEqual(len(out), 7)
        self.assertTrue((out.eto >= 0).all())
        q = out[[c for c in out.columns if c.startswith("eto_q")]].values
        self.assertEqual(q.shape[1], 7)
        self.assertTrue(np.all(np.diff(q, axis=1) >= 0))
        season = out.rice_season == 1
        off = self.fc.forecast(self.place.model_station(), issue, msgs, kc={7: (1.1, 0)})
        self.assertTrue(off.etc.isna().all())                  # outside the crop season: no ETc
        from rice_etc.service import read_kc
        kc = read_kc(ROOT / "examples/kc_other_crop.csv")
        self.assertEqual(kc[7], (1.15, 1))
        self.assertTrue(np.allclose(out.etc[season], out.kc[season] * out.eto[season], atol=0.02))
        self.assertEqual(out.attrs["earlier_issues"], 6)
        self.assertEqual(out.attrs["model"], "transformer_lag")

    def test_current_issue_only_uses_fallback_model(self):
        _, issue, msgs = example()
        out = self.fc.forecast(self.place.model_station(), issue, {issue: msgs[issue]})
        self.assertEqual(out.attrs["earlier_issues"], 0)
        self.assertIn("transformer_current", self.fc.families)
        self.assertEqual(out.attrs["model"], "transformer_current")
        self.assertEqual(sorted(self.fc.families), ["transformer_current", "transformer_lag", "transformer_lag_quantile"])
        for f in self.fc.families:
            self.assertEqual(len(self.fc.families[f][2]), 3)

    def test_incomplete_current_issue(self):
        _, issue, msgs = example()
        m = msgs[issue]
        bad = dict(msgs)
        bad[issue] = Message(dict(m.weather, **{"3": ""}), m.high, m.low, m.wind)
        self.assertIsNone(build_sequence(self.place.model_station(), issue, bad))

    def test_cli_json(self):
        out = archive.home() / "fc.csv"
        args = ["json", "--input", str(ROOT / "examples/example_messages.json")]
        console = StringIO()
        with redirect_stdout(console):
            self.assertEqual(cli.main(args + ["--out", str(out), "--lang", "en"]), 0)
        self.assertIn("Wuhan Hubei", console.getvalue())
        table = out.read_text(encoding="utf-8-sig")
        self.assertIn("Wuhan", table)
        self.assertNotRegex(table + console.getvalue(), r"[\u3400-\u9fff]")

    def test_cli_default_language(self):
        console = StringIO()
        with redirect_stdout(console):
            self.assertEqual(cli.main(["json", "--input", str(ROOT / "examples/example_messages.json")]), 0)
        self.assertIn(INPUT["wuhan"], console.getvalue())

    def test_ambiguous_location(self):
        with redirect_stderr(StringIO()):
            self.assertEqual(cli.main(["forecast", INPUT["dongxiang"], "--offline"]), 1)


if __name__ == "__main__":
    unittest.main()
