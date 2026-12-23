"""Localized labels and source-language tokens used in Chinese forecasts."""
import json
from pathlib import Path

ZH = json.loads((Path(__file__).parent / "data" / "zh.json").read_text(encoding="utf-8"))
WEATHER = ZH["weather"]
