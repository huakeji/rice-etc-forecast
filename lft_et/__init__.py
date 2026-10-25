"""Seven-day reference and rice evapotranspiration forecasts from Chinese public weather forecasts.
中国公众天气预报驱动的 7 天参考作物蒸散量与水稻需水量预报。"""
__version__ = "1.0.0"

from .features import Message, Station, build_sequence, rain_level
from .places import Place, Places
from .predict import Forecaster
from .service import custom_site, forecast, locate, update
from . import archive

__all__ = ["Message", "Station", "build_sequence", "rain_level", "Place", "Places", "Forecaster",
           "locate", "forecast", "update", "custom_site"]
