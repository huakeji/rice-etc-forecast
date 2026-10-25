# lft-rice-et: seven-day reference and rice evapotranspiration forecasts for any county in China

English | [中文](README_zh.md)

`lft-rice-et` downloads the public city forecast of weather.com.cn (中国天气网) and forecasts, for the issue day and the following six days:
- reference evapotranspiration ETo (FAO-56/ASCE short reference);
- 5–95% forecast intervals;
- standard-condition rice evapotranspiration ETc = Kc × ETo.

You only enter a county or city name. Station coordinates, altitude, climate zone and monthly rice crop coefficients are configured, and no weather observation is needed at forecast time.

Example output (the synthetic example messages in `examples/example_messages.json`, run with `lft-et json --input examples/example_messages.json --lang en`; in practice run `lft-et forecast Wuhan`; excerpt of the first place):

```text
Place: 武汉 湖北 (30.60N, 114.05E, 24 m) | station 57494 | rice zone R2 | Kc from station 57494 (0 km)
earlier issues available: 6/6 | model: lag-fusion model (current + earlier issues)
place issue_date  lead valid_date  eto  eto_q05 ... eto_q95     kc  rice_season   etc  etc_q05 ... etc_q95
 武汉 2020-07-15     1 2020-07-15 4.90     3.13 ...    6.11  1.226            1  6.01     3.84 ...    7.49
...
```

## Installation

Python 3.10 or later. A CPU is sufficient; no GPU is needed.

```bash
pip install git+https://github.com/huakeji/lft-rice-et.git
# or
git clone https://github.com/huakeji/lft-rice-et.git && cd lft-rice-et && pip install .
```

## Usage

```bash
lft-et forecast 武汉 --lang en             # download today's forecast; 7-day ETo, intervals and rice ETc
lft-et forecast jiangling nanchang --out fc.csv --lang en   # several places (Chinese names or pinyin); CSV or .json
lft-et search jiangling                    # look up places and weather.com.cn codes
lft-et update --file places.txt            # download and save today's forecasts only (run daily)
```

**Place names**
- Chinese names work with or without 县/市/区 (江陵, 江陵县); pinyin works through the weather.com.cn search.
- Ambiguous names take `--province 湖北`.
- A county without its own meteorological station uses the station of its prefecture seat; the output says so.

**Earlier issues**
- weather.com.cn issues a 15-day forecast every day, so each date is forecast several times before it arrives. The model uses today's forecast together with the forecasts of the six previous days for the same dates.
- weather.com.cn does not keep past forecasts online, so every download is saved locally (default `~/.lft_et`; set `LFT_ET_HOME` to change it).
- On the first day there is no earlier issue yet. A model trained on the current issue only is then used automatically, with an error about 1.7% higher.
- With three saved days the error is about 0.6% above that with all six earlier issues, which are available after six days of updates (see `history_effect` in `VERIFICATION.json`).

Run `update` once a day (see `examples/crontab.txt`):

```text
30 8 * * * lft-et update --file /path/to/places.txt
```

**Sites outside the station list**: give latitude, longitude, altitude and the weather.com.cn code (from `lft-et search`). The climate zone, rice zone and Kc come from the nearest rice station.

```bash
lft-et site --name demo --lat 30.35 --lon 112.20 --alt 30 --code 101200802 --lang en
```

**Other crops or your own Kc**: a CSV with columns `month, Kc[, season]` (example `examples/kc_other_crop.csv`).

```bash
lft-et forecast 武汉 --kc-file examples/kc_other_crop.csv
```

**Your own messages, no download**: message format in `examples/example_messages.json`.

```bash
lft-et json --input examples/example_messages.json
```

**Command-line options**

| Option | Commands | Meaning |
|---|---|---|
| `--province` | forecast, update | province of an ambiguous name (e.g. 江西 or 江西省) |
| `--file` | forecast, update | text file with one place per line |
| `--offline` | forecast | use saved forecasts and cached codes only; no network access |
| `--date YYYY-MM-DD` | forecast | forecast of a saved issue date (implies `--offline`) |
| `--kc-file` | forecast, site | own crop coefficients (`month, Kc[, season]`) instead of the rice coefficients |
| `--out file.csv` / `.json` | forecast, site, json | save the table |
| `--lang zh` / `en` | all | output language (default zh) |

Exit status is 1 if any place fails, so scheduled jobs can detect problems.

**Python**

```python
from lft_et import locate, forecast
place = locate("江陵")              # coordinates, altitude, climate zone, rice zone, Kc
table = forecast(place)             # downloads today's forecast; pandas DataFrame
print(table[["valid_date", "eto", "eto_q05", "eto_q95", "etc"]])
```

## Output

| Column | Meaning |
|---|---|
| `issue_date`, `lead`, `valid_date` | issue date, lead (1 = issue day), valid date |
| `eto` | ETo point forecast (mm d⁻¹) |
| `eto_q05` … `eto_q95` | ETo quantiles 5, 10, 25, 50, 75, 90, 95% |
| `kc`, `rice_season` | monthly rice Kc; 1 within the rice season, 0 outside |
| `etc`, `etc_q05` … `etc_q95` | rice ETc = Kc × ETo and its quantiles, within the rice season only |

The header lists the place, the number of earlier issues available and the model used, and any warnings (for example a long distance to the nearest rice station).

## Models and accuracy

**Models**
- Lag-fusion Transformer (LFT): today's forecast and the six earlier forecasts for each date are pooled by attention.
- Point forecast: mean of three training seeds.
- Intervals: the same network with seven quantile outputs, three seeds.
- Training data: public forecasts from March 2015 to December 2020 at the 448 rice stations of China's six rice zones (first-level rice cropping regions of Mei et al., 1988), with ETo targets computed from station observations.

**Accuracy**: the same configuration trained only on data before 2019 and tested out of sample in 2020, at 315 training stations and at 133 stations never used in training (30% of the stations, drawn at random).

| Metric | Training stations | Stations not used in training |
|---|---|---|
| ETo RMSE (mm d⁻¹, leads 1–7) | 0.756 | 0.768 |
| Issue day → lead 7 | 0.673 → 0.842 | 0.691 → 0.849 |
| Nash–Sutcliffe efficiency | 0.79 | 0.79 |
| Coverage of the 90% interval | 88.5% | 87.4% |

- Rice ETc RMSE 1.08 mm d⁻¹ over the rice seasons; about 16% error on seven-day totals.
- Details in [MODEL_CARD.md](MODEL_CARD.md). `VERIFICATION.json` records the end-to-end check of this package against the training pipeline.

## Notes

- ETo is reference evapotranspiration and ETc the requirement of a well-watered rice crop. Neither is an irrigation amount, which also depends on rainfall, ponding and percolation.
- Skill decreases with lead, and the point forecasts underestimate the highest-demand days.
- Downloading depends on the page layout of weather.com.cn and may need an update if the site changes. Keep the request rate low; public operational services may need permission from the data provider. Downloads use verified HTTPS (CA certificates from `certifi`).
- The repository contains model weights, station information and crop coefficients only; no forecast archive and no weather observations are distributed.

## Licence and citation

MIT for code and model weights ([LICENSE](LICENSE)). Citation: [CITATION.cff](CITATION.cff).
