# Seven-day forecasts of reference and rice evapotranspiration in China

English | [Chinese](README_zh.md)

`rice-etc-forecast` uses public weather forecasts from weather.com.cn to estimate daily reference evapotranspiration (ETo) and rice water requirements under adequate water supply (ETc). The forecast starts on the issue date and covers seven days. Each day has a point forecast and seven quantiles.

## Run the example

Use Python 3.10 or later. The models run on a CPU.

```bash
git clone https://github.com/huakeji/rice-etc-forecast.git
cd rice-etc-forecast
python -m pip install .
rice-etc json --input examples/example_messages.json --lang en --out fc.csv
```

The example uses synthetic messages for two locations. The first row for Wuhan gives daily ETo of 4.90 mm and rice ETc of 6.01 mm on 15 July 2020. With a crop coefficient (Kc) of 1.226, the 5th and 95th percentiles of rice ETc are 3.84 and 7.49 mm.

## Get a local forecast

```bash
rice-etc search wuhan --lang en
rice-etc forecast wuhan --lang en
rice-etc forecast jiangling nanchang --lang en --out forecast.csv
rice-etc update --file examples/places.txt --lang en
```

The station list supports Chinese place names. Pinyin lookup uses the online search service. For names shared by several locations, supply the province in Chinese with `--province`. For a county without a station, the program reports which prefecture station supplies its location and climate zone.

Each download goes to `~/.rice_etc`. Set `RICE_ETC_HOME` to change the directory. Run `update` daily to build a six-day history for each place. See [the scheduler example](examples/crontab.txt). The first forecast uses the current issue for the point estimate. As earlier issues accumulate, the model combines the available forecasts for each target date.

| Option | Command | Use |
|---|---|---|
| `--file PATH` | forecast, update | Read one place per line. |
| `--offline` | forecast | Use local names, cached codes and saved forecasts. |
| `--date YYYY-MM-DD` | forecast | Read a saved issue offline. |
| `--kc-file PATH` | forecast, site | Supply monthly coefficients with columns `month,Kc` and optional `season` (default 1). |
| `--out PATH` | forecast, site, json | Save a CSV or JSON table. |
| `--lang en` | all subcommands | Select English output. The default is Chinese. |

For a field with known coordinates, use the weather service code from `search`. The nearest rice station supplies the default climate zone and crop coefficients.

```bash
rice-etc site --name demo --lat 30.35 --lon 112.20 --alt 30 --code 101200802 --lang en
rice-etc forecast wuhan --kc-file examples/kc_other_crop.csv --lang en
```

### Python

```python
from rice_etc import forecast, locate

table = forecast(locate("wuhan"))
print(table[["valid_date", "eto", "eto_q05", "eto_q95", "etc"]])
```

## Read the output

- `issue_date` is the publication date. `valid_date` is the target date, equal to `issue_date` plus `lead` minus one day.
- `eto` and `etc` give daily ETo and ETc in mm/day. During the crop season (`rice_season = 1`), the program multiplies ETo by the monthly `kc`. Outside that season it leaves ETc blank.
- Suffixes `_q05`, `_q10`, `_q25`, `_q50`, `_q75`, `_q90` and `_q95` identify percentiles. The central 90% interval covers a single day and treats Kc as fixed.

Irrigation scheduling also requires effective rainfall, field water depth and percolation. Check the station and Kc shown in the header when applying a forecast to a field.

## Evaluation and reuse

In 2020, daily ETo RMSE averaged 0.756 mm/day at 315 training stations and 0.768 mm/day at 133 held-out stations. These runs used training data through 2018 and validation data from 2019. The distributed models use data through 2020 from all 448 stations. The [model card](MODEL_CARD.md) describes the split, interval coverage and performance on high-demand days.

The [evaluation folder](evaluation/README.md) holds the evaluation and figure scripts, the station split, monthly crop coefficients, calendar matches and summary results.

[VERIFICATION.json](VERIFICATION.json) records comparisons with the original processing pipeline. To run the local tests, use `python -m unittest tests/test_basic.py` in the repository.

The downloader reads weather.com.cn pages over HTTPS. Check the provider's terms before scheduling requests. Changes to the page layout or vocabulary can affect downloads and text recognition.

The [MIT license](LICENSE) covers the code and weights. See [CITATION.cff](CITATION.cff) for the software citation.
