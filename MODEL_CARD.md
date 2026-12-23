# Model card for rice-etc-forecast 1.0.0

English | [Chinese](MODEL_CARD_zh.md)

## What the models forecast

For each of seven dates starting on the issue date, the models estimate short-reference evapotranspiration (ETo) in mm/day. The program multiplies ETo by the monthly crop coefficient (Kc) to estimate rice water requirements under adequate water supply. Field water stress can cause actual evapotranspiration to differ from this estimate.

Inputs include daily maximum and minimum temperatures, weather descriptions and wind-force categories from weather.com.cn, calendar features, coordinates, elevation and climate zone. The lag model aligns forecasts issued on up to seven consecutive days by target date. An attention layer combines the available issues.

## Model files

| Family | Forecast issues | Trainable parameters per model | Output |
|---|---|---:|---|
| `transformer_lag` | Current and up to six earlier | 758,913 | Point estimate with history |
| `transformer_current` | Current | 758,913 | Point estimate when history is empty |
| `transformer_lag_quantile` | Current and available history | 759,687 | Percentiles 5, 10, 25, 50, 75, 90 and 95 |

Each family contains three independently seeded models. The program averages their point estimates. For the separately trained quantile models it sorts each model's seven outputs before averaging corresponding ranks. The program clips negative results to zero. The quantile family also supplies intervals when only the current forecast is available.

Each network has three Transformer layers, four attention heads and a hidden width of 128. Training used dropout 0.1, weight decay 0.0001, batches of 256 and a learning rate near 0.0025 with three warm-up epochs followed by cosine decay. The [configuration files](rice_etc/model) specify each family.

## Training and evaluation

Station observations supplied the ETo targets through the standardized ASCE Penman–Monteith equation for short reference vegetation. The calculation used temperature, relative humidity, wind speed adjusted from 10 m to 2 m and solar radiation estimated from sunshine duration (a = 0.25, b = 0.50).

For the 2020 evaluation, model fitting used March 2015 through December 2018 at 315 stations. Data from 2019 at these stations guided model selection and early stopping. The other 133 stations were held out throughout development. Both groups span the six rice regions of China. This split measures transfer to new stations within those regions.

The distributed weights use 824,113 seven-day sequences from all 448 stations between March 2015 and December 2020. Training ran for 21 epochs for the two lag families and 17 for the current-issue family. Scaling and vocabulary estimation used the same period.

### ETo results in 2020

| Metric | Training stations (315) | Held-out stations (133) |
|---|---:|---:|
| Daily RMSE, days 1–7 (mm/day) | 0.756 | 0.768 |
| Day 1 RMSE (mm/day) | 0.673 | 0.691 |
| Day 7 RMSE (mm/day) | 0.842 | 0.849 |
| Daily MAE (mm/day) | 0.544 | 0.555 |
| Nash–Sutcliffe efficiency | 0.79 | 0.79 |
| Kling–Gupta efficiency | 0.84 | 0.83 |
| RMSE of seven-day totals (mm) | 3.29 | 3.45 |
| Coverage of daily 90% intervals | 88.5% | 87.4% |
| Coverage on each station's highest 10% of ETo days | 80.5% | 78.0% |

Daily RMSE and interval coverage are averages of the metrics from three training runs. A separate [check of averaged forecasts](VERIFICATION.json) across all stations found an RMSE of 0.752 mm/day with all seven issues and 0.765 mm/day with the current issue alone.

## Applying the forecasts

The [monthly coefficient table](rice_etc/data/kc_station_month.csv) supplies one rice schedule per station. The program uses the nearest of 448 rice stations and flags distances above 150 km. Check the local planting season and Kc before applying the results to another crop or site. Daily intervals treat both the calendar and Kc as fixed.

Weather messages omit radiation and humidity. On the highest-demand days in 2020, point forecasts underestimated ETo by about 0.9 mm/day across stations. Check interval coverage locally when forecast history is short. The program flags a high share of unfamiliar weather and wind phrases, which can indicate changes in the source vocabulary.
