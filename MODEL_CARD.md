# Model card: lft-rice-et 1.0.0

English | [中文](MODEL_CARD_zh.md)

## Intended use
Seven-day forecasts of reference evapotranspiration (ETo) and standard-condition rice evapotranspiration (ETc) for counties and cities in China from the public forecasts of weather.com.cn, for irrigation planning, crop-water-demand monitoring and research. The forecasts describe atmospheric evaporative demand and the requirement of a well-watered crop; they are not irrigation amounts and not actual paddy evapotranspiration.

## Inputs
For an issue date: the forecast issued that day (daily maximum and minimum temperature, weather phrase and wind-force text for the issue day and the next six days) and the forecasts of the six previous days for the same dates, read from the local archive; the latitude, longitude, altitude and climate-zone token of the place. Lead 1 is the issue day.

## Models
| Family | Inputs | Seeds | Parameters | Role |
|---|---|---|---|---|
| `lft` lag-fusion Transformer | current + 6 earlier issues | 3 | 0.75 M trainable | point forecast (mean of seeds, truncated at zero) |
| `lftc` lag-fusion Transformer | current issue only | 3 | 0.75 M trainable | point forecast when no earlier issue is available |
| `lftq` lag-fusion Transformer, 7 quantile outputs | current + 6 earlier issues | 3 | 0.75 M trainable | quantiles 5–95% (sorted per seed, then averaged) |

All families use the same configuration: width 128, three Transformer layers, four heads, dropout 0.1, weight decay 10⁻⁴, batch 256, learning rate 2.5×10⁻³ with three warm-up epochs and cosine decay (`lft_et/model/*_config.json`). The architecture was the most accurate of four networks (lag-fusion Transformer, GRU, MLP, CNN–BiLSTM), and the configuration was chosen by a random search; both choices used the 2019 validation year only.

## Training data
Public forecasts archived from weather.com.cn, and ETo calculated with the standardized ASCE Penman–Monteith equation (short reference) from daily observations of 448 national meteorological stations in China's six rice zones (Tmax, Tmin, relative humidity, 10-m wind adjusted to 2 m, sunshine duration; radiation from sunshine with a = 0.25, b = 0.50). The released models use all stations and valid dates from March 2015 to December 2020 (824,113 seven-day sequences), for a fixed number of epochs taken from the evaluated runs (21 for `lft` and `lftq`, 17 for `lftc`). Input scaling and text vocabularies are fitted on the same data; unseen weather or wind phrases map to an unknown token.

## Evaluation (out of sample, same configuration)
Models trained on March 2015–December 2018 at 315 stations (early stopping on 2019) and tested in 2020 at these stations and at 133 stations never used in training (30% of the stations, drawn at random).

| Stations | ETo RMSE (mm d⁻¹) | MAE | NSE | KGE | 7-day cumulative error | 90% interval coverage |
|---|---|---|---|---|---|---|
| Training (315) | 0.756 | 0.544 | 0.79 | 0.84 | 17.1% | 0.885 |
| Not used in training (133) | 0.768 | 0.555 | 0.79 | 0.83 | 17.8% | 0.874 |

* By lead: 0.673 / 0.691 mm d⁻¹ on the issue day, rising to 0.842 / 0.849 mm d⁻¹ at lead 7 (training / not used in training); more accurate than station day-of-year climatology and persistence at all leads.
* By rice zone (rice cropping regions of Mei et al., 1988; all stations): R1 South China 0.80, R2 Central China 0.79, R3 Southwest Plateau 0.72, R4 North China 0.78, R5 Northeast China 0.71, R6 Northwest China 0.73 mm d⁻¹.
* Current issue only (`lftc`): RMSE 1.7% higher than `lft` with all earlier issues (all stations, 2020).
* Quantiles: coverage of the 90%, 80% and 50% intervals 0.885, 0.779, 0.487 (training) and 0.874, 0.765, 0.472 (not used in training); on the 10% highest-ETo days of each station the 90% intervals cover 0.81 and 0.78.
* Rice ETc (2020 rice seasons, 448 stations): RMSE 1.08 mm d⁻¹ (25% of mean ETc), seven-day cumulative error 16%.
* Paddy eddy covariance (Jurong 2018–2020, Changling 2019–2020; fluxes corrected for energy-balance non-closure): issue-day ETc forecast bias +0.04 and +0.20 mm d⁻¹, RMSE 1.23 and 1.47 mm d⁻¹.

## Crop coefficients
Station-by-month rice crop coefficients for the 448 rice stations (`lft_et/data/kc_station_month.csv`), derived from crop water requirement measurements at rice irrigation experiment stations and adjusted to the climate of each station following FAO-56; single-season middle rice and, in the south, late rice. A place uses the coefficients of the nearest rice station.

## Limitations
* Accuracy is limited by the information in the messages, which carry no radiation or humidity. The point forecasts underestimate the highest-demand days (by about 0.9 mm d⁻¹ on the 10% highest-ETo days in 2020), and interval coverage is lower on those days.
* The quantile model uses the earlier issues; without them its intervals are less reliable.
* Valid for the message format of weather.com.cn. A change of phrasing increases the share of unknown text tokens, which the command line reports.
* Places far from the rice stations (the output warns above 150 km) and climates absent from training (for example the Inner Mongolia climate zone, replaced by the zone of the nearest rice station) have not been evaluated.
* Retraining with years after 2020 is recommended for long-term operational use.
