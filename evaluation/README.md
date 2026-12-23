# Evaluation code and summary results

Transferable forecasting of rice crop evapotranspiration from time-lagged public weather forecasts across China.

The forecasting package and trained weights are in the repository root.

## Contents
- station_partition/        station IDs, rice zone, training or held-out role, crop-coefficient region (448 stations)
- crop_coefficients/        monthly rice crop coefficients by station and rice type; region-type combinations without parameters
- calendar_matching/        station and rice-type calendar matches derived from ChinaRiceCalendar (Li et al., 2024)
- results/et0_full_year/    full-year reference ET summaries (Tables 2, 3, S1, S4-S6; figures)
- results/input_diagnostic/ observed-input diagnostic (Fig. 11)
- results/rice_etc/         rice-season ETc summaries (Tables 4, S9-S12; Fig. 9)
- results/eddy_covariance/  aggregated eddy-covariance comparison (Table 5, Table S7)
- code/                     evaluation and figure scripts

"Transformer+lag" is the lag-fusion Transformer that combines the current and six earlier forecast issues.

## Data not included
Station meteorological observations (China Meteorological Data Sharing Service System, http://data.cma.cn),
public weather forecasts (http://www.weather.com.cn), daily eddy-covariance records (ChinaFLUX datasets cited in
the article) and per-sample predictions are not redistributed here. The scripts expect these inputs in a local
project directory; PROJECT_ROOT and KC_SOURCE_DIR in the code are placeholders for local paths.
