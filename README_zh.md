# 基于公共天气预报的参考作物蒸散量与水稻需水量预报

[English](README.md) | 中文

`rice-etc-forecast` 使用中国天气网的公共天气预报，给出起报当天及随后 6 天的参考作物蒸散量（ET₀）和充分供水条件下的水稻需水量（ETc）。每天输出点预报和 7 个分位数，起报时只需天气预报和站点信息。

## 运行示例

使用 Python 3.10 或更高版本，普通 CPU 即可运行。

```bash
git clone https://github.com/huakeji/rice-etc-forecast.git
cd rice-etc-forecast
python -m pip install .
rice-etc json --input examples/example_messages.json --out fc.csv
```

示例使用两个地点的模拟报文。武汉 2020 年 7 月 15 日的 ET₀ 为 4.90 mm，当月作物系数（Kc）为 1.226，水稻需水量为 6.01 mm，90% 预报区间为 3.84–7.49 mm。

## 查询当地预报

```bash
rice-etc search 武汉
rice-etc forecast 武汉
rice-etc forecast 江陵 南昌 --out forecast.csv
rice-etc update --file examples/places.txt
```

本地站点表支持中文地名，也可联网用拼音查询。遇到重名地点，用 `--province` 指定省份。县内没有对应气象站时，程序会提示所用地市代表站。

每次下载的报文保存在 `~/.rice_etc`，可用环境变量 `RICE_ETC_HOME` 更改目录。首次运行时，点预报使用当期报文。此后程序将同一目标日的当期预报和此前 6 天内发布的预报合并使用。每天运行一次 `update` 即可逐步积累往期报文，见[定时任务示例](examples/crontab.txt)。

| 选项 | 适用命令 | 用途 |
|---|---|---|
| `--file 路径` | forecast、update | 每行读取一个地点 |
| `--offline` | forecast | 使用本地地名、缓存代码和已保存的预报 |
| `--date YYYY-MM-DD` | forecast | 离线读取指定起报日期的预报 |
| `--kc-file 路径` | forecast、site | 读取逐月系数，列名为 `month,Kc`，可选列 `season` 默认为 1 |
| `--out 路径` | forecast、site、json | 导出 CSV 或 JSON |
| `--lang en` | 全部子命令 | 切换为英文输出，默认为中文 |

已知田块经纬度和海拔时，可通过 `search` 查询中国天气网地点代码，再用 `site` 指定位置。气候区和作物系数默认取自最近的稻作站。其他作物可使用自备的逐月系数表。

```bash
rice-etc site --name demo --lat 30.35 --lon 112.20 --alt 30 --code 101200802
rice-etc forecast 武汉 --kc-file examples/kc_other_crop.csv
```

### Python 调用

```python
from rice_etc import forecast, locate

table = forecast(locate("wuhan"))
print(table[["valid_date", "eto", "eto_q05", "eto_q95", "etc"]])
```

## 读取结果

- `issue_date` 为起报日期，`valid_date` 为目标日期。第 1 天是起报当天，第 7 天是起报日期后第 6 天。
- `eto` 和 `etc` 分别为逐日 ET₀ 和 ETc，单位为 mm/d。水稻生长季内（`rice_season = 1`），ETc 等于当月 `kc` 乘以 ET₀，生长季外留空。
- `_q05`、`_q10`、`_q25`、`_q50`、`_q75`、`_q90`、`_q95` 表示对应的百分位数。第 5 和第 95 百分位数给出单日 90% 预报区间，计算时固定 Kc。

用于田间灌溉时，先核对输出中的代表站和作物系数，再结合有效降雨、田面水深和渗漏量确定灌水量。

## 模型评价与使用

2020 年检验中，315 个训练站和 133 个留出站的逐日 ET₀ 均方根误差分别为 0.756 和 0.768 mm/d。评价模型使用 2015 年 3 月至 2018 年 12 月的数据训练，用 2019 年数据验证。随软件提供的模型使用全部 448 站截至 2020 年底的资料重新训练。站点划分、区间覆盖率和高需水日表现见[模型卡](MODEL_CARD_zh.md)。

[evaluation 目录](evaluation/README.md)提供评价与作图脚本、站点划分、逐月作物系数、日历匹配记录和汇总结果。

[VERIFICATION.json](VERIFICATION.json) 记录了软件与原始处理流程的对比结果。可在仓库目录运行 `python -m unittest tests/test_basic.py` 执行本地测试。

程序通过 HTTPS 读取中国天气网预报。设置定时下载前请核对数据提供方的使用条款。网页结构或天气用语变化会影响报文解析。

代码和权重采用 [MIT 许可](LICENSE)，软件引用信息见 [CITATION.cff](CITATION.cff)。
