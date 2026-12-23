# rice-etc-forecast：输入县市名，得到未来 7 天参考作物蒸散量与水稻需水量

[English](README.md) | 中文

`rice-etc-forecast` 自动抓取中国天气网（weather.com.cn）的城市公众天气预报，预报当天及之后 6 天的：
- 参考作物蒸散量 ET₀（FAO-56/ASCE 短参考面）；
- 5%–95% 预报区间；
- 水稻需水量 ETc = Kc × ET₀（标准充分供水条件）。

使用时只需输入县市名。站点坐标、海拔、气候区和水稻逐月 Kc 都已配置好，预报时不需要任何气象观测资料。

输出示例（用 `examples/example_messages.json` 中的合成示例报文运行 `rice-etc json --input examples/example_messages.json`；实际使用时运行 `rice-etc forecast 武汉`；下面只摘录第一个地点的前几行）：

```text
地点: 武汉 湖北 (30.60N, 114.05E, 24 m) | 代表站 57494 | 稻作区 R2 | Kc 取自 57494 (0 公里)
可用往期报文: 6/6 | 模型: 滞后融合模型（当期 + 往期报文）
地点       发布日期  预见期(天)       预报日期   ET0  eto_q05 ... eto_q95     Kc  水稻季   ETc  etc_q05 ... etc_q95
武汉 2020-07-15        1 2020-07-15  4.90    3.13 ...    6.11  1.226     1  6.01    3.84 ...    7.49
...
```

## 安装

需要 Python 3.10 及以上。只用 CPU 即可，不需要 GPU。

```bash
pip install git+https://github.com/huakeji/rice-etc-forecast.git
# 或者
git clone https://github.com/huakeji/rice-etc-forecast.git && cd rice-etc-forecast && pip install .
```

## 使用

```bash
rice-etc forecast 武汉                    # 抓取今天的预报，输出 7 天 ET0、区间和水稻 ETc
rice-etc forecast 江陵 南昌 --out fc.csv  # 一次多个地点，结果另存为 CSV（也可存为 .json）
rice-etc forecast 南昌 --lang en          # 英文输出
rice-etc search jiangling                 # 查询地点（支持中文和拼音）
rice-etc update --file places.txt         # 只抓取并保存当天预报，适合每天定时运行
```

**地点名称**
- 写不写"县、市、区"都可以，例如江陵、江陵县都能识别。
- 名称重复时，用 `--province 湖北` 指定省份。
- 没有本地气象站的县，自动使用所属地级市的站点，并在输出中注明。

**往期报文**
- 中国天气网每天发布一次 15 天预报，同一天会被前几天的预报反复预报。模型同时使用当天的预报和前 6 天对同一日期的预报。
- 中国天气网不保存历史预报，所以每次抓到的预报都会保存在本地，默认路径是 `~/.rice_etc`，可用环境变量 `RICE_ETC_HOME` 修改。
- 第一次使用时还没有往期报文，程序自动改用专门训练的当期报文模型，误差约高 1.7%。
- 有 3 天往期报文时，误差比有全部 6 期往期报文时约高 0.6%；连续运行 6 天后即有全部往期报文（依据见 `VERIFICATION.json` 的 `history_effect`）。

建议每天定时运行 `update`，例子见 `examples/crontab.txt`：

```text
30 8 * * * rice-etc update --file /path/to/places.txt
```

**站点表以外的地点**：给出经纬度、海拔和中国天气网编码（编码可用 `rice-etc search` 查到）。气候区、稻作区和 Kc 取最近的水稻站。

```bash
rice-etc site --name 示范区 --lat 30.35 --lon 112.20 --alt 30 --code 101200802
```

**其他作物或自定义 Kc**：提供一个包含 `month, Kc[, season]` 三列的 CSV 文件，例子见 `examples/kc_other_crop.csv`。

```bash
rice-etc forecast 武汉 --kc-file examples/kc_other_crop.csv
```

**自备报文、不联网**：报文格式见 `examples/example_messages.json`。

```bash
rice-etc json --input examples/example_messages.json
```

**命令行参数**

| 参数 | 适用命令 | 含义 |
|---|---|---|
| `--province` | forecast、update | 重名地点的省份（如 江西 或 江西省） |
| `--file` | forecast、update | 地点表文件，每行一个地点 |
| `--offline` | forecast | 只用本地保存的预报和编码，不联网 |
| `--date YYYY-MM-DD` | forecast | 用某个已保存发布日期的预报（自动离线） |
| `--kc-file` | forecast、site | 用自己的作物系数（`month, Kc[, season]`）代替水稻 Kc |
| `--out 文件.csv` / `.json` | forecast、site、json | 保存结果表 |
| `--lang zh` / `en` | 全部 | 输出语言（默认中文） |

有地点失败时程序返回退出码 1，便于定时任务发现问题。

**Python 调用**

```python
from rice_etc import locate, forecast
place = locate("江陵")              # 坐标、海拔、气候区、稻作区、Kc
table = forecast(place)             # 抓取今天的预报，返回 pandas DataFrame
print(table[["valid_date", "eto", "eto_q05", "eto_q95", "etc"]])
```

## 输出

| 列 | 含义 |
|---|---|
| `issue_date`、`lead`、`valid_date` | 发布日期、预见期（1 = 发布当天）、预报日期 |
| `eto` | ET₀ 点预报（mm/d） |
| `eto_q05` … `eto_q95` | ET₀ 的 5%、10%、25%、50%、75%、90%、95% 分位数 |
| `kc`、`rice_season` | 该月水稻 Kc；是否在水稻季（1 是，0 否） |
| `etc`、`etc_q05` … `etc_q95` | 水稻需水量 ETc = Kc × ET₀ 及其分位数，只在水稻季给出 |

输出开头会列出地点信息、可用往期报文数量和所用模型。如果出现提示（例如距离水稻站太远），请留意。

## 模型与精度

**模型**
- 滞后融合 Transformer（Transformer+lag）：把当天预报和前 6 天对同一日期的预报，按日期用注意力融合。
- 点预报：3 个训练种子取平均。
- 预报区间：同一网络加 7 个分位数输出，3 个种子。
- 训练数据：六大稻区（梅方权等 1988 年的一级稻作区）448 个水稻站，2015 年 3 月至 2020 年 12 月的公众预报，目标值是由站点观测计算的 ET₀。

**精度**：用同一配置、只用 2018 年以前数据训练的模型，在 2020 年做样本外检验。检验分两类站点：315 个训练站，以及 133 个从未参与训练的站点。

| 指标 | 训练站 | 未参与训练的站点 |
|---|---|---|
| ET₀ 误差 RMSE（mm/d，第 1–7 天） | 0.756 | 0.768 |
| 当天 → 第 7 天 | 0.673 → 0.842 | 0.691 → 0.849 |
| Nash–Sutcliffe 效率系数 | 0.79 | 0.79 |
| 90% 区间实际覆盖率 | 88.5% | 87.4% |

- 详细说明见 [MODEL_CARD_zh.md](MODEL_CARD_zh.md)。`VERIFICATION.json` 记录了程序包与训练流程的逐项核验结果。

## 注意事项

- ET₀ 是参考作物蒸散量，ETc 是充分供水稻田的需水量，二者都不是灌水量。灌水量还取决于降雨、田面水层和渗漏。
- 预报精度随预见期增加而下降。需求最高的几天，点预报通常偏低。
- 抓取依赖中国天气网的页面结构，网站改版后可能需要更新本程序。请合理控制抓取频率；面向公众的业务服务可能需要获得数据提供方许可。下载使用经过证书验证的 HTTPS（证书来自 `certifi`）。
- 本仓库只包含模型权重、站点信息和 Kc 配置，不包含原始预报报文和气象观测资料。

## 许可与引用

代码和模型权重采用 MIT 许可，见 [LICENSE](LICENSE)。引用信息见 [CITATION.cff](CITATION.cff)。
