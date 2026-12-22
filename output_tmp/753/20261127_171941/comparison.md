# 负荷辨识模型对比报告 — 800080270753_4206666832809/train

- 生成时间：2026-11-27 17:20:00
- 综合最优模型：**transformer**

## 指标矩阵（宏平均）

| model           |     mae |     rmse |      r2 |    sae |     f1 |   accuracy |   precision |   recall |   tp |   fp |   fn |   tn |
|:----------------|--------:|---------:|--------:|-------:|-------:|-----------:|------------:|---------:|-----:|-----:|-----:|-----:|
| history_profile | 270.214 |  408.693 |  0.5139 | 0.4709 | 0.9521 |     0.9537 |       1     |   0.9086 |  308 |    0 |   31 |  331 |
| proportional    | 908.647 | 1015.74  | -2.0024 | 1.5911 | 0.672  |     0.506  |       0.506 |   1      |  339 |  331 |    0 |    0 |
| ridge           | 234.267 |  337.805 |  0.6679 | 0.4099 | 0.9835 |     0.9836 |       1     |   0.9676 |  328 |    0 |   11 |  331 |
| transformer     | 201.366 |  293.41  |  0.7495 | 0.3222 | 0.9839 |     0.9836 |       0.974 |   0.9941 |  337 |    9 |    2 |  322 |

## 各指标最优

- mae: `transformer`
- rmse: `transformer`
- r2: `transformer`
- sae: `transformer`
- f1: `transformer`
- accuracy: `ridge`
- precision: `history_profile`
- recall: `proportional`

## 备注

- target_col=p1+p2+p3
- split_strategy=auto
- pbus_mode=raw (configured=auto, stage=default_raw)
- on_thr_w=57.086 (configured=auto)
- decision_thr_w=163.46 (configured=auto, model=transformer)
- post_min_on=1, post_fill_short_off=3 (configured=auto/auto)
