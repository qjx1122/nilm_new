# 负荷辨识模型对比报告 — 800080270753_4206666832809/train

- 生成时间：2026-12-21 11:47:28
- 综合最优模型：**ridge**

## 指标矩阵（宏平均）

| model           |      mae |     rmse |      r2 |    sae |     f1 |   accuracy |   precision |   recall |   tp |   fp |   fn |   tn |
|:----------------|---------:|---------:|--------:|-------:|-------:|-----------:|------------:|---------:|-----:|-----:|-----:|-----:|
| history_profile | 133.686  |  265.962 |  0.6933 | 0.2397 | 0.7845 |     0.7379 |      0.9891 |   0.65   |  364 |    4 |  196 |  199 |
| proportional    | 911.225  | 1032.2   | -3.6197 | 2.1521 | 0.8466 |     0.7339 |      0.7339 |   1      |  560 |  203 |    0 |    0 |
| ridge           |  81.8611 |  126.656 |  0.9304 | 0.0055 | 0.8401 |     0.751  |      0.7946 |   0.8911 |  499 |  129 |   61 |   74 |
| transformer     |  77.1189 |  127.068 |  0.93   | 0.0738 | 0.8062 |     0.7562 |      0.9675 |   0.6911 |  387 |   13 |  173 |  190 |

## 各指标最优

- mae: `transformer`
- rmse: `ridge`
- r2: `ridge`
- sae: `ridge`
- f1: `proportional`
- accuracy: `transformer`
- precision: `history_profile`
- recall: `proportional`

## 备注

- target_col=p1+p2+p3
- split_strategy=stratified_by_level
- pbus_mode=raw (configured=auto, stage=default_raw)
- on_thr_w=10.0
- decision_thr_w=10.0 (configured=auto, model=transformer)
- post_min_on=1, post_fill_short_off=0 (configured=auto/auto)
