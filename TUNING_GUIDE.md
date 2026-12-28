# TUNING_GUIDE.md — 工商业负荷辨识调参运维人话版（详细版）

> **给谁看**：完全不懂算法的工程师、运维、交付、现场实施同学。只要会 `复制粘贴 PowerShell 命令`、`用 Excel 打开 CSV`、`看懂“开/关”`，就能按本手册把一个从未见过的新设备从 0 接到生产，并判断能不能上线。  
> **版本**：v1.2 详细版（2026-09-10，对齐 `REPORT.md v1.1 + NILM_DATA_DICT v0.2.10 + REPORT_TEST 专题集 + base_optimal lag5[5,1,2,3,4]`）+ 五大核心参数（`pbus_mode / on_thr_w / decision_thr_w / post_min_on / post_fill_short_off`）自动定参专题详解与 `901` 边界复盘｜协议：`BOOTSTRAP.md v2.2`｜分支：`arena/01a0896c-nilm-new`  
> **一句话定位**：用总线侧 5 分钟电表（电压电流有功功率因数）去猜分路侧 15 分钟电表（某一路 `p1/p2/p3...` 的有功）此刻是“开 1”还是“关 0”、功率是多少瓦。模型只看过去 24 小时（96 点）的功率走势，不看高频谐波。

**怎么用本手册**：按顺序读，`Step 0-7` 是必做流水线（`Step1` 拆 `1a探数定阈(5min)+1b写配置`，仍计8步）；`§4-6` 是解释为什么；`§7-10` 是上线门禁与排障；`附录` 是可直接复制的模板。遇到报错先查 `§10 战史`，再查 `§11 FAQ`。

---

## 目录

1. [三个前置灵魂问题](#1-三个前置灵魂问题)
2. [数据：最少要什么、放哪、叫什么、要不要洗](#2-数据最少要什么放哪叫什么要不要洗)
3. [从 0 到上线的 8 步（粘贴即跑，含输出怎么验）](#3-从-0-到上线的-8-步粘贴即跑含输出怎么验)
4. [两个阈值与五大参数自动定参专题详解（pbus_mode / on_thr_w / decision_thr_w / post_min_on / post_fill_short_off）](#4-两个阈值与五大参数自动定参专题详解pbus_mode--on_thr_w--decision_thr_w--post_min_on--post_fill_short_off)
5. [模型怎么选（4 选 1 自动，为什么不能单押）](#5-模型怎么选4-选-1-自动为什么不能单押)
6. [推理后看哪两个表（能力 vs 交付）](#6-推理后看哪两个表能力-vs-交付)
7. [生产 7 项放行（缺一不可，含不合格长什么样）](#7-生产-7-项放行缺一不可含不合格长什么样)
8. [部署架构与日常运维（批量、断点、月历）](#8-部署架构与日常运维批量断点月历)
9. [通用模型：跨用户泛化验证与调优流程（pooled）](#9-通用模型跨用户泛化验证与调优流程pooled)
10. [战史：我们犯过的 8 个错（别再踩）](#10-战史我们犯过的-8-个错别再踩)
11. [常见问题 18 问](#11-常见问题-18-问)
12. [附录：模板与速查卡](#12-附录模板与速查卡)

---

## 1. 三个前置灵魂问题

| 问题 | 人话 | 怎么定 | 定错会怎样 |
|---|---|---|---|
| **① 目标是哪一路？`target_col`** | 分路 CSV 里 `p1/p2/p3/p4` 哪一列是你要猜的？必须去现场台账或点位表核实，不能看文件名猜、不能“先 p1 不行再换 p2 试” | 到现场看该设备下挂的分路编号，或让采集方给“终端-用户-分路”对照表；用 `pandas` 看 `pN` 的 `NaN 占比/非零中位` 交叉验证 | 2842 把 `p1+p2` 当目标训半个月，`infer SAE 0.372` 漂移全是 `p2` 带来的，目标改 `p1` 后 `SAE 0.0039` 消失，旧结论全降级（OQ-13） |
| **② 多少瓦算开？`on_thr_w`** | 功率超过多少瓦算“开 1”。默认 10W，工商业常用 50W | 看电器铭牌最小档功率或历史 `pN` 直方图：`p2` 稳态 709W 取 10W，`p1` 稳态 700W 取 50W，`p1+p2` 取 60W | 10W 太低→小抖动算开，`P` 虚低 0.44；400W 太高→低档开机算关，`R` 暴跌 0.43（2844 6月） |
| **③ 有没有 30 天“同一天都有数”的数据？** | 总线和分路**同一天**都质量达标才算一天有效 | 先各跑 `branch_sessions` 看 `pN` 有效天，再看质量报告双达标天 | 2844 总线断录 294 天（2025-07-30~2026-05-21 空 7056h），分路那 39 天却有数，59 天“各玩各的”被 `DATA_QUALITY_FAILED 69.63<70` 直接拦 |

> **800 的血泪**：`800080270800` 分路不在 `p1/p2/p3`，12 篇 `p1` 分析（`F1 0.77/0.78 lag5 0.75`）全部降级暂停（OQ-16）。**新设备第一步一定先定 target_col，别先跑，后面全返工。**

---

## 2. 数据：最少要什么、放哪、叫什么、要不要洗

### 2.1 目录与命名（写错一个字符就 `INVALID_FILENAME` 失败隔离）

```
data/
├── trains/900080270900_4200000000001/          ← 训练用（必须同时有总线+分路）
│   ├── e241_900080270900_4200000000001-Ch1-250710-260630.csv   ← 总线，RE_BUS
│   └── 4200000000001-250710-260630.csv                         ← 分路，RE_BR
└── infers/900080270900_4200000000001/          ← 推理用（总线必有，分路有则仅评估）
    ├── e241_900080270900_4200000000001-Ch1-260701-260731.csv
    └── 4200000000001-260701-260731.csv  ← 可选，有就离线算分
```

**正则（代码硬校验，勿改）：**
* 总线 `RE_BUS: ^e241_(?P<device>[^_]+)_(?P<user>[^-]+)-Ch\d+-\d{6}-\d{6}(-1|-infer)?\.csv$` 示例 `e241_800080252842_4206894986488-Ch1-260604-260611.csv`
* 分路 `RE_BR:  ^(?P<user>[^-]+)-\d{6}-\d{6}(-1|-infer)?\.csv$` 示例 `4206894986488-260604-260611.csv`
* 带 `-1/-infer` 后缀的不参与合并，会告警；`ChN` 只是通道号，不代表物理量

**时间列：** 总线 `event_time`（5min，288点/天，常见 00:04:59 随机秒偏移，代码自动归桶），分路 `time`（15min 整点 00:00/00:15… 96点/天，naive 无时区，内部一致即可）

### 2.2 字段最小集（缺了自动置 0，不用你手工补）

| 侧 | 文件里叫什么 | 翻译后叫什么 | 单位 | 必有 | 缺了会怎样 |
|---|---|---|---|---|---|
| 总线 | `load_iden_data9` | `ua` | V | 尽量有 | 缺 `45(ub)/37(ib)/44(pfb)` 时日志 `MISSING_COLUMN_ZERO_FILLED` 并置 0（284x 实测 3 列缺失，B相人为删，置0为设计） |
|  | `load_iden_data1` | `ia` | A |  |  |
|  | `load_iden_data7` | `pa` | W |  |  |
|  | `load_iden_data8` | `pfa` | - |  |  |
|  | 同理 `45/81`→`ub/uc`，`37/73`→`ib/ic`，`43/79`→`pb/pc`，`44/80`→`pfb/pfc` |  |  | `multiplier 0.001` 已配：原始 916 → 0.916 |
| 分路 | `p1..pN` | `branch_p` | W | 是 | 复合目标 `p1+p2` 按 `skipna=False` 行累加（任一 NaN→目标 NaN） |

> **倍率**：`实际物理量 = 文件原始值 /1000`（官方点位表确认）。`P/(U·I·PF) ≈1.065` 为 OQ-11 待核对，不阻断。

### 2.3 多久才够（硬门槛 vs 经验值）

* **硬门槛（代码算，不过就 `DATA_QUALITY_FAILED`）**：覆盖率 ≥0.15、缺失率 ≤0.9、质量分 ≥70（`min_score 70`，2026-08-18 由 10 上调，逐天质量表与门禁共用）。推理不设门禁。
* **经验下限（能出可信推理）**：**双达标天 ≥30 天**（总线与分路同一天都 ≥70 分）。2842 107天（84%开）、2844 45天（71%开）、778 27天（100%开）、789 15天（100%开）均达标。少于 10 天别训，`off_day_weight 3.0` 加权已证伪（fp 258→299 更差，3 个全关天加权不产生新信息，还把开机日权重挤到 0.898 伤幅值 `MAE+16%`）。
* **时间窗口**：训练 `2025-07-10~2026-06-30`，推理 `2026-07-01~07-31`，训练必须 `<` 推理起点（防泄漏，`_default` 已配 `train exclude 07-01~12-31` / `infer include 07-01~12-31`）。
* **粒度**：总线 5min→15min `mean(pf重算)` 聚合，`agg_strategy.json` 留痕；分路保持 15min 不插值（硬禁令）。

### 2.4 要不要自己洗数据

**完全不用。** 流水线自动：哨兵 `-2147483648/2147483647→NaN` → `clip_negative` 裁负功率 → `max_gap_interp 2` 补 2 点以内缺口 → 5→15min 聚合 → 对齐去重。洗完落 `cleaned/{bus,branch}_cleaned.csv` 给你抽查，`save_cleaned_csv true` 可关。

---

## 3. 从 0 到上线的 8 步（粘贴即跑，含输出怎么验）

> 以新用户 `900080270900_4200000000001` 猜 `p2`（`Step1a` 已定 `on_thr 10W`）、初始 `decision 30W`，用最稳的 `base_optimal.yaml`（`lags[5,1,2,3,4] + 4模型择优`，已合入 `default.yaml` 全局，对 4 户零污染已验）为例。Windows 用 PowerShell，Linux/macOS 把 `Select-String` 换 `grep`。
> **懒人一键（等价 Step 2→3→5→4，含阈值双链）：** `python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219` 或 `.\scripts\one_click_733.ps1`（缺 `time_filters.json` 条目自动补 `p1/10/30/day_gate`，`--help` 看 `--stage/--force/--skip-*`；`*` 通配已用 `threshold_sweep v2026-09-19 glob` 兼容 PowerShell `OSError`）——单行即走完下述 4 步。

### Step 0 拉代码与自检（每次开工必做，BOOTSTRAP 开局仪式）

```powershell
git fetch origin; git checkout arena/01a0896c-nilm-new; git pull origin arena/01a0896c-nilm-new
git status; git log --oneline -3
# 期望分支 arena/01a0896c-nilm-new，tip 含 TUNING_GUIDE v1.x
python -c "import json,pathlib;cfg=json.loads(pathlib.Path('configs/time_filters.json').read_text(encoding='utf-8'));print('default train',cfg['_default']['train']);print('800 PAUSED',cfg['800080270800_4200904302272'].get('_OQ16_PAUSED'))"
# 期望 default train exclude 07-01~12-31，800 PAUSED True
Test-Path configs/base_optimal.yaml; (Select-String -Path configs/base_optimal.yaml -Pattern "lags").Line
# 期望 True，lags: [5,1,2,3,4]
```

### Step 1a 探数定 `on_thr_w`（5分钟，冻结答案，Step1前必做）

> **为什么单列一步**：`on_thr_w` 是**改答案**（`target→target_state`），改后需重训重审计；而 `decision` 是改判卷可离线扫。`§1②` 已讲三档，新户常默认抄 `10W` 致高功率路 `P 0.44 / SAE 0.37` 返工（`OQ-13`）。本步 `5分钟粘贴即跑` 把 `铭牌+直方图+branch_sessions` 固化为可审计动作，产 `on_thr` 再进 `Step1b`。

```powershell
# 1) 分路直方图与分位数（看双峰：0附近尖峰 vs 开机峰；5min）
python -c "import pandas as pd; p='data/trains/900080270900_4200000000001/4200000000001-250710-260630.csv'; s=pd.read_csv(p)['p2'].dropna(); print(s.describe(percentiles=[.5,.9,.95,.99])); print('NaN',s.isna().mean()); print('非零中位',s[s>10].median(),'5%分位',s[s>10].quantile(0.05)); s.hist(bins=80, range=(0,1000))"
# 2) 已有一次训练后看开机段最小/均值（与直方图互证）
# outputs/900080270900_4200000000001/train/*/branch_sessions.csv  看 p2 开机段 min/mean 功率
# 3) 台账铭牌最小档对照
```

**判据（按 §1② 三档速查）：**

| 场景 | `on_thr` | 何时用 | 本项目锚 |
|---|---|---|---|
| 低功率/有无电 | **10W** | 待机 `0-10W`，开机 `≈700W` 双峰清晰 | `2844 p2 / 778 p2 / 800080270815 p1` |
| 高功率/干不干活 | **50W** | 待机纹波 `20-40W` | `2842 p1` |
| 复合和 `p1+p2` / `p1+…p6` | **60W / 10×N** | 和的最小档 | `789 p1+p2 60W`；`p1+…p6` 先看和的直方图 |

* **取法**：`待机带上沿+余量` 且 `≤ 最小开机功率×0.3`。例 `非零中位709W / 待机0-8W →10W`；`待机0-35W→50W`。
* **自动模式（`"on_thr_w": "auto"`）**：新户不确定铭牌/待机幅值时，可配 `"auto"`（`auto_run_steps2to5.py` 新户默认），训练前自动在对数功率域做 Otsu 双峰寻谷并输出**黄色高亮日志**（双峰清晰）或**红色告警日志**（多档辅机/低分离度，提示人工按台账复核），显式数值配置 100% 优先。
* **冻结**：定后即入 `Step1b`，后续 `Step4` 只扫 `decision`，勿为追 `F1` 再动 `on_thr`。

### Step 1b 写配置（唯一可信源 `configs/time_filters.json`，优先级 `user_key > _default`）

```json
"900080270900_4200000000001": {
  "target_col": "p2",
  "on_thr_w": "auto",
  "decision_thr_w": "auto",
  "pbus_mode": "auto",
  "post_min_on": "auto",
  "post_fill_short_off": "auto",
  "quality": {"day_gate": true, "min_on_day_ratio": 0.2},
  "train": {"include": [["2025-07-10","2026-06-30"]]},
  "infer": {"include": [["2026-07-01","2026-07-31"]]}
}
```

* `target_col` 必填；`on_thr_w` 与 `decision_thr_w` 均遵循**完全向后兼容、显式优先、全程留痕**：
  * **显式数值 100% 优先**：已确认数值（如 `"on_thr_w": 50.0, "decision_thr_w": 30.0`）原样生效，绝不被自动改写；`on_thr_w` 未写时保持历史硬编码默认 `10.0` 向后兼容；
  * **`"decision_thr_w": "auto"`（默认，双阶段收口保证 `train` 与 `infer` 100% 一致）**：
    1. 训练阶段在选定推理模型的 `val` 验证集（零测试集泄漏）执行带物理护栏（`val_recall ≥ 0.95`、`≤ 0.80 × P10(y_on)` 兼容多路求和局部启停、最小增益门 `0.003` + 全关日 FP 优先；`pbus_mode="scaled"` 另设高分平台期抗漂移裕度）的判决链寻优，全量候选表写入 `train/meta.json`；
    2. 一键脚本 `auto_run_steps2to5.py` 完成 Step 5 推理后，若 `infer` 含分路真值（离线验收场景），自动执行 `(val + infer)` 双链联合寻优（统一共享训练集物理上限 `train_upper_guard_w = 0.80 × P10(y_train_on)`；双链同峰/宽交集时联合稳健选点，**跨季双链异峰时自动解除历史旧季节 `val` 的窄缝否决、遵循 Step 4 铁律按当期 `infer` 链定阈**）并**零重训原子同步刷新** `train` 与 `infer` 双侧全部状态列、日表、策略表与 `meta.json`（保留 `decision_thr_w_val_initial` 留痕，不触碰 `test` 折），确保双侧 `decision_thr_w` 完全一致且通过 `audit_user_run.py` 全绿门禁；也可随时用 `--stage sync-thr [--decision-thr 400]` 毫秒级零重训同步，或加 `--save-config` 自动备份并写回 `configs/time_filters.json`；常规微调输出**黄色提示日志**，跨季双链异峰、大跨度跨期偏移、显式覆盖或召回退化时输出**红色/黄色高亮日志**（也可配 `"on_thr"` 显式锁定沿用 `on_thr_w`）。
* `pbus_mode` 默认 `"auto"`（推荐）：采用**零泄漏三步验证闭环**——① 不依赖易误伤的静态千瓦阈值盲跳，所有用户默认统一先跑抗漂移基态 `"raw"`（`pbus` 未缩放 + 物理零点锚定，绝大多数用户如 `2842/2844/856/870/778` 一遍即完稳留 `"raw"`）；② 仅当 `train + val` 检测到序列模型真实欠拟合信号（`R²` 与 `val MAE` 双双显著劣于 `ridge/history_profile` 基线，或预测坍缩，如 `733`）时，才启动候选 `"scaled"` 重训；③ 候选 `"scaled"` 在 `val` 验证集（严禁看 `test`）与刚跑完的 `"raw"` 正面对决，**必须同时满足「`val MAE` 实质改善（相对下降 ≥5%）」与「`val F1` 不退化（跌幅 ≤0.015）」才打印红色高亮日志切换为 `"scaled"`**（若像 `778` 出现关机虚报激增、`val F1` 下跌超限，则自动拒绝切换并保留抗漂移的 `"raw"`）；推理自动继承训练产物模式。也可手工指定 `"raw"` 或 `"scaled"` 锁死（切换后须加 `--force` 重训重推）。
* `post_min_on` 与 `post_fill_short_off` 支持 `"auto"`（`auto_run_steps2to5.py` 新用户默认 `"auto"`，未写时保持历史硬编码默认 `1/3` 向后兼容，显式整数 `0..96` 100% 优先且二者可独立解耦配置）：配置 `"auto"` 时执行**零泄漏两阶段自动确定**——① **阶段一（训练连续时间块真值物理定界）**：在非测试集连续 `15min` 时间块真值上统计开态游程与日内短关态游程，用真值自回放约束（`GT_On_Loss(m) ≤ 0.5%` 锁死 $M_{\max}$；`GT_Bridge_Ratio(k) ≤ 1.0%` 及日内真停机桥接率锁死 $K_{\max}$）为间歇循环/午休停机负荷收窄 $K_{\max}$、为连续长班次工业机组放开 $M_{\max}$；② **阶段二（验证集按模型协同校准 + 奥卡姆正则）**：在安全盒 $\{ \le M_{\max} \} \times \{ \le K_{\max} \}$ 内与 `decision_thr_w` 协同寻优，施加召回护栏（`≥0.95`）、**全关日防桥接护栏**（`off_day_fp(c,m,k) ≤ off_day_fp(c,m,0)`）与惰性保持门（无实质增益保持锚点 `(1, min(3, K_max))`），推理阶段按模型自动继承并支持双链收口同步（`--stage sync-thr [--min-on M] [--fill-off K]`）。
* `day_gate true` 全局默认（优先级 `day > train_range > full`），`min_on_day_ratio 0.2` 防“无可学开机模式”（2844旧池 31%→71%已验）。
* `train/include` 为闭区间，`YYYY-MM-DD` 自动扩到 00:00-23:59:59。

### Step 1c 数据集切分：策略选择、按档位划分及天数/指标解读

在一键训练命令中显式启用自动切分：

```powershell
python scripts/auto_run_steps2to5.py --user-key 900080270900_4200000000001 --split-strategy auto --stage train --force
```

也可在该用户的 `configs/time_filters.json` 条目中配置 `"split_strategy": "auto"`；显式 CLI 参数会通过本次 overlay 覆盖配置。数据集切分以**自然日**为单位，日内 15 分钟点不会随机拆散。切分只决定哪些日期用于模型拟合（train）、早停/自动定参（val）和最终评估（test）；因此它也会间接改变 transformer 早停结果、`pbus_mode="auto"` 的验证集胜负、以及 `decision_thr_w` / 后处理参数的自动校准结果。

#### 可选策略与默认比例

| `split_strategy` | 划分方式 | 适用/注意 |
|---|---|---|
| `stratified_day` | 按星期几分组，每组内按时间顺序按比例分配 | 历史默认；不同星期组分别取整，汇总天数不一定精确等于整体比例，也不会保证每折是单一连续时间块 |
| `time` | 按日期整体顺序切成 train→val→test | 简单时序基线；不主动照顾开/关覆盖与每日质量 |
| `auto` | 结合每日质量、连续块/天然断口、目标日开关状态搜索 val/test 连续块，剩余日期进入 train | 推荐用于希望验证/测试保持时间连续、且需要质量与工况约束的场景；不保证永远优于其他策略 |
| `stratified_by_state` | 按日开/关状态分组，再在状态子序列内按时间分配 | 有足够开日、关日时用于改善工况覆盖；仍受状态稀缺与日历聚集限制 |
| `stratified_by_level` | 按每日目标开机均值构建档位，未开机单独分层，各层按日期顺序切分 | 单用户/批量CLI均支持；固定数值开启阈值；标签知情覆盖评估，不是严格未来外推 |
| `stratified` | 按月份分层，各层日期顺序切比例 | 各月份分别取整，注意跨年同月份合组 |
| `global_stratified` | 按既有100日比例序列分配日期 | 非随机策略，不保证各档覆盖 |

`split_ratios` 是**目标比例**，缺省为 `[0.6, 0.2, 0.2]`，不是实际天数的硬承诺。日数取整、弹性配额、连续块约束、质量/工况覆盖以及各策略的分组方式都会使实际比例偏离目标。特别是：

* `stratified_day` 是“每个星期几的子组分别取整后合并”；不能用整体 `N×比例` 直接推断汇总日数。
* `auto` 要搜索符合约束的连续 `val/test` 日期块。遇到开/关日集中在特定时期、天然缺数断口或锚定日期时，最优可行配额可能与目标比例不同；剩余日期分给 train。
* **看到 40/11/11、23/6/6 等分配，先核对本次生效的 `split_ratios` 和切分诊断，不要仅凭 `auto` 名称认定是 6:2:2。** CLI 未显式传比例时，仍可能由用户配置或 overlay 覆盖；应检查本次训练目录的 `meta.json`、split 决策报告和实际 overlay 配置。日志中的 `train=3827, val=1054, test=1054` 是有效点/样本口径，不等于天数；以 `[AUTO-SPLIT] train=...d | val=...d | test=...d` 或诊断中的 `quotas_days` 读天数。

#### 单用户和批量训练：按档位划分选项

两个入口现在都支持`--split-strategy stratified_by_level`，其余策略不变，未传仍沿用原配置/入口默认。新策略底层设计见文末“目标负荷档位构建完整设计与按档位划分数据集”。

单用户仅训练（`auto_run_steps2to5.py`）：

```powershell
python scripts/auto_run_steps2to5.py --user-key 800080252842_4206894986488 --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs --stage train --split-strategy stratified_by_level --on-thr 10 --force
```

批量用户仅训练（仅配置内用户，`run_batch_users.py`）：

```powershell
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs --stage train --config-users-only --split-strategy stratified_by_level --on-thr 10 --force
```

批量入口加`--user-key <完整键>`也可只训练指定一户；`--stage all`可执行原有训练/推理链，但数据划分只发生在训练阶段。两侧命令都不把infer数据加入训练划分。

- 10W只是示例，需使用适合该目标的固定开启阈值。已有配置为数值on_thr_w可不传--on-thr；配置auto或新户默认auto时必须显式给正数，单用户入口在创建overlay/启动训练前报错，批量按户记录失败并继续处理。配置直接调用训练底层仍有auto保护。
- CLI优先于JSON，已有用户默认使用本次overlay，不回写原配置；新用户保持原有补配置行为。`--save-config`可按既有机制保存显式档位策略，批量仍复用单用户链路并统一汇总；不是只有本次临时有效的未识别字符串。
- `--force`用于忽略旧_DONE确保真正重跑；仅更改策略而复用旧完成目录，不能认为新划分已执行。新策略参数power_level_split及split_ratios仍在用户JSON/_default配置，无额外CLI参数：abs_gap/relative_gap默认100W/0.2，margin_w/margin_ratio默认30W/0.05。分组用观测档位，裕度不改变分层归属。
- 合格训练候选日按档位分层，每层日期升序比例划分；每档取整、稀有档、整日锚定/空集修复及特征剔除都可能造成比例偏差，不保证所有档位三集均有。禁止日内拆分锚定，未开机日单独分层。
- 检查训练目录power_level_split.json、power_level_split_days.csv和meta.json的split_decision.power_level_split，对照实际日期及各档天数；旧输出不会自动升级。
- 此策略使用候选池目标标签识别层，包括待划为val/test的日期，属于目标知情分层。各split独立构建特征，但这不等同完全零测试标签参与，不得按test指标反复调整档位参数。严格未来泛化请另验time策略。全量训练+推理分析power_bins.csv只供描述，不作为本策略输入。

#### 如何判断“自动切分后更差”是真退化还是评估集换了

1. **先核对样本池**：看 `day_gate.json` / 质量报告里的双达标天数、剔除日期、开机日/全关日数。门禁后有效天数才是切分分母；全关日为 0 时，任何策略都不可能提供“全关日覆盖”。日内仍可能有夜间关态点，所以“没有全关日”不等于“没有负样本”。
2. **核对日期边界**：以每日 CSV 的 `split,date` 列比较两次运行。不同策略可能把同一天放进不同折；两份 test 的均值若来自不同日期，不能视为同一测试集上的模型优劣。
3. **核对自动参数**：若 `on_thr_w`、`decision_thr_w`、`post_min_on`、`post_fill_short_off` 或 `pbus_mode` 也设为 `auto`，不同 val 日期可能选出不同参数/模式。阈值和后处理会直接改变 F1、precision、recall；`pbus_mode` 与早停会改变模型预测。此时不是只比较了切分策略。
4. **做配对比较**：要估算切分本身的净影响，固定随机种子、目标阈值、后处理参数和 `pbus_mode`，只改变 `split_strategy`；按相同日期、相同模型比较每日 MAE/RMSE/F1。对同一测试集之外的日期，不要混算平均值。自动切分显示较低分也可能只是它选中了更难、时间更靠后的连续评估段；这可能是更严格、更贴近未来的测试，而不必然说明模型整体能力下降。

**752 用户案例（2026-11-26 日志）**：门禁后为 **35 个双达标日，35 开 / 0 关**；`auto` 报告 train/val/test=`23/6/6`，非自动 `stratified_day` 的点数对应约 `21/7/7`。因此本例没有可供折间均衡的全关日，差异主要是日期区块与折大小变化。两次最终的 `state_thr` 约 `16.33/16.312`、`decision_thr` 约 `18.7/18.84`、`post_min_on` 分别为 `1/2`，`pbus_mode` 都是 `raw`；仍非完全同参数对照。控制台 test 汇总中 transformer MAE/F1 是自动 `5.858/0.9909`、非自动 `5.621/0.9974`，只是小幅差异；ridge MAE 分别 `9.661/5.943`，相对差距较大。每日配对后有升有降，且测试日期并不完全相同，故不能仅凭这两组汇总认定 `auto` 造成普遍退化。

**排查清单**：保留每次运行的 overlay JSON、`meta.json`、`day_gate.json`、每日指标 CSV；先确认有效日期与实际比例，再比较重叠测试日期。若想验证上线风险，应同时报告连续后期 test，而不能只选择容易的散布日期来抬高平均分。

### Step 2 训练（`--user-key` 即单用户批量，同代码路径）

```powershell
conda activate test_gpu   # 或你的 env，有 CUDA 自动用 GPU，CPU 亦可（6→22min）
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs --user-key 900080270900_4200000000001
```

**期望日志（对照 2842/2844 实录）：**
* `批量[train] 900080270900_4200000000001 -> OK`（`DATA_QUALITY_FAILED` 即门禁拦，看 `quality_report`）
* `滑窗按时间连续段构造：N段 M窗`（W-1 修复，2842 是 12/7/11/2 段，4666 窗）
* `best=ridge/history/transformer` 之一，无 `PRED_COLLAPSED(带宽<on_thr)` / `UNDER_TRAINED(<500步)` 告警，早停 `ep 40-79` 正常。

**落盘**：`outputs/900080270900_4200000000001/train/<timestamp>/` 含 `metrics_by_split.csv`/`metrics_daily.csv`/`metrics_daily_chain.csv`/`train_predictions.csv`/`branch_sessions.csv`/`train_window_index.csv`/`day_gate.json`/`_DONE`。

### Step 3 窗口连续性自检（金标准，W-1 是否生效）

```powershell
python -c "import pandas,glob;f=sorted(glob.glob('outputs/900080270900_4200000000001/train/*/train_window_index.csv'))[-1];w=pandas.read_csv(f);s=pandas.to_datetime(w.win_end)-pandas.to_datetime(w.win_start);print('windows',len(w),'cross_gap',(s>pandas.Timedelta('23h45m')).sum(),'max',s.max())"
# 期望 cross_gap 0，max 23.75h（L96）。2842 修复前 1045 跨洞最长 231 天，修复后 0。
```

### Step 4 选阈值（不动模型，零成本离线扫，核心）

```powershell
# test 链（train_predictions.csv，按 split 分块重放，防段边界跨块回填假错）
# * 通配由脚本内部自动展开（v2026-09-19已兼容 PowerShell/bash；建议加引号防止 bash 提前展开）
python scripts/threshold_sweep.py --csv "outputs/900080270900_4200000000001/train/*/predictions/train_predictions.csv" --pred-col pred_transformer --state-col pred_state_transformer --split test --thresholds 10,30,50,100,150,200,300,400,500 --min-on 1 --fill-off 3
# infer 链（inference_result.csv）
python scripts/threshold_sweep.py --csv "outputs/900080270900_4200000000001/infer/*/predictions/inference_result.csv" --pred-col pred --state-col pred_state --thresholds 10,30,50,100,150,200,300,400,500
# 若仍报 OSError: Invalid argument: '.../*/predictions/...'：PowerShell 未展开通配，请升级 scripts/threshold_sweep.py（已支持 *?[] 通配取最新）
# 或用显式路径：
# $csv=(Get-ChildItem outputs/800080270733_4206673297219/train/*/predictions/train_predictions.csv | Sort-Object | Select-Object -Last 1).FullName; python scripts/threshold_sweep.py --csv $csv --pred-col pred_transformer --state-col pred_state_transformer --split test --thresholds 10,30,50,100,150,200,300,400,500 --min-on 1 --fill-off 3
```

**怎么选（以 2844 p2 为例，人话）：**
* 扫完看 `F1 - R - off_fp` 曲线：`10→150 F1 0.8904→0.9292` 单调升，`off_fp 140→56 (-60%)`，`R≥0.993` 全程不破 `0.95`。
* 峰在 500（`F1 0.9585`）但贴 `R 0.95` 且边界贴真值密集带 `[500,700) 205点`，季节一漂就破。稳健点 `400`（`F1 0.9548 让0.0037，R余量0.03，fn 21 vs 41减半，off 18`）更抗漂。
* **结论**：`R≥0.95` 且 `test链不净降` 的最大 `F1` 档即稳健点。定后改 `time_filters.json` 该户 `decision_thr_w` 并 `git commit`，下月自动用新阈（月扫 SOP）。
* **铁律（2026-11-18 733 实证）**：`decision_thr_w` 必须以 **infer 链**扫出的最优为准，**禁止套用训练 test 链最优值**。训练期（4–6 月）与推理期（8 月）`pbus` 基线漂移时，两链最优可差数倍（733：test 最优 150、infer 最优 400；用 150 推理 F1 0.967，用 400 回 0.985 与旧版持平）。双链同峰（如 815 的 50）可直接落盘；双链异峰时以 infer 链为准，test 链仅作能力对照。

**实战解读：800080270815 双链（test 670点7天 / infer 1423点16天，2026-09-20）——逐行读日志、五步定阈（本例最优 50W）：**

> 日志来源：`python scripts/auto_run_steps2to5.py --user-key 800080270815_4206668913762` 自动触发的两段 `threshold_sweep`（一键 `Step4 test链 + infer链`）。

```text
[RUN] ... threshold_sweep.py --csv outputs/800080270815_.../train/.../train_predictions.csv --pred-col pred_transformer --state-col pred_state_transformer --split test --thresholds 10,30,50,100,150,200,300,400,500 --min-on 1 --fill-off 3
split 过滤: test（4211 → 670 行）
文件: outputs/800080270815_.../train/.../train_predictions.csv
自描述 decision_thr_w: [30.0] | on_thr_w: [10.0]
数据: n=670 点（剔除 NaN 0 行），7 天（全关天 2：2026-07-11, 2026-07-12）
判决链复现校验（thr=30, min_on=1, fill_off=3）: pred_state 逐位一致 ✓
== 阈值扫描（判决链 = decision_thr_w + min_on=1 + fill_off=3）==
  thr  tp  fp  fn  tn  precision  recall     f1  off_day_fp  on_day_fp
 10.0 241 255   0 174     0.4859  1.0000 0.6540         137        118
 30.0 241 110   0 319     0.6866  1.0000 0.8142          89         21
 50.0 241  73   0 356     0.7675  1.0000 0.8685          63         10
100.0 138   0 103 429     1.0000  0.5726 0.7282           0          0
150.0   0   0 241 429     0.0000  0.0000 0.0000           0          0
...500 同 150
== fp 幅值分布（ts=0 且 pred≥10W，raw 判态）==
      band  count  pct
  [10, 20)     94 42.7
  [20, 30)     16  7.3
  [30, 50)     41 18.6
 [50, 100)     69 31.4
```

```text
[RUN] ... threshold_sweep.py --csv outputs/800080270815_.../infer/.../inference_result.csv --pred-col pred --state-col pred_state --thresholds 10,30,50,100,150,200,300,400,500
数据: n=1423 点，16 天（全关天 3：2026-07-19, 2026-08-01, 2026-08-02）
  thr  tp  fp  fn  tn  precision  recall     f1  off_day_fp  on_day_fp
 10.0 499 612   0 312     0.4491  1.0000 0.6199         225        387
 30.0 499 227   0 697     0.6873  1.0000 0.8147         125        102
 50.0 498 130   1 794     0.7930  0.9980 0.8838          54         76
100.0 121   1 378 923     0.9918  0.2425 0.3897           0          1
150.0   0   0 499 924     0.0000  0.0000 0.0000           0          0
...500 同 150
      band  count  pct
  [10, 20)    236 47.0
  [20, 30)     41  8.2
  [30, 50)    104 20.7
 [50, 100)    120 23.9
```

*人话翻译：*
* `n=670 7天 / 1423 16天` 中各有 `2/3` 全关天，用于算 `off_day_fp`（全关天仍报开，最招投诉）；`670@15min≈7天` 即 `test` 折大小。
* `自描述 [30.0]` 是库里现阈（待优化），`on_thr 10` 是真值线；`复现校验 ✓` 说明 `pred + 30W + 1/3 游程` 重算的 `pred_state` 与产物逐位一致，可信。
* `precision=TP/(TP+FP)` 报开准不准，`recall=TP/(TP+FN)` 该开漏多少，`F1` 综合；`off/on_day_fp` 分全关/开机天的虚报。
* `幅值分布` 只统计 `真关(ts=0)且raw pred≥10W` 的裸虚报分桶，预判 `30→50` 能砍掉哪段。

*五步定阈（本例 50W 最优，30W 可回退，≥100W 禁用）：*
1. **定天花板**：`100→150` 时 `TP 241→0 / 499→0，F1 0.72/0.38→0` 瞬间归零 → 模型值域不过100W（`[50,100) 69/120个FP，[100,200) 0/1`），可用区间仅 `10-100`，`150-500` 五档直接不可用；
2. **守召回底线**：`recall<0.95` 即漏报（`100W` 时 `0.57/0.24，FN 103/378` 不达标，排除）；
3. **在 `recall≥0.95` 中取 `F1` 最高**：`10/30/50` 均 `1.0/0.998`，`50W F1 0.8685/0.8838 最高`；
4. **同 `F1` 比全关虚报**：`30→50` 时 `FP 110→73 /227→130，off 89→63(-29%)/125→54(-57%)，precision 0.68→0.76/0.79`，`FN 0` 零代价，属帕累托更优；
5. **幅度复核**：`42.7%FP在[10,20) +7.3%[20,30)=50%` 低幅幻觉，`30→50` 砍 `[30,50)18.6%` 后仍留 `[50,100)31.4%` 难切部分，再往 `100` 切必误伤真开点。

| thr | test F1 | infer F1 | FP总量 | off+on | recall | 结论 |
|---|---|---|---|---|---|---|
| 10 |0.654|0.619|255|612|1.0|虚报过半|
| **30 现状** |0.814|0.814|110|227|1.0|可用但非最优|
| **50 推荐** |**0.868**|**0.883**|**73**|**130**|**1.0/0.998**|**F1+0.05/+0.06，FP-33%/-42%零漏报**|
| 100 |0.728|0.389|0|1|0.57/0.24|漏 `103/378` 不可用|

*两链同峰 `50` 且同向增益，无跨期漂移，可放心落盘 `time_filters.json: "decision_thr_w": 50.0`（改判卷线不需重训，下次 `infer` 自动用 50W，重跑 `audit` 见 `metrics_daily_chain @50W`）。`50W` 仅对本户有效，别抄他户；按月历每月1号双链重扫，漂移`>20W`即更新。

### Step 5 推理

```powershell
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs --user-key 900080270900_4200000000001 --stage infer
# 或 --stage all 一键 train→infer；有分路真值则自动产 offline_metrics.json + 双日级表
```

**交付物**：`infer/<ts>/predictions/inference_result.csv` 12 列契约 `timestamp,user_id,target,target_state,on_thr_w,pred,pred_state,decision_thr_w,pred_prob + infer_model`，`pred_state 0/1` 即交付列，`decision_thr_w` 自描述。

### Step 6 审计（一键门禁，T1-T4 / I1-I10）

```powershell
# 形式 A：--run-root 已是用户目录（含 train/infer，单用户最常用；v2026-09-18 已兼容）
python scripts/audit_user_run.py --run-root outputs/900080270900_4200000000001 --expect-n 2629 --expect-confusion 1036,77,21,1495 --expect-off-day-fp 18 --baseline-run outputs/900080270900_4200000000001
# 形式 B：--run-root 为父目录（批量 outputs 含多用户）则需 --user-key 指名
python scripts/audit_user_run.py --run-root outputs --user-key 900080270900_4200000000001 --expect-n 2629 --expect-confusion 1036,77,21,1495 --expect-off-day-fp 18 --baseline-run outputs --user-key 900080270900_4200000000001
# 若报“期望唯一用户目录 实际:['infer','train']”：说明把用户目录当成了父目录传入，已在 v2026-09-18 修复兼容——形式 A/B 均可；旧版请改形式 B 或升级代码
# 模板：T1计数和==段行数 T2 tp+fn恒等/ raw==metrics_by_split T3按split重放 I1行数==meta I2列契约 I3值域 I4时序15min I5重放 I6 sigmoid I7总混淆+全关fp I8期望断言 I9 offline与baseline逐键一致（模型逐位复现）
# 期望全✓；2842那类多pred_state 6✗是审计工具多列透传待修，单pred_state绿即放行
```

> **⚠️ 期望值是快照，不是抄作业（I8 可省，必读）**  
> ` --expect-n / --expect-confusion tp,fp,fn,tn / --expect-off-day-fp ` 是 **I8 回归门禁**，**可省略**（不传即跳过该门）。它用于把**该用户该次**的真实结果钉住，下次静默漂移立刻 `✗`。**新用户第1次切勿抄模板** `1036,77,21,1495/18`（仅对 `2844/9000` 示例有效），否则必 `✗` 如 `800080270856 580,19,9,2021/0`。  
> **正确两步：**
> ```powershell
> # 第1次：不带期望，先看真实值
> python scripts/audit_user_run.py --run-root outputs/800080270856_4206810972139
> # → 记下控制台 “· 总混淆: tp=580 fp=19 fn=9 tn=2021；全关日 fp=0” 与 “行数 2629”
> # 第2次：固化为门禁（以后漂移即告警）
> python scripts/audit_user_run.py --run-root outputs/800080270856_4206810972139 --expect-n 2629 --expect-confusion 580,19,9,2021 --expect-off-day-fp 0 --baseline-run outputs/800080270856_4206810972139
> ```
> **删不删 I8？不删。** 删了失去漂移告警；留着且按需传参，`T1-T7/I1-I7/I9-I10` 已覆盖核心正确性，`I8` 仅为可选的“钉住”层。本次 `800080270856` 的 `2✗` 即典型抄模板所致，改实测值即 `全部通过 ✅`，生产可放行。


### Step 7 上线判断（见 §7，7项全绿）

### Step 8 全量批量（上线后）

```powershell
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs
# 扫 data/trains|infers 全目录，outputs/batch/<ts>/batch_status.csv 按 user_id 出状态，失败隔离，_DONE 断点续跑，--force 刷写新时间戳
```

---

## 4. 两个阈值与五大参数自动定参专题详解（pbus_mode / on_thr_w / decision_thr_w / post_min_on / post_fill_short_off）

### 4.1 两个阈值到底是什么（`on_thr_w` vs `decision_thr_w`，人话+图）

```
真值侧（考卷答案）              预测侧（判卷标准 + 游程整形）
target --on_thr--> target_state   pred --decision_thr--> 裸0/1 --min_on(去毛刺)--> --fill_off(填短坑)--> 最终 pred_state
  物理开机边界（冻结）               按模型底噪与跨月基荷校准，支持零重训离线重扫/双链同步
```

* **`on_thr_w`（真值阈）**：什么算真的开。`target ≥ on_thr_w` 才算真开 `1`。**改它 = 改考卷标准答案**，会影响开机段统计、分层切分、游程物理上界与评估基准，定准后必须冻结。按电器最小工作档定：`10W` 是“有没有电/单台洁净待机”，`50W` 是“是不是在干活”（`2842 p1` 稳态 `700W` 取 `50W`），多路合并（如 `p1+p2+p3+p4`）需越过总待机功率带且低于单台最小工作档。
* **`decision_thr_w`（预测阈）**：模型猜多少瓦才报开。先按 `pred ≥ decision_thr_w` 得初判 `0/1`，再依次经 **`enforce_min_on(post_min_on)`（抹除不足 `m` 个点的短开脉冲）** 与 **`fill_short_off(post_fill_short_off)`（回填两侧皆真开且 `≤ k` 个点的短关凹坑）** 产出最终交付列 `pred_state`。**改它与游程参数 = 改判卷标准**，不改模型权重，可毫秒级零重训重算上千次。
* **为什么必须分开**：`2844` 真开机 `500~1000W`、关态底噪幻觉 `<500W`，`10W` 真值线与 `400W` 预测线差 `40` 倍。能力口径（`metrics_daily.csv`，`pred ≥ on_thr_w` 裸判）看模型本身准不准；交付口径（`metrics_daily_chain.csv`，`pred_state`）看交付给业务方的 `0/1` 准不准。两口径混在一起就既无法客观选模型，也无法消除回归底噪虚报。

---

### 4.2 五大参数自动定参全景架构与执行时序耦合链

系统支持对 **`on_thr_w`、`pbus_mode`、`decision_thr_w`、`post_min_on`、`post_fill_short_off`** 五个核心参数独立或全量配置 `"auto"`（**铁律：显式数值配置 100% 优先于 `"auto"`，未写时保持历史硬编码默认值 `10.0 / auto / 10.0 / 1 / 3` 向后兼容，全链路决策写入 `meta.json` 留痕**）。

五个参数并非孤立运行，而是严格遵循**“真值定界 → 特征缩放仲裁 → 零泄漏选校准模型 → 三维判决链校准 → 推理双链收口”**的单向因果时序链：

```
[Step A: 真值物理定阈]  on_thr_w="auto"
   ├─ 训练时间窗预估（排除 splits.test.include 零泄漏）
   └─ invalid_data_days + quality.day_gate 剔除缺测坏天后自动重刷 [AUTO-ON-THR-REFRESH]
         │
         ├──► 锁死真值标签 target_state = (target >= on_thr_w)
         ├──► 锁死后续护栏上界基准 P10(y_train_on) -> upper_guard_w = 0.80 × P10(y_train_on)
         ▼
[Step B: 游程阶段一定界]  post_min_on / post_fill_short_off = "auto"
   └─ 在严格连续 15min 真值块上自回放，锁死物理安全盒 (M_max, K_max)
         │   · enforce_min_on 真开折损率 ≤ 0.5%  --> M_max
         │   · fill_short_off 真关膨胀率 ≤ 1.0% 且短停机桥接占比 ≤ 10% --> K_max
         ▼
[Step C: 母线特征缩放仲裁]  pbus_mode="auto"
   ├─ 第1轮：默认先跑抗漂移基态 pbus_mode="raw"（pbus 原值 + 物理零点锚定）
   ├─ 第2轮：仅当序列模型在 train+val 出现真实欠拟合/坍缩时，启动候选 pbus_mode="scaled" 重训
   └─ 第3轮：验证集双向门禁（MAE 增益 ≥5% 或 R²+RMSE 重度欠拟合救援，且 F1 不退化 ≤0.015）决出胜出模式
         │
         ▼
[Step D: 零泄漏选校准模型 + 三维协同校准]  decision_thr_w + (post_min_on, post_fill_short_off) = "auto"
   ├─ 目标模型：显式 infer_model 优先，否则按 val 集综合投票选 best_val（严禁偷看 test）
   └─ 在 c ∈ [0.6·on_thr_w, upper_guard_w] × m ∈ [1..M_max] × k ∈ [0..K_max] 内联合寻优：
         · 召回硬底线 recall ≥ 0.95 + 反全开坍缩特异性护栏（剔除 Spec < 0.25）
         · 全关日防桥接硬约束 off_day_fp(c,m,k) ≤ off_day_fp(c,m,0) + 奥卡姆惰性锚点
         │
         ▼
[Step E: 推理继承 + (val + infer) 双链联合收口]  auto_run_steps2to5.py
   ├─ 推理默认继承 train/meta.json 中对应模型的阈值、游程与 pbus_mode
   └─ 若 infer 含分路真值：执行 (val + infer) 三维联合复核（兼容跨季异峰按当期 infer 定阈），
      毫秒级零重训原子重写 train + infer 双侧 CSV/JSON，确保 audit_user_run.py 100% 全绿对齐
```

> **核心工程直觉**：`on_thr_w` 处于整条链的最上游——它一旦偏低（如卡在待机底噪 `15W`），会把 `upper_guard_w` 锁死在 `0.80×60W=48~96W`，导致下游 `decision_thr_w` 跨不过回归底噪；反之它一旦偏高（如越过单机轻载切到 `300W`），又会把轻载真开点翻转为“真关态”，抬高 `upper_guard_w` 并倒逼 `decision_thr_w` 冲高。理解这条耦合链，就能一眼看透所有自动定参日志。

---

### 4.3 参数 ①：`on_thr_w="auto"`（分路真值物理开机阈值自动定参）

* **代码入口**：`nilm/pipeline/auto_thresholds.py::resolve_auto_on_thr_w`、`nilm/pipeline/user_task.py`（训练初算 + `day_gate` 后重刷）。
* **人话目标**：自动在分路功率直方图的“关机/待机底噪堆”与“真正干活功率堆”之间找到干净谷底，把阈值定在**待机上沿加一点安全余量**的位置。
* **四步核心逻辑**：
  1. **零泄漏样本池与坏天剔除二次重刷**：仅统计 `train` 时间窗且主动剔除 `splits.test.include` 锚定区间；当 `invalid_data_days` 或 `quality.day_gate` 剔除了通讯中断/全零缺测坏天后，自动在纯净合格天上二次重算（输出黄色 `[AUTO-ON-THR-REFRESH]`），隔绝假零值坏天对首谷的污染，并同步刷新 `branch_sessions.csv` 与质量报告。
  2. **一级对数域 Otsu 双峰寻谷**：对非负分路功率做 $\log(1+P)$ 变换（兼顾几瓦待机与数千瓦运行跨越 3 个数量级的尺度），最大化类间方差比 $\eta \in [0, 1]$ 切出谷底 $y_{\text{otsu}}$：
     * 初值：`raw_thr = max(min_floor, 1.40 × P99(y_off), P99(y_off) + 0.01 × P50(y_on))`；
     * 走廊夹逼与刻度圆整：常规单设备夹逼在 `[1.15 × P99(y_off), 0.30 × P05(y_on)]`；当多路合并出现“多台同时待机接近单台轻载 30%”（`1.15 × P99(y_off) > 0.30 × P05(y_on)` 且 `< 0.60 × P05(y_on)`）时自动放宽上界至 `min(max(0.50 × P05, y_otsu), 0.70 × P05)` 防止走廊倒挂切穿待机带，再圆整到 `10/15/20/50/100/200...` 等标准刻度得 `thr_1`。
  3. **多峰寄生待机跨越仲裁 + 母线同向阶跃反向否决制**：
     * 工商业多联机/多路合并常呈三模态甚至四模态：`0W（拉闸断电）` + `60~150W（电控板/曲轴加热器寄生待机）` + `450~2500W（单台/多台压缩机制冷）`。一级 Otsu 会先切在 `0W` 与 `60W` 之间的 `15W`；
     * 算法自动对 `y_on` 执行二级 Otsu（若次级低簇 `c1` 内部仍含“待机 + 单台轻载”双峰且 `sub1_eta ≥ 0.76`，再做三级下探剥离单台轻载），提取候选主工作阈 `thr_2`；
     * **怎么区分 `60~150W` 是“不算开的寄生待机”还是“必须算开的真低速档（如双速水泵低频档）”？——物理守恒反向否决制**：
       计算分路跳变时刻母线**同向有效阶跃** `dir_dbus = sign(Δy) × Δpbus` 相对平稳背景波动 `P90(|Δpbus|)` 的信噪比 `snr_sub` 与同号一致率 `sub_sign_rate`：
       - **一票否决（保护真多档设备）**：若 `snr_sub ≥ 1.2` 且 `sub_sign_rate ≥ 0.65` 且主簇 `snr_thr2 ≥ 1.2`，证明该低功率档在总母线上有清晰同向阶跃，属可辨识真低速档，**严禁跨越，保留低阈 `thr_1`**（记录 `IDENTIFIABLE_MULTIGEAR_KEPT_LOW_THR`）；
       - **放行跨越（过滤寄生待机）**：只要未触发真多档否决，无论是母线清晰印证待机被淹没（`snr_sub < 1.0` 且 `snr_thr2 ≥ 1.0`），还是大厂总母线背景波动过大将整条分路淹没（`TARGET_EDGE_BURIED_IN_BUS`，`snr_thr2 < 1.0`）但分路自身呈强三峰且主簇能量绝对主导（`sub_eta ≥ 0.78`、`P50(c2) ≥ 4.5 × P50(c1)`、`P90(c1) ≤ 0.25 × P50(c2)`、`c2 能量占比 ≥ 90%`），均自动晋升至 `thr_2`（记录 `stage="auto_trimodal_standby_promoted"`）。
  4. **分级告警机制**：分离度高且谷底干净时打**亮黄日志 `[AUTO-ON-THR]`**；若全常开/全常关、低分离度（`η < 0.55`）、谷底稠密或检出多档位歧义，打**亮红日志 `[AUTO-ON-THR-WARN]`** 提示人工结合铭牌复核。

---

### 4.4 参数 ②：`pbus_mode="auto"`（母线功率特征缩放模式三步验证闭环）

* **代码入口**：`nilm/pipeline/user_task.py`（`_resolve_pbus_mode_initial`、`_should_fallback_raw_to_scaled`、`_accept_scaled_candidate`）。
* **两种物理模式的本质取舍**：
  * **`"raw"`（默认抗漂移基态）**：母线有功相关特征保持原始物理量纲（不进 `z-score`），`proportional` 按物理总功率非负分摊。优点是**天然锚定 `0 kW` 物理零点**，7 月/8 月工厂基荷整体抬升时不会把关机段拉出大面积虚报（`2842/2844/778/856` 均稳留 `raw`）。
  * **`"scaled"`（小信号/未配变比救场态）**：`pbus` 纳入训练集 `z-score` 标准化（均值 0、方差 1），`proportional` 改为带截距最小二乘线性回归。优点是**消除“大母线微跳变”或“`PT=1, CT=1` 二次侧 `0.1~0.2 kW` 微小数值”导致的深度序列模型梯度消失与预测全 0 坍缩**（如 `733` 从 `test F1=0.0` 救回 `0.985`）；代价是对跨月母线基荷均值漂移更敏感（如 `778` 切 `scaled` 后虚报翻倍）。
* **零泄漏三步闭环（废除静态千瓦阈值盲跳）**：
  1. **Step 1 统一先试 `raw`**：所有 `"auto"` 用户无条件先完整跑一轮 `raw`（记录 `DEFAULT_RAW_BEFORE_VAL_CHECK`），若各模型在 `train + val` 拟合健康，一遍即完零额外耗时。
  2. **Step 2 欠拟合触发检测（仅看 `train + val`）**：检查序列模型（`lstm / cnn1d / transformer`）是否存在以下任一真实病灶：
     * 预测带宽坍缩：`train` 或 `val` 上 `P95(pred) - P5(pred) < on_thr_w`（记录 `*_RAW_COLLAPSED`）；
     * 负决定系数：`train R² < 0` 或 `val R² < 0`（记录 `*_NEGATIVE_R2`）；
     * 显著劣于同场基线：当同场非坍缩 `ridge / history_profile` 基线 `val R² ≥ 0.25` 时，序列模型同时满足 `train R² < base_train_R² - 0.03`、`val R² < base_val_R² - 0.02` 且 `val MAE > base_val_MAE`（记录 `*_UNDERFIT_VS_BASELINE`）。
  3. **Step 3 验证集双向验收门 + 二次侧救援门（严禁看 `test`）**：启动候选 `scaled` 重训后，在 `val` 上逐一验收触发重训的序列模型（全部通过才切换，任一不过则留用 `raw`）：
     * **坍缩恢复通道**：若 `raw` 发生带宽坍缩，`scaled` 解除坍缩且 `val F1 (@on_thr)` 不低于 `raw` → **通过**（`RECOVERED_FROM_COLLAPSE`）；
     * **常规双向门禁**：`val MAE` 相对降低 **`≥ 5.0%`**，且 `val F1 (@on_thr)` 下跌 **`≤ 0.015`** → **通过**（`VAL_DUAL_GATE_PASS`）；
     * **二次侧重度欠拟合 `R²+RMSE` 救援门**：针对 `PT=1, CT=1` 微弱母线场景，若 `train R²` 跃升 **`≥ 0.20`**、`val R²` 提升 **`≥ 0.03`**、`val RMSE` 相对下降 **`≥ 5.0%`**、`val MAE ≤ 1.005 × raw_MAE` 且 `val F1 (@on_thr)` 下跌 **`≤ 0.015`** → **通过**（`VAL_R2_RMSE_RESCUE_PASS`）；
     * **一票否决留用 `raw`**：凡出现 `scaled` 仍坍缩、`MAE/RMSE` 增益不足或 `val F1 (@on_thr)` 退化 `> 0.015`（如 `778` 跌 `0.0377`），打印 `[AUTO-REJECT-SCALED]` 自动退回 `raw`；通过则打印**亮红 `[AUTO-FALLBACK]`** 切换为 `scaled`，推理端通过 `meta.json["pbus_mode"]` 自动继承。

---

### 4.5 参数 ③：`decision_thr_w="auto"`（预测侧判卷阈值双阶段校准与跨季收口）

* **代码入口**：`resolve_auto_decision_thr_w`（训练期单链）、`resolve_joint_val_infer_decision_thr_w` + `sync_decision_thr_artifacts`（推理后双链联合收口）。
* **阶段一（训练期零泄漏验证集校准）**：
  1. **零泄漏选校准模型（`select_calibration_model_zero_leakage`）**：若配置了显式 `infer_model` 则以该模型为准；否则**仅用 `val` 集指标**（过滤 `val` 坍缩模型后按 8 指标投票选 `best_val`，绝不触碰 `test`），同时为场内每个模型分别算出专属 `model_decision_thr_w[model]` 存入 `meta.json`。
  2. **候选网格生成**：覆盖 `[0.6 × on_thr_w, upper_guard_w]` 内固定刻度、分路量级比例点及关态预测噪声高分位点（`P75 ~ P99.5 × 1.05` 抗噪余量）。
  3. **四道硬护栏选优**：
     * **物理上限护栏**：`upper_guard_w = max(on_thr_w, 0.80 × P10(y_train_on))`，严防高阈值切穿真开机最低功率档；
     * **召回底线护栏**：`val_recall ≥ 0.95`（宁可留少量虚报，绝不把真开机砍成大面积漏报）；
     * **反全开坍缩特异性护栏（`_apply_anti_collapse_guard`）**：当验证集负样本 `≥ 12` 且存在特异性 `Spec = TN/(TN+FP) ≥ 0.50` 的健康候选点时，强制剔除 `Spec < 0.25`（`TN → 0` 全报 1 坍缩）的低阈值点，驱动阈值自动跨过 MSE 回归模型的关态非零均值地板；
     * **惰性保持门与 `scaled` 抗漂移锚点**：若最优候选相对 `on_thr_w` 的 `F1` 增益 `< 0.003`、无 `≥ 35%` 虚报大幅削减且 `on_thr_w` 未发生特异性坍缩，则保持 `decision_thr_w = on_thr_w`（`KEEP_ON_THR_NEAR_OPTIMAL`）；若 `pbus_mode == "scaled"`，则在 `F1` 峰值容差 `0.008`、`recall ≥ 0.96` 平台期内向 `min(max(1.35 × P99(off_preds), 1.25 × thr), 0.70 × P10(y_on))` 右移留足抗跨月基荷漂移裕度（`SCALED_ANTI_DRIFT_MARGIN`）。
* **阶段二（Step 5 推理后 `(val + infer)` 双链联合收口与零重训原子同步）**：
  * 当 `infer` 目录含分路真值（离线验收/月扫调优场景）时，`auto_run_steps2to5.py` 在 Step 5 后自动调用 `calibrate_and_sync_joint_decision_thr`：
    - **双链同峰/有交集**：在同时满足 `val` 与 `infer` 双侧高分容差带（`best_f1 - 0.015`）的交集中，选双链综合 `F1` 最高、全关日 `FP` 最低的稳健点；
    - **跨季双链异峰（`CROSS_SEASON_HETERO_PEAK`，如 `2844` 6月 vs 7月、`733` 4-6月 vs 8月）**：当历史季节 `val` 与当期 `infer` 最优带无交集时，自动解除过时 `val` 的窄缝否决，在训练集物理护栏上限 `train_upper_guard_w`、`infer_recall ≥ 0.95` 及防下探坍缩护栏（`ANTI_DOWNWARD_COLLAPSE_GUARD`）约束下**以当期 `infer` 链为准定阈**（严格落实 Step 4 铁律）；
    - **毫秒级零重训原子同步**：若定稿值与训练初值不同，自动重写 `train_predictions.csv`、`metrics_daily_chain.csv`、`state_strategy_metrics.csv`、`inference_result.csv` 及双侧 `meta.json`（完整保留 `decision_thr_w_val_initial` 历史留痕），确保双侧 `decision_thr_w` 100% 对齐并通过 `audit_user_run.py` 全部一致性门禁。

---

### 4.6 参数 ④ & ⑤：`post_min_on="auto"` 与 `post_fill_short_off="auto"`（游程两阶段物理定界 + 三维协同校准）

* **代码入口**：`resolve_postprocess_physical_bounds`（阶段一真值定界）、`resolve_auto_postprocess_and_decision_thr`（阶段二协同寻优）。
* **人话职责**：
  * **`post_min_on`（最小开机持续点数，单位：15min 点）**：抹除关机期间偶尔冒头 `1~m-1` 个点的孤立预测尖峰毛刺（`m=1` 表示不去毛刺；`m=4` 表示不足 1 小时的短脉冲全抹零）。**设太大会把真短开机段抹掉！**
  * **`post_fill_short_off`（最大短关回填点数，单位：15min 点）**：把**左右紧邻皆为开机 `1`** 且长度 `≤ k` 个点的短暂功率跌落凹坑填回 `1`（`k=0` 表示不回填；`k=3` 表示回填 `≤ 45min` 的短凹坑）。**设太大会把启停循环冷机的真实停机间隙或午休停机桥接成常开！**
* **两阶段零泄漏算法**：
  1. **阶段一：连续 15min 真值块物理安全定界 `(M_max, K_max)`（零模型依赖）**
     * 先按相邻时间差 `== 15min` 切分严格连续块（`_split_contiguous_15m_blocks`），杜绝跨日抽样或通讯缺口拼出假游程；
     * **定 `M_max`**：提取两端未截断的完整真开游程 `L_on`，取分位数初界（`≥5` 段取 `clip(floor(0.75 × P10(L_on)), 1, 8)`，`3~4` 段取 `clip(floor(0.60 × min(L_on)), 1, 4)`，`<3` 段锁 `1`），再在连续真值块上自回放 `enforce_min_on(s_gt, m)`，强制要求**真开态点数折损率 `≤ 0.5%`**（只要存在真实 15~30min 短促开机，自动锁死 `M_max = 1`）；
     * **定 `K_max`**：在 `k ∈ {0..6}` 上对连续真值块自回放 `fill_short_off(s_gt, k)`，强制要求**被错误桥接的真关态膨胀率 `≤ 1.0%`**，且当日内短停机间隙 `≥ 5` 段时**真实停机次数被桥接占比 `≤ 10%`**（遇到间歇启停压缩机或高频循环泵时自动把 `K_max` 收窄至 `0~1`，遇到连续全天长班次空调则放开至 `2~3`）。
  2. **阶段二：验证集 `(decision_thr_w, post_min_on, post_fill_short_off)` 三维协同寻优 + 奥卡姆正则**
     * 支持单参数解耦配置（如 `post_min_on=2, post_fill_short_off="auto"` 时仅在 `k ∈ {0..K_max}` 上搜索）；
     * 在安全盒 `{1..M_max} × {0..K_max}` 内与 `decision_thr_w` 联合评估，施加**全关日零新增桥接护栏** `off_day_fp(c, m, k) ≤ off_day_fp(c, m, 0)`（严禁 `fill_short_off` 在全关天把两个孤立噪点连成一片大片虚报！）；
     * 施加奥卡姆复杂度罚分 `0.0004 × (m - 1) + 0.0003 × |k - k_anchor|` 与最小净增益门（`F1` 净增 `< 0.002` 且 `FP` 净减 `< 3` 时保持低复杂度锚点 `(1, min(3, K_max))`，记录 `KEEP_POSTPROC_ANCHOR`）。

---

### 4.7 控制台日志标识、落盘留痕与一键同步命令速查

| 日志标签 | 颜色 | 触发阶段与含义 | 对应 `meta.json` 审计字段 |
|---|---|---|---|
| `[AUTO-ON-THR]` | 亮黄 | `on_thr_w="auto"` 高置信度双峰/三峰跨越定阈生效 | `on_thr_w`, `on_thr_w_decision` |
| `[AUTO-ON-THR-REFRESH]` | 亮黄 | `bad_days / day_gate` 剔除坏天后在纯净合格天重校准 `on_thr_w` | `on_thr_w_decision.refreshed_after_day_filter` |
| `[AUTO-ON-THR-WARN]` | 亮红 | 低分离度、常开/常关或真多档歧义告警，提示人工核对铭牌 | `on_thr_w_decision.reasons` |
| `[AUTO-FALLBACK]` | 亮红 | `pbus_mode="auto"` 检出 `raw` 欠拟合且 `scaled` 通过验证集验收，切换 `scaled` | `pbus_mode`, `pbus_mode_decision.val_acceptance` |
| `[AUTO-REJECT-SCALED]` | 默认 WARN | 候选 `scaled` 未过验证集 `MAE/R²+RMSE` 或 `F1` 退化门，安全留用 `raw` | `pbus_mode_decision.stage="post_fallback_rejected"` |
| `[AUTO-DEC-THR]` | 亮黄/亮红 | 训练期验证集 `decision_thr_w` 自动校准结果（低召回/低F1变红） | `decision_thr_w_decision`, `model_decision_thr_w` |
| `[AUTO-POSTPROC]` | 亮黄/亮红 | 游程 `(post_min_on, post_fill_short_off)` 两阶段定界与协同校准结果 | `postprocess_bounds`, `postprocess_decision`, `model_postprocess_params` |
| `[AUTO-DEC-THR-SYNC]` | 亮黄/亮红 | Step 5 后 `(val + infer)` 双链三维收口对齐或跨季异峰同步重写完成 | `infer/meta.json["joint_calibration_decision"]` |

```powershell
# 1) 新用户或存量用户全参数自动定参一键跑通（Step 2→3→5→双链收口→Step 4 扫描）：
python scripts/auto_run_steps2to5.py --user-key <device>_<user> --target-col p1 --on-thr auto --decision-thr auto --min-on auto --fill-off auto --pbus-mode auto --force

# 2) 自动跑完确认指标满意后，一键将定稿数值写回 configs/time_filters.json（自动备份 .bak.auto）：
python scripts/auto_run_steps2to5.py --user-key <device>_<user> --stage sync-thr --save-config

# 3) 人工微调判卷侧参数（无需重训模型！毫秒级同步刷新 train + infer 全部报表并通过审计）：
python scripts/auto_run_steps2to5.py --user-key <device>_<user> --stage sync-thr --decision-thr 200 --min-on 1 --fill-off 3 --save-config
```

---

### 4.8 自动定参已知边界与人工覆写实战判据（`901` 深度复盘）

自动定参覆盖了 90% 以上的常规双峰与标准三峰工况，但在**“多路合并变频轻载 + 大厂总母线淹没 + 未配 PT/CT + 历史强绑劣质 `infer_model`”**四重极端叠加时（典型代表：`800080270901_4200008005677`，目标 `p1+p2+p3+p4`，`pt=1, ct=1`），会出现从 `on_thr_w=300` 到 `decision_thr_w=500` 的连锁偏移。遇到此类现象请按以下三步秒级定位与处置：

1. **现象特征**：`on_thr_w="auto"` 定在 `300W`（日志显示 `待机P99=300.0, 工况P10=660.0`），`decision_thr_w="auto"` 冲顶至 `500W, post=(4,2)`，全局 `infer_F1=0.867` 看似尚可，但逐日表 `metrics_daily_chain.csv` 多天 `F1=0` 崩盘。
2. **三层真实根因**：
   * **根因 ①（`on_thr_w` 受 15min 跨刻爬坡与单机低频尾端抬升）**：二级 Otsu 谷底 `v_2 ≈ 350W` 把 `[160, 350)W` 内的 15 分钟启停爬坡均值与单台变频低频巡航点划入了 `< v_2` 池，令 `c01_p99 = 300W`，定阈 `300W` 误将占全样本约 `30%~35%` 的 `[15, 300)W` 轻载时段翻转为“真关态（`0`）”，单台低频运行日整天变成“伪全关天（`TP=0 → 日 F1=0`）”；
   * **根因 ②（`time_filters.json` 残留 `"infer_model": "transformer"` 强绑劣质模型）**：该户 `pt=1, ct=1` 且分路跳变完全淹没在大厂母线背景中（`TARGET_EDGE_BURIED_IN_BUS`），同场 `ridge`（`val F1=0.9929, fp=0`）与 `history_profile`（`val F1=0.9958, fp=1`）表现极佳且训练已评定 `best=ridge`，但历史配置写死了 `"infer_model": "transformer"`，强制用重度欠拟合的 `transformer(raw)`（关态预测 100% 落在 `200~550W`）做校准与推理；
   * **根因 ③（`@on_thr` 裸切拒切 `scaled` + 反坍缩护栏推高 `decision_thr_w`）**：`pbus_mode="auto"` 在未校准 `@300W` 切点上裸算 `val F1` 因验证集母线偏移拒切 `scaled`；而在 `transformer(raw)` 上 `200W` 处 `TN≈0`（`Spec < 0.25`），反坍缩护栏依法剔除 `200W` 并顶到 `upper_guard_w=512W` 选出 `500W`。
3. **标准处置口诀（遇到多路合并 + 母线淹没必查）**：
   * **一查 `infer_model`**：打开 `configs/time_filters.json` 检查该户是否残留了手工写死的 `"infer_model"`——删掉它，让 4 模型自动择优（`best_model`）选出 `ridge / history_profile`；
   * **二看 `PT/CT` 与轻载档**：核实现场互感器变比填入 `pt_ratio / ct_ratio`；若多路合并存在 `200~300W` 单机变频低频档，按台账单机最小工作功率显式固化 `"on_thr_w": 200.0`；
   * **三用 `sync-thr` 秒级验证**：改判卷侧参数直接跑 `--stage sync-thr --decision-thr 200 --min-on 1 --fill-off 3` 零重训对比日表，改真值侧 `on_thr_w` 则加 `--force` 重训重推。

---

## 5. 模型怎么选（4 选 1 自动，为什么不能单押）

`base_optimal.yaml` 配 4 个：`history_profile(中位画像)` / `proportional(按总线比例)` / `ridge(线性)` / `transformer(时序，L96滑窗Seq2Point，epochs150/patience20)`。跑完 `comparison.csv` 按 `mae/rmse/r2/sae/f1/acc/prec/rec` 投票，`overall_best` 就是生产用的。

| 用户 | 赢家 | 经验 |
|---|---|---|
| 2842 p1 | `ridge 0.869/0.984` | transformer 0.818被 lag5 拖 -0.165，但被 4选1救回 |
| 2844 p2 | `transformer 0.678/0.887` | 日级全关虚报 139 是阈值可救，模型能力未崩 |
| 778 p2 | `history 0.985/0.968` | `ridge 0.575` 崩，history最稳 |
| 789 p1+p2 | `transformer 0.962/0.984` | `history 0.981`但R² -5.3 幅值弱 |

> **单押必错**，必须 4 选1。数据少时 `history/proportional` 先顶上，`transformer` 影子跑；30 天后自然让 `transformer` 赢。`d_model 128/layers3` 反而过拟合，别加宽。

**时滞彩蛋 `lags[5,1,2,3,4]`**：首滞后 75min（5×15），2026-09-17实录 `transformer R² 0.39→0.49 F1 0.69→0.75 SAE 0.22→0.03`，`ridge` 持平，已全局合入 `default/base_t5/base_optimal`，对 4 户零污染。

---

## 6. 推理后看哪两个表（能力 vs 交付）

| 表 | 口径 | 怎么算 | 看什么 | 典型坑 |
|---|---|---|---|---|
| `metrics_daily.csv` | 能力口径 `@on_thr` | `pred ≥ on_thr` 直接判，无游程，`state_thr_w=10` 自描述 | 模型本身准不准。`TP/FP/FN` 由 `pred` 列直接判 | 别拿它判交付，会说“无效”（v5曾把offline F1当交付判） |
| `metrics_daily_chain.csv` | 交付口径 `@decision+游程` | `target_state 1/0 vs pred_state 1/0` 逐日，`decision_thr_w` 自描述 | 用户收到准不准。全关日 `fp` 在此看（2844 7月 `140→18`） | 与上表行集一致、差阈值，`Σ=有效行数`、`TP+FN=真值开点数` 恒等是对账锚 |

* `offline_metrics.json` 是能力口径汇总版（`r2` 全关日 `NaN` 排除后均值，`SAE 1e12` 是 D-7 全关 `Σy=0` 除零伪值，看 `F1` 即可）。
* `branch_sessions.csv` 看开机段起止/时长/峰均/电量，`train_window_index.csv` 看窗口 `win_start/win_end` 是否跨天。
* `state_strategy_metrics.csv`（test）是 `raw@on_thr` vs `decision+runs` 的对照表，跨月护栏在此看（6月 `R 0.43` vs 7月 `0.98` 即漂移实证）。

---

## 7. 生产 7 项放行（缺一不可，含不合格长什么样）

| # | 门 | 合格 | 不合格长什么样 | 查哪 |
|---|---|---|---|---|
| 1 | 目录与命名 | `scan 5→5` 无 `INVALID_FILENAME` | 1个 `-infer` 带错后缀或 `RE_BR` 用户号与目录不一致 → 整目录 FAIL | `batch_status.csv` |
| 2 | 质量门禁 | `day_gate` 双达标天 ≥`min_days(3)` 且 `min_on_day_ratio` PASS，无 `DATA_QUALITY_FAILED` | `bus 69.63<70`（2844旧）或开机占比 <0.2 → 整训拦；全局 `day_gate true` 已验 45天 | `quality_report` / `day_gate.json` |
| 3 | 窗口连续性 | `cross_gap=0`（max 23.75h） | 跨天窗 `>23.75h` 最长 4.99天（W-1 前 50.5%污染）→ `transformer` 位置编码全错 | `train_window_index.csv` |
| 4 | 审计 | 全绿（`I7 Σ=2629 TS1=1057` 等） | `T3` 整列重放 vs 按split重放不一致 → 段边界跨块回填假错（工具教训） | `audit_user_run.py` |
| 5 | 交付指标 | `infer链 F1` 低频 ≥0.87 / 高功率 ≥0.95，`R²>0`，`SAE<0.2`，全关日 `fp<20%` | `proportional 0.773→B1b 0.691` 推理未赢、或 `R² -0.26` 幅值不达标 → 转 A补数 | `metrics_daily_chain` |
| 6 | 阈值校准 | `threshold_sweep` 已扫且 `decision` 不破 `R0.95`，`test链不净降` | 7月 `400` 在 6月 `R 0.43` 净降 -0.17 → 静态阈不可跨月，需月扫 | `state_strategy` / `sweep` 曲线 |
| 7 | 模型择优 | `comparison` best 稳定，`offline` 与 `metrics_by_split test` 逐位一致 | `best` 随阈抖动 → 误把交付口径当选型依据 | `comparison.csv` |

> 7项全绿即可与 4 户同口径并入 `outputs/batch` 调度。任一项红→按 `§10 战史` 定向排障，不盲调参。

---

## 8. 部署架构与日常运维（批量、断点、月历）

```
[数据源采集] → data/trains|infers/<device>_<user>/ (只读)
      ↓
run_batch_users.py --time-filter-config --base-config base_optimal.yaml
      ├─ discovery(扫目录) → 失败隔离(1户坏不拦全批)
      ├─ user_task(train): 聚合→清洗→对齐→质量(day_gate)→可辨识性(pearson/τ)→splits→分段构窗L96→4模型→双口径指标→_DONE
      └─ user_task(infer): 最新_DONE 模型 → inference_result.csv(交付)
      ↓
outputs/<key>/{train,infer}/<ts>/ + outputs/batch/<ts>/batch_status.csv → 下游/监控
```

* **断点**：`_DONE` 标记，`SKIPPED_RESUME` 重复触发无害；`--force` 刷写新时间戳目录（配置+权重全留痕）。
* **资源**：`device auto`，3080上 2842全流程 30s（CPU 23min），`batch_size` 自适应保 ≥8步/epoch，`<500步 UNDER_TRAINED` 自动告警。
* **月历**：
  * **每月1号**：全量用户重扫 `infer_result.csv` `10-500`，`decision` 漂移 >20W 就改 `time_filters.json` 并 `git commit`，下月自动用新阈（无需重训）。
  * **每季度**：训练窗延至近 30 天，`--force` 重训（季节漂移 6月`≥400W 43%` vs 7月 `98%`）。
  * **触发**：`metrics_daily_chain` 连续3天全关 `fp>10` 或 `offline r2<0` 立即扫阈。

---

## 9. 通用模型：跨用户泛化验证与调优流程（pooled）

本专章针对“用部分用户训练共享模型，再推理未参与训练的新用户，或已有用户未来的新数据”。它使用独立链路 `scripts/run_pooled.py` + `configs/base_universal.yaml`，**不是**单用户命令 `auto_run_steps2to5.py` 的 `--split-strategy auto`，两者不可混为一谈。

> **适用前提**：池中用户的 `target_col` 必须代表同一种物理负荷/设备语义（例如都确认 `p1` 是同类设备）；各用户总线字段映射、PT/CT 变比、分路单位和标签阈值也必须可信。只因 CSV 列名同为 `p1`，不能证明设备语义相同。

#### A. 建立训练用户池与独立最终留出用户

建议先做用户级清单，至少记录 `user_key / target_col及设备语义 / PT·CT / branch_scale / 有效双达标天 / on_thr来源 / 是否有全关日 / 目标功率范围`。按设备类型与工况选有代表性的开发用户；另留至少一个**不参与模型/超参/阈值选择**的最终审计用户。若用户数少，必须在报告中说明结论的外推范围很有限。

`--users` 指定此次池化训练使用的用户；未指定时脚本会扫描 `data/trains` 下所有合法用户。先区分两个参数的职责：

- `time_filters.json` 每个用户的 `target_col`：**该用户实际从哪些标签列构造训练真值**，例如 `p1`、`p2`、`p1+p2`。保留现有解析规则：列名忽略大小写和空格；`+` 表示逐行求和；复合目标任一分量缺失时该点目标为缺失。
- `--target-col`：不是多个用户目标列的列表，不能写成 `p1,p2`；它是任务级兼容参数，用作用户未配置 `target_col` 时的回退值。无共同语义配置时，旧逻辑还会用它筛选同列用户。启用下面的 `target_semantic` 后，各用户显式配置的 `target_col` 优先，`--target-col p1` 不会把用户 B 的 `p2` 覆盖成 `p1`；它只应视为缺省用户的兜底。所有用户都明确配置时，建议命令中仍保留仓库默认的 `--target-col p1`，但不要把它误认为三个用户共同使用的标签列。
- `target_semantic`：池化任务的**规范目标语义/模型目录标识**，不是分路列名。只有经台账确认各用户标签代表同一物理目标，才能给这些用户配置相同语义。

**示例：三个开发用户分别使用不同目标列**。将占位的用户 key 替换为 `data/trains/<user_key>` 和 JSON 中实际一致的完整 `user_key`：

```json
{
  "_default": {"target_semantic": "device_x_active_power"},
  "<开发用户A的完整user_key>": {"target_col": "p1"},
  "<开发用户B的完整user_key>": {"target_col": "p2"},
  "<开发用户C的完整user_key>": {"target_col": "p1+p2"}
}
```

这里 `_default.target_semantic` 让三户继承同一语义，三个用户级 `target_col` 则分别保留自己的列选择规则。也可以在每个用户对象内重复写完全相同的 `target_semantic`。若一个用户没有显式 `target_col`，其目标列会回退到任务级 `--target-col`，再回退 `base_universal.yaml` 的 `pooled.target_col`（示例默认为 `p1`）；为避免误取错标签，混列池建议每户都显式配置 `target_col`。

```powershell
# LOUO：A/B/C 三个开发用户轮流整户留出；此例三户目标列可以不同
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_universal.yaml `
  --data-root data --output-root outputs --target-col p1 `
  --stage train --users <开发用户A的完整user_key> <开发用户B的完整user_key> <开发用户C的完整user_key> --loo
```

运行前逐项核对：① 三个 key 与数据目录、配置键完全一致；② 三户都解析到同一个 `target_semantic`；③ A/B/C 的 `target_col` 分别是现场确认的列/复合列；④ `branch_scale`、单位、设备范围、PT/CT 与阈值口径可比。语义缺失/不一致会报错，不会静默混合；但程序无法验证你声明的设备语义是否真实，不能把“设备类别相同”自动当成“标签定义相同”。

开启语义模式后，训练按每个用户自己的 `target_col` 构造标签，产物目录使用共同语义标识，例如 `outputs/universal/device_x_active_power/train/<时间戳>/`；各折 `meta.json` 留存逐用户原始 `target_col` 与解析出的实际列。推理用户也必须配置同一 `target_semantic`，再按该语义定位模型。没有 `target_semantic` 时继续使用旧逻辑：按任务级 `--target-col`/`pooled.target_col` 过滤不同列，配置不匹配的用户会被跳过并告警。

配置的 `pooled.val_ratio` 默认 `0.2`，`pooled.split_strategy` 默认 `stratified_by_state`。LOUO 每折的用户关系是：训练用户内部逐用户按日切 train/val；留出用户的全部可用日期只进 test，不参与模型拟合。记录输出目录和各折留出用户身份，检查：

- `louo_summary.csv/json`：按留出用户聚合的 LOUO 总结；
- `loo_hold_<user_key>/metrics_by_user.csv`：每个模型在各用户上的逐用户指标；
- 每折 `meta.json`、`metrics_by_split.csv`、`metrics_daily.csv`、`models/`：切分、scaler 与模型产物。

LOUO 目录是**验证产物，不是部署模型目录**。代码中的 `latest_universal_dir()` 查找带顶层 `_DONE` 的普通 pooled 训练目录；LOUO 模型保存在折子目录，不应直接当作最终通用模型使用。

#### B. 评估泛化，不要只看池化平均分

按以下顺序验收：

1. **先查每折数据和用户身份**：每个用户在 train/val/test 的日期、有效点数、质量剔除日期、`cap`、`on_thr_w`；确认 held-out user 没被放进该折 train。
2. **看逐用户、逐模型**：重点检查最差用户及不同量级用户，不只看 macro 平均。一个大用户表现很好不能抵消另一用户完全失效；当前训练损失按拼接后的逐点样本计算，没有按用户均衡损失权重，因此有效点多的用户会贡献更多梯度。
3. **区分回归泛化与状态阈值泛化**：`MAE/RMSE` 衡量瓦数预测；`F1/precision/recall` 还依赖每用户 `on_thr_w`。当前 `_load_user_preprocessed()` 对 `on_thr_w="auto"` 会用该用户标签估值；因此 LOUO 的自动阈值指标不是严格的“完全无新用户标签”状态泛化测试。严格零样本评估须为 held-out 用户提供事先冻结、独立于 test 标签确定的物理阈值，并在报告中记录来源。
4. **看日级与负样本**：检查全关日、夜间关态、休息日及不同开机时长；池里若没有全关日，LOUO 也无法证明模型能识别整天停机。`metrics_daily.csv` 的 pooled 日级 F1 使用池内 `on_thr` 中位数作诊断阈值（代码注释标为近似口径）；异质用户的精确分类汇总优先看 `metrics_by_user.csv`。
5. **保留最终未触碰用户**：用开发用户 LOUO 选模型/调参数之后，再对未参与这些决策的审计用户做一次最终留出评估。用同一份 LOUO 结果反复选模型、调参数再汇报该分数，会产生测试集选择偏差。

**推荐放行门槛不是固定一条 F1 数字**：先由业务定义用户可接受的 MAE 上限、最低 recall、误报/漏报代价和最差用户底线；再检查最差留出用户是否满足。没有达到底线时，不要把模型标记为通用，应缩小适用用户范围、补充代表性训练用户或改进特征/模型后重新做独立 LOUO。

#### C. 泛化通用模型调优：按轮次执行（模式 B 用户本地实验）

本流程把“**模型/特征选择**”“**判决阈值校准**”和“**最终独立审计**”分开。LOUO 用于开发阶段比较方案；同一批 LOUO 结果一旦用于选模型或调参，就不能再当作最终无偏成绩。最终审计用户必须在任何调参之前锁定，且不得进入开发用户列表。

**C0. 用户本地环境与证据留存**

在包含仓库、配置和数据的本地 PowerShell 窗口中执行；下面的环境名和路径按实际情况替换。模式 B 下由用户运行训练，Agent 不代跑长时/GPU实验。

```powershell
# 进入实际项目目录并激活已安装项目依赖的环境
Set-Location <本机仓库目录>
conda activate <本机环境名>

# 先确认运行目录、分支和依赖；缺依赖时停止并按项目 requirements 安装，不要继续跑到一半
Get-Location
git branch --show-current
python --version
python -c "import numpy, pandas, yaml; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'PyYAML', yaml.__version__)"
python scripts/run_pooled.py --help

# 为本轮全部基线/候选实验留同一份原始控制台实录
New-Item -ItemType Directory -Force outputs\pooled_tuning_logs | Out-Null
$runStamp = Get-Date -Format yyyyMMdd_HHmmss
Start-Transcript -Path "outputs\pooled_tuning_logs\pooled_tuning_$runStamp.txt"
```

开始前复制并封存 `time_filters.json`、基础 YAML、候选用户清单和代码版本；确认 `target_semantic`、每用户 `target_col`、标签单位、阈值来源和 train 日期范围。开发池和最终审计用户分别列出，审计用户不要传入 `--users`。所有候选轮必须使用相同开发用户、时间过滤、质量门禁、随机种子和验证策略；否则分数不能作公平的模型对照。

**C1. 跑未调参基线并核对产物**

先直接用当前 `base_universal.yaml` 跑一遍 A 点的 LOUO 命令。记录本轮完整输出目录（命令末尾 `pooled train -> ... (<目录>)`），确认每个留出用户都有对应的 `loo_hold_<user_key>` 折，并检查 `louo_summary.csv/json`、每折 `metrics_by_user.csv`、`metrics_by_split.csv` 和 `meta.json`。若用户被跳过、目标语义不一致、列缺失、质量门禁失败或某折没有有效 test 点，先修配置/数据并重跑基线；不要把不完整折的汇总当作模型成绩。

为每轮建立一行对照记录（Excel/CSV 均可）：`trial_id / 代码版本 / 开发用户 / target_semantic / 各户target_col / 唯一改动 / base配置副本 / 每折每户MAE、RMSE、R²、F1、precision、recall / 最差户 / LOUO均值 / 训练耗时 / 结论`。指标来自逐用户文件；LOUO 汇总 JSON 当前只给部分汇总量，不能代替逐户表。

**C2. 先定选择标准，再选基线候选模型**

看 `metrics_by_user.csv` 中每个模型、每个留出用户的 test 行，同时看 `metrics_by_split.csv` 的 train/val/test。开始前与业务共同写下硬门槛，例如每户 MAE 上限、最低 recall、最差用户 F1 下限、全关日误报上限及允许的幅值误差；阈值必须按该设备量纲设定，不要事后按最好分数移动门槛。

优先选“所有关键用户都达到最低要求、最差户不过度退化”的模型；总体均值更高但某个留出户灾难性失败，不算通过。检查 train 很好而 val/test 明显变差（过拟合）、train/val 都差（欠拟合）、不同用户分数两极化（语义/量纲/用户样本不平衡）等现象。当前训练损失由拼接后的逐点样本贡献，**没有用户等权 loss**，因此同时报告每户有效点数量/占比；宏平均评估不能抵消训练时大样本用户的梯度主导。

当前通用配置默认包含 `ridge` 和 `transformer`，两者先作为基线比较。`history_profile`/`proportional` 不是该通用配置里的共享参数候选，不要把单用户画像方法的成绩当成通用模型成绩。

**C3. 一次只做一个可归因的调参试验**

每个 trial 都从同一个已封存基线 YAML 复制新文件，不能在上一轮已修改的文件上连续叠加未知改动：

```powershell
Copy-Item configs/base_universal.yaml configs/base_universal_trial01.yaml
# 用文本编辑器只改 trial01 中一个预先登记的因素，并保存；基线文件保持不动
```

候选方向按顺序逐个试，禁止一轮同时改模型、特征和数据：

1. **特征**：单独改变 `features.lags`，或单独改变 `features.rolling_windows`；保持其余不变。记录特征列表与有效样本数变化，确认训练/推理特征契约一致。
2. **Ridge**：只改 `models` 中 ridge 的 `params.alpha` 等单个参数；每次只比较一个参数档位，观察偏差/方差与跨用户最差表现。
3. **Transformer**：单独试 `d_model`、`num_layers`、`nhead`、学习率等配置中实际支持的参数；同时记录训练耗时、早停 epoch 和每折结果。小池用户较少时不要盲目增加容量；GPU 训练耗时较长，按本机资源安排，超时/显存不足应作为实验记录，不能只挑成功折汇报。
4. **切分/用户构成**：不要为了让分数变好而改 LOUO 留出用户或删掉难用户。只有数据质量规则有独立证据需要修订时才更改，并把该轮作为新实验系列，重新跑所有对照折。

每轮命令与基线相同，只把 `--base-config` 指向该轮 YAML，例如：

```powershell
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_universal_trial01.yaml `
  --data-root data --output-root outputs --target-col p1 `
  --stage train --users <开发用户A完整key> <开发用户B完整key> <开发用户C完整key> --loo
```

`p1` 在启用共同 `target_semantic` 时仍只是缺省回退；三个用户标签实际取列仍由各自 `time_filters.json.target_col` 控制。候选输出自动进入同一语义目录下不同时间戳子目录。每轮完成后立即抄录目录、配置副本和结果，不要用“最新目录”代替明确记录。

**C4. 选择与停止规则**

每个 trial 按同一留出用户做配对对照：检查每个用户的变化方向、最差用户是否守线、train/val/test 是否出现明显分叉，以及均值提升是否只是某个大样本用户贡献。只有提升达到事先登记的业务最小改进量、且没有关键用户越过失败底线，才保留该变更；否则回到基线。连续几轮没有稳定收益就停止搜索，扩大代表性用户/数据通常比继续盲调超参更有价值。

选出候选后锁定 YAML 和模型名。推理模型必须显式配置 `infer_model`：优先级为用户级配置 > 全局/base 配置 > 训练产物 `meta["models"][0]`；示例顺序中 `ridge` 在前，所以默认不会自动按 LOUO 选出 transformer。将胜出模型名写入 `_default.infer_model` 或目标用户配置，并在最终推理 `meta.json` 核对实际模型名与决策一致。

**C5. 阈值校准与模型调参分开**

不要把单用户自动调参能力假定为 pooled 已具备。pooled 训练目前没有产出完整的通用 `decision_thr_map/postprocess_map`，LOUO 折的 `metrics_by_user.csv` 也不是阈值扫描所需的逐点预测文件。先锁定模型和特征，再准备**独立的带标签校准集**（可为开发用户未用于挑模型的校准时段/用户）；最终审计集不得参与阈值选择。校准用户须在 `data/infers/<user_key>/` 有总线与分路标注，且 `time_filters.json` 中配置同一 `target_semantic` 和正确的 `target_col`。先用已选最终开发模型生成校准推理文件：

```powershell
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_universal.yaml `
  --data-root data --output-root outputs --target-col p1 `
  --stage infer --user-key <校准用户完整key> `
  --universal-dir outputs/universal/<target_semantic>/train/<最终开发模型时间戳>
```

确认该次推理的 `meta.json` 模型名、语义、点数和日期范围正确，且 `inference_result.csv` 的 `target_state` 有有效标注；然后才运行阈值扫描：

```powershell
python scripts/threshold_sweep.py `
  --csv "<校准推理目录>\predictions\inference_result.csv" `
  --pred-col pred --state-col pred_state `
  --thresholds <按预测功率单位设定的候选值> --min-on 1 --fill-off 3
```

候选阈值必须与 `pred` 的实际物理单位相同；先核对 `branch_scale`、`on_thr_w` 和 CSV 中 `target/pred` 的量纲，不能直接照抄其他设备的数字。记录阈值曲线的 F1、precision、recall、全关日 FP 和误报/漏报代价，按预先登记的 recall/误报护栏选点。校准所用日期过滤需核实：当前 pooled 预处理路径读取用户 `train` 时间过滤，不可假定会自动应用 `infer.include`；若输出时间戳与校准期不符，停止校准并先解决筛选问题。最终 audit 用户/时段不能参与本步骤。

完成每轮和最后一轮实录后执行 `Stop-Transcript`，把原始日志、trial 对照表、每个 YAML 副本、LOUO 产物目录及最终选择理由一起回收；只依据用户本地真实输出判读，不以预期值代替实测。

**不要把单用户的 `--on-thr/--decision-thr/--min-on/--fill-off` 自动定参能力假定为已迁移到 pooled。** 当前 pooled 训练保存 `caps`、`on_thr_map`、全局 scaler 和模型，但没有生成完整的通用 `decision_thr_map/postprocess_map` 校准表；推理时 `decision_thr_w="auto"` 若找不到对应模型阈值会回退到 `on_thr_w`。无标签新用户的 `on_thr_w="auto"` 也会回退到 `10.0`，不是从新用户分路标签自动校准出的阈值。正式交付状态判决前，应使用设备台账给定并显式配置的 `on_thr_w` 与合适的 `decision_thr_w`；如果没有物理阈值或少量标注校准数据，应只把 `pred` 当回归输出，不能宣称 `pred_state` 已跨用户校准。

#### D. 训练最终通用模型，再推理新用户

通过开发 LOUO 后，使用纳入的开发用户训练**非 LOO**最终模型（此时 train/val 来自各个开发用户；若启用语义模式，模型保存在 `outputs/universal/<target_semantic>/train/<时间戳>/`，旧配置则仍按 `<target_col>` 命名）：

```powershell
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_universal.yaml `
  --data-root data --output-root outputs --target-col p1 `
  --stage train --users <最终纳入用户A> <最终纳入用户B> <最终纳入用户C>
```

新用户总线放在 `data/infers/<user_key>/`，配置中明确 `target_col`、`pt_ratio`、`ct_ratio`、`branch_scale` 与人工核实的状态阈值。按选定训练目录显式推理：

```powershell
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_universal.yaml `
  --data-root data --output-root outputs --target-col p1 `
  --stage infer --user-key <新用户key> `
  --universal-dir outputs/universal/<target_semantic>/train/<最终训练时间戳>
```

语义模式下推理结果写入 `outputs/universal/<target_semantic>/infer/<时间戳>/`；旧配置仍使用 `<target_col>` 目录。检查该目录下 `predictions/inference_result.csv`、推理 `meta.json` 中的模型名/cap/阈值，以及若有标签时的 `offline_metrics.json`。新用户若没有分路标签，无法计算真实 MAE/F1；应另行收集人工/仪表核验期，不能把输出文件成功生成当成泛化验证通过。

#### E. 老用户未来新数据：当前能力边界与验证要求

老用户未来工况是**时间外泛化**，与 LOUO 的“整户未见”问题不同。当前 pooled 切分器为池内用户分 train/val（无独立时间外 test），且 `pooled_task._load_user_preprocessed()` 目前在训练与推理路径都读取 `user_cfg["train"]` 时间过滤。因此，不能不核对配置就假设 `infer` 时间窗会自动按 `infer.include` 正确筛选；若训练时间窗把未来日期排除，可能造成推理样本被过滤为空或不符合预期。

在代码完成推理期 `infer` 时间窗过滤与“已知用户历史训练 / 未来日期独立 test”切分支持前：

- 将“LOUO 未见用户”与“老用户未来日期”分开报告，不用前者代替后者；
- 推理前核对训练产物的 `meta.json`、用户 `train.include/exclude`、待推理日期范围和实际输出行数；
- 用独立的未来标注期做时间外测试，且不能用该期挑模型、调特征或校准阈值后再报告同一测试分数；
- 如果发现日期过滤、阈值来源或目标量纲不清楚，先停止上线验收，不要用零行/少量行产物或训练集分数宣称已验证泛化。

**最终交付检查卡**：① 目标设备语义一致；② 单位与 PT/CT 对齐；③ 开发用户 LOUO 逐用户通过；④ 留有未触碰审计用户；⑤ 最终模型为非 LOO 产物；⑥ `infer_model` 显式匹配验证结论；⑦ 状态阈值有物理/标注来源；⑧ 新用户与老用户未来数据分别做了真实标签验证；⑨ 当前推理时间过滤边界已逐项核实。

## 10. 战史：我们犯过的 8 个错（别再踩）

1. **W-1 跨天拼窗（高危）**：按数组位置滑窗，把切分锚定造成的时间洞拼进 24h 窗，800有 50.5% 窗被污染最长 4.99 天，`transformer` 位置编码全错。现按 `间隔≠15min` 即分段，段头用段内首行填充，`common.schema.segment_bounds` 全局原语，守卫 13 项。
2. **目标错（OQ-13）**：2842 `p1+p2`、2844 `p3+p4` 训完才发现真目标 `p1/p2`，旧结论 `SAE 0.372→0.0039` 全降级。**先定 target_col 再跑。**
3. **800 暂停（OQ-16）**：分路不在 `p1/p2/p3`，12 篇 `p1` 分析全作废待 `p4`。**新用户第一天就定 pN。**
4. **加权证伪**：训练池 3 个全关天加 `off_day_weight 3.0`，`fp 258→299` 更差（不产生新信息，还把开机日权重挤到 0.89 伤幅值 `+16%`）。数据少就补数，别加权。
5. **阈值看错表**：`decision 10` 看 `offline F1` 说无效，实则 `offline` 契约上就不进 `decision`。**看能力调模型，看交付调阈值。**
6. **单文件加载**：`--base-config` 只读一个文件，`default.yaml` 不参与（曾致 2844 试点被全范围门禁拦）。`day_gate` 必须各 base 文件同步，`test_config_defaults` 守卫。
7. **多工作副本**：`nilm_model_tune` 与 `.../nilm_new` 并存致运行时缺键，以产物 `decision_thr_w` 列为准，执行包必含 `Select-String` 预检（`仓库预检≠运行时生效`，`audit` 以产物自描述为准）。
8. **`901` 四路合并强绑 `infer_model` + 轻载过渡带连锁冲高**：`800080270901`（`p1+p2+p3+p4`，`pt=1, ct=1` 大厂母线淹没）在本地 `time_filters.json` 残留了 `"infer_model": "transformer"`，旁路了同场 `val F1=0.993` 的冠军 `ridge`；叠加 15min 爬坡与单机低频尾端把 `on_thr_w="auto"` 推至 `300W`（翻转 `30%+` 轻载真值），使 `transformer(raw)` 在反坍缩护栏下冲顶 `decision_thr_w=500W`，导致单机轻载日逐日 `F1=0`。**切记：除特殊指定外勿在 `time_filters.json` 写死 `infer_model`，多路变频轻载回路须核对单台最小档显式锚定 `on_thr_w`（见 `§4.8`）。**

---

## 11. 常见问题 18 问

**Q1: 我只有 7 天数据能上线吗？** 能跑但不建议当生产。`history/proportional` 可先当影子，`transformer` 等 30 天再切。  
**Q2: `on_thr` 和 `decision` 能否统一成 400？** 别。会把 10-400W 真开点重定义为关，报表好看但漏报被洗掉（`target [10,400)` 约 21 点）。  
**Q3: `SAE 1e12` 是不是崩了？** 不是，全关日 `Σy=0` 除零伪值（D-7），聚合排除，看 `F1`。  
**Q4: 800 为什么不让分析？** `p1/p2/p3` 都不是真目标，`p4` 待查。你的新用户定准 `pN` 就不踩。  
**Q5: `B相 0` 要修吗？** 不修，人为删 B 相，置 0 为设计（`CORRECTION_B_PHASE` 已废弃单相复用）。  
**Q6: `P/(U·I·PF)=1.065` 正常吗？** 待核对倍率（OQ-11），`multiplier 0.001` 已配，不阻断。  
**Q7: `val/test P 0.44` 是模型差吗？** 不是，阈值 10W 量高功率回路自然低 `P`，`decision 400` 后 `P 0.93` 即阈值可救，`R 0.96` 守线即排序能力在。  
**Q8: 训练池全关天太多要重划分吗？** `B 40天 hand-anchor 10/14` 已均衡，50/50 需丢 6 天换 7.5pct，`P0 lag5` 收益 `+0.10` 远大于重划分 `+0.01`。  
**Q9: 推理无分路真值怎么评？** 正常，`inference_result.csv` 仍产，`metrics_daily_chain` 跳过，无真值不阻断推理。  
**Q10: 改 `decision` 要重训吗？** 完全不用，`threshold_sweep` 离线扫即可，`offline` 不变即改阈不改权重。  
**Q11: `batch` 扫到 `INVALID_FILENAME` 目录？** 1 个错文件致整目录 FAIL，`infers/trains` 各余 1 非法目录全量前需删或重命名。  
**Q12: 怎么证明 GPU 和 CPU 结果一致？** 同种子 `2844` `val_loss 0.349628` 第5次逐位复现即金标准，`audit I9` 与 `baseline` 逐键一致为放行门。  
**Q13: 审计报“期望唯一用户目录 实际:['infer','train']”怎么办？** 这是 `--run-root` 指向歧义：`outputs/<user>` 本身已含 `train/infer`，旧版脚本误判为父目录。v2026-09-18 已兼容——`--run-root outputs/<user>`（形式 A）与 `--run-root outputs --user-key <user>`（形式 B）均可；旧版请升级 `scripts/audit_user_run.py` 或改用形式 B。你的 `800080270856_4206810972139` 即此例：`python scripts/audit_user_run.py --run-root outputs/800080270856_4206810972139 --expect-n 2629 --expect-confusion 1036,77,21,1495 --expect-off-day-fp 18 --baseline-run outputs/800080270856_4206810972139` 已可直接过。  
**Q14: Step 6 审计2项 `总混淆/全关日fp` 没过，要改文档还是删掉？** **不删，留作可选回归门禁（I8），文档加注即可。** `I8` 的 `1036,77,21,1495/18` 是 `2844` 快照，`800080270856` 实测 `580,19,9,2021/0`（0全关天）必然 `✗`——这是抄模板所致，不是缺陷。正确用法见 Step 6 黄框：新用户第1次不带 `--expect-*` 看真实值，第2次再固化；也可一直省略 `I8`，`T1-T7/I1-I7/I9-I10` 已保核心正确性。本次 `2✗` 已判 `800080270856` 生产可放行（`F1 0.976`），改实测期望即全绿。  
**Q15: Step 4 选阈值报 `OSError: Invalid argument: '.../train/*/predictions/train_predictions.csv'` 怎么办？** 这是 **Windows PowerShell 未展开 `*` 通配**（bash 会展开，PowerShell 不会），`pd.read_csv('.../*/...')` 直接当文件名打开必然 `Errno 22`。已在 `scripts/threshold_sweep.py v2026-09-19` 修复：脚本内部 `glob` 自动展开 `*?[]`，排序取最新时间戳目录，PowerShell/bash 均可（建议 `--csv ".../*/..."` 加引号防 bash 提前展开）。你的 `800080270733_4206673297219` 即此例：`python scripts/threshold_sweep.py --csv "outputs/800080270733_4206673297219/train/*/predictions/train_predictions.csv" --pred-col pred_transformer --state-col pred_state_transformer --split test --thresholds 10,30,50,100,150,200,300,400,500 --min-on 1 --fill-off 3` 升级后即过；旧版请手动替换 `*` 为真实时间戳如 `train/20260103_000000/predictions/train_predictions.csv` 或用 `$csv=(Get-ChildItem ... | Sort | Select -Last 1).FullName` 取最新。  
**Q16: 一键脚本 `Step5 推理` 报 `KeyError: STATUS_COLUMNS / DATA_MISSING_BUS : data/infers/<user> 不存在` 怎么办？** 这是 **该用户无 `data/infers/<user>` 推理数据**（如 `800080270750_4206668913762` `trains 18 / infers 16` 中缺该目录），一键第二段 `--stage infer` 空批次所致。已在 `nilm/pipeline/batch.py v2026-09-18` 修复：空批次不再 `KeyError`，改为写 `batch_status.csv DATA_MISSING_BUS` 并正常结束（`batch_status 1 行 0 OK`）；`scripts/auto_run_steps2to5.py` 已改为 `--stage train` 分段 + 缺 `infer` 自动 `WARN 跳过`（`WARN Step5 跳过：data/infers/<user> 不存在`），`阈值 infer 链` 同步 `WARN 跳过`，`train 链阈值` 仍正常。**无需处理，按提示继续即可；需推理请另备 `data/infers/<user>/e241_...-Ch1-*.csv` 后 `--stage infer` 或 `--skip-infer` 仅训。** 旧版临时绕过：`python scripts/auto_run_steps2to5.py --user-key <key> --stage train` 或 `--skip-infer`。  
**Q17: 新用户接入时，五个核心参数（`pbus_mode / on_thr_w / decision_thr_w / post_min_on / post_fill_short_off`）可以全部填 `"auto"` 吗？什么时候必须改回手工数值？** **可以且推荐新用户首跑全填 `"auto"`**（`auto_run_steps2to5.py` 对新用户默认全 `"auto"`）。首跑完成后看两条线索：① 若控制台全是亮黄提示（无亮红 `[AUTO-ON-THR-WARN]`）且 `metrics_daily_chain.csv` 逐日 `F1` 稳定达标，可直接加 `--stage sync-thr --save-config` 将定稿值固化入库；② 若出现亮红 `[AUTO-ON-THR-WARN]`、或像 `901` 那样多路变频合并回路存在 `200~300W` 轻载巡航档导致逐日表出现伪全关日 `F1=0`，则按台账最小工作档显式指定 `--on-thr 200`（显式数值永远 100% 优先于 `"auto"`）。  
**Q18: 为什么命令行传了 `--on-thr auto --decision-thr auto`，推理时还是没用训练评出的 `best=ridge`，反而用了 `transformer`？** 因为 `auto_run_steps2to5.py` 生成临时 `overlay` 时只覆盖命令行显式传入的阈值/缩放键，原 `configs/time_filters.json` 该用户节点中若存有历史遗留的 `"infer_model": "transformer"` 会原样保留生效（详见 `§4.8`）。删掉 `time_filters.json` 中该用户的 `"infer_model"` 字段后重跑，校准与推理即自动对齐 `best_model`。

---

## 12. 附录：模板与速查卡

### A. 新用户 `time_filters.json` 模板（推荐首跑全 `"auto"`，跑通验收后 `--save-config` 固化）

```json
{
  "900080270900_4200000000001": {
    "target_col": "p2",
    "on_thr_w": "auto",
    "decision_thr_w": "auto",
    "pbus_mode": "auto",
    "post_min_on": "auto",
    "post_fill_short_off": "auto",
    "quality": {"day_gate": true, "min_on_day_ratio": 0.2},
    "train": {"include": [["2025-07-10","2026-06-30"]], "exclude": []},
    "infer": {"include": [["2026-07-01","2026-07-31"]], "exclude": []},
    "splits": {"train": {"include": []}, "val": {"include": []}, "test": {"include": []}}
  },
  "_default": {
    "train": {"exclude": [["2026-07-01","2026-12-31"]]},
    "infer": {"include": [["2026-07-01","2026-12-31"]]}
  }
}
```

### B. 命令速查（PowerShell / bash 通用）

```powershell
# 一键 Step 2-5（新用户缺配置自动补全 auto + day_gate；已有用户可显式传 auto 走临时 overlay 试跑）
python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219
python scripts/auto_run_steps2to5.py --user-key 800080270901_4200008005677 --target-col p1+p2+p3+p4 --on-thr auto --decision-thr auto --min-on auto --fill-off auto --pbus-mode auto --force
# 零重训双链收口同步 / 固化写回 configs/time_filters.json（自动备份 .bak.auto）
python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219 --stage sync-thr --save-config
python scripts/auto_run_steps2to5.py --user-key 800080270901_4200008005677 --stage sync-thr --decision-thr 200 --min-on 1 --fill-off 3 --save-config
.\scripts\one_click_733.ps1                                   # 等价 PowerShell 封装
python scripts/auto_run_steps2to5.py --help                  # --stage all|train|infer|threshold|sync-thr / --save-config / --force
# 单户训练+推理（分步，同上一键的底层）
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs --user-key 900080270900_4200000000001
# 阈值扫（* 通配已兼容 PowerShell，v2026-09-19）
python scripts/threshold_sweep.py --csv "outputs/900080270900_4200000000001/infer/*/predictions/inference_result.csv" --pred-col pred --state-col pred_state --thresholds 10,30,50,100,150,200,300,400,500
# 审计（形式 A 用户目录；批量多用户用 --run-root outputs --user-key <user>）
# 新用户第1次不带期望：
python scripts/audit_user_run.py --run-root outputs/900080270900_4200000000001
# 固化期望（例 2844 模板值，换用户请用实测值 580,19,9,2021）：
python scripts/audit_user_run.py --run-root outputs/900080270900_4200000000001 --expect-n 2629 --expect-confusion 1036,77,21,1495 --expect-off-day-fp 18
# 审计（形式 B 父目录+指名）
# python scripts/audit_user_run.py --run-root outputs --user-key 900080270900_4200000000001 --expect-n 2629 --expect-confusion 1036,77,21,1495 --expect-off-day-fp 18
# 全量
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --data-root data --output-root outputs
```

### C. 输出速查

| 路径 | 人话 |
|---|---|
| `outputs/<key>/train/<ts>/metrics_by_split.csv` | 能力口径总表（选型用） |
| `outputs/<key>/train/<ts>/metrics_daily_chain.csv` | 交付口径日级（全关fp在此） |
| `outputs/<key>/infer/<ts>/predictions/inference_result.csv` | 交付列 `pred_state` |
| `outputs/batch/<ts>/batch_status.csv` | 批量状态表（user_id） |

---

*维护：稳定结论/方法论/SOP 变时整篇重写对账（BOOTSTRAP 收尾§2），不追加流水。疑问先看 `REPORT_TEST.md 18专题` 与 `REPORT.md 8条`，结论均可溯源。 questions: 随时提。*

## 批量独立用户模型：CLI覆盖与一次配置备份

`run_batch_users.py`现支持与`auto_run_steps2to5.py`一致的
`--on-thr`、`--decision-thr`、`--min-on`、`--fill-off`、`--pbus-mode`、
`--split-strategy`及`--save-config`。传入其中任何一项时，批量入口串行复用
单用户编排（参数解析、overlay、自动定参、收口和写回），不训练共享泛化模型。
未传这些参数时保留原批量执行路径。

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
python scripts/run_batch_users.py `
  --time-filter-config configs/time_filters.json `
  --base-config configs/base_optimal.yaml `
  --data-root data --output-root outputs `
  --on-thr auto --decision-thr auto --min-on auto --fill-off auto `
  --pbus-mode auto --split-strategy auto `
  --stage train --save-config --force
```

- 不传`--user-key`遍历训练目录/配置用户并集；传入则仅执行指定用户。
- 基础配置仍默认`configs/default.yaml`，需要与auto脚本默认一致时显式传`base_optimal.yaml`。
- 每次参数化批量任务在首个用户执行前备份原JSON一次，后续所有用户写回共用该备份；
  旧备份不覆盖。本轮无用户则不备份。不要并发运行写同一配置的批量任务。
- 显式auto写回仍要求同时`--save-config --force`；`--no-resume`不等同该写回授权。
  未传的参数沿用用户配置。auto执行期间仍可能生成overlay；新用户默认补配置沿用单用户行为。
- `--stage train`只训练及窗口检查，不推理、不执行双链联合定参/独立阈值扫描。
- 用户异常隔离，继续后续用户；统一输出位置与四文件契约见下节，不再生成逐户批量状态表。
  参数化批量任一异常或阶段失败返回非零；force/no-resume不会用旧_DONE掩盖重跑失败。

本机模式B验证（沙盒未执行pytest或模型训练）：

```powershell
python -m pytest tests/test_parameterized_batch_cli.py tests/test_batch.py tests/test_auto_thresholds.py -q
```

新增测试以mock隔离训练，覆盖参数传递、原配置仅备份一次且跨用户累积更新、异常隔离、
no-resume不冒充force、旧入口兼容、非法参数、旧_DONE不掩盖失败。测试结果需以本机实录为准。

## 批量训练/推理统一四文件汇总（当前契约）

`run_batch_users.py --stage train|infer|all`的普通批量与参数化批量均自动输出，
不需新增汇总开关。每次任务只生成一套四个CSV，位于：

```text
outputs/batch/summary_YYYYMMDD_hhmmss/
  batch_status.csv
  batch_metrics.csv
  batch_daily_metrics.csv
  batch_data_periods.csv
```

自定义output-root时使用`<output-root>/batch/summary_.../`。
同秒启动的任务通过原子目录预留递增秒值，避免覆盖，目录名称仍保持上述格式。
历史已有输出不删除，但新任务不再生成`batch_summary.csv`、`batch_model_metrics.csv`、
`parameterized_batch_*.csv`或逐个用户的批量状态CSV。

| 文件 | 内容 |
|---|---|
| `batch_status.csv` | 所有用户×请求阶段的状态、错误原因、精确产物目录、所选模型、评估可用性和报告警告；异常、质量失败及resume跳过均保留 |
| `batch_metrics.csv` | 所有用户整体模型评估：model、train/val/test或infer、metric_scope、指标、六项实际参数及其请求/配置/来源 |
| `batch_daily_metrics.csv` | 所有用户每日模型评估：model、split、date、n_points、metric_scope、指标和同样六项参数 |
| `batch_data_periods.csv` | 每用户每split使用的实际起止时间、行数、有效标签行数、完整日期列表、配置时间范围 |

六项参数列：`on_thr_w`、`decision_thr_w`、`post_min_on`、
`post_fill_short_off`、`pbus_mode`、`split_strategy`。整体和每日指标表每行均包含这些列。
其中split_strategy优先读取`split_decision.resolved_mode`，不只显示auto；
推理从其meta明确链接的训练产物读取该字段，因为推理本身不重新划分训练集。
请求值在`*_requested`，归档配置值在`*_configured`，来源在`*_source`；缺失的值不伪造。
每日原表若显式记录了某参数，优先保留该行实际值。

- `metric_scope=raw_on_thr`表示功率阈值能力口径；`decision+runs`表示最终判决链口径。
  附带的六项值用于标识本次运行配置，不表示raw评估应用了游程后处理。
- 整体指标读取现有整体评估文件，不用日级指标均值替代SAE/R²。
  整体链F1按日级TP/FP/FN/TN汇总；无计数时用导出状态，并遵循infer excluded_days。
- 每日指标直接汇集`metrics_daily.csv`和`metrics_daily_chain.csv`，不重新训练或推理。
  训练包含全部已导出模型的train/val/test，推理使用该用户实际运行模型。
- 无标签推理不虚构评估值；缺少日级产物则没有该用户的日级指标行，其状态仍在状态表中。
  失败任务不读历史成功指标；断点续跑明确标记复用及来源。
- 配置时间段与实际预测覆盖范围分开；完整日期列表保留中间断档事实。
  失败或无预测文件仍在时间段表保留用户/阶段及可取得的配置时间段，实际日期留空。
- 参数化任务的子进程只通过自动清理的临时JSON回传状态，不落逐用户批量报告。
  在自动定参/同步完成后统一读取最终产物；临时文件不会留在四文件目录中。
  `orchestration_status/message`另记后续收口异常，不掩盖已完成阶段的真实状态。
- 原有逐用户模型、预测及评估产物仍保留；本次只统一批量汇总，不改训练/推理算法。
  配置仍在首个用户前仅备份一次，汇总不增加备份。

本机模式B回归验证（本轮沙盒未执行pytest/训练/推理）：

```powershell
python -m pytest tests/test_batch_report.py tests/test_parameterized_batch_cli.py tests/test_batch.py -q
```

批量推理示例：

```powershell
python scripts/run_batch_users.py --time-filter-config configs/time_filters.json --base-config configs/base_optimal.yaml --stage infer --force
```

## 仅配置文件用户白名单：--config-users-only

批量入口新增可选开关`--config-users-only`，适用普通批量与六项定参的参数化批量，
支持`--stage train`、`infer`和`all`。启用后仅处理`--time-filter-config`指定JSON
中的合法用户键（排除_default等保留键，支持已有_user_id_map映射），去重排序串行执行。
数据仍从data/trains或data/infers读取，但data中其他用户不会训练、推理、补配置或进入批量状态表。
配置用户缺少对应阶段数据时，记录DATA_MISSING_BUS，不静默剔除。

```powershell
python scripts/run_batch_users.py `
  --time-filter-config configs/time_filters-single.json `
  --base-config configs/base_optimal.yaml `
  --data-root data --output-root outputs `
  --config-users-only `
  --on-thr auto --decision-thr auto --min-on auto --fill-off auto `
  --pbus-mode auto --split-strategy auto `
  --stage train --save-config --force
```

推理同样添加该开关即可：

```powershell
python scripts/run_batch_users.py --time-filter-config configs/time_filters-single.json --base-config configs/base_optimal.yaml --config-users-only --stage infer --force
```

- 不传该开关保持原选择行为：train为配置/data并集，infer为data/infers扫描用户。
- 与`--user-key`同时传入时仅处理该配置用户；若不在配置名单则执行前报错，不扩充白名单。
- 空白名单不回退data目录，不执行用户任务；参数化空任务不备份配置。
- 四文件summary目录和首用户前仅备份一次的规则保持不变。
- 本机回归（本轮未在沙盒运行pytest/训练/推理）：

```powershell
python -m pytest tests/test_config_users_only.py tests/test_parameterized_batch_cli.py tests/test_batch_report.py tests/test_batch.py -q
```


## 指标汇总列精简（batch_metrics与batch_daily_metrics）

两张指标表均保留六项实际值：`on_thr_w`、`decision_thr_w`、`post_min_on`、
`post_fill_short_off`、`pbus_mode`、`split_strategy`；不再输出这六项的
`*_requested`、`*_configured`共12列。六个`*_source`列合并为一个`param_source`，
只显示文件名（通常为`meta.json`），不包含目录路径。Windows与POSIX路径均支持。
同名来源去重；异常情况下有不同来源文件名时用分号连接，全部来源缺失则留空。
空指标表也输出相同新表头。既有`source`（每日评估文件来源）、`output_dir`等
其他溯源列不属于此次删除范围，保持不变；状态表、时间段表、指标数值不变。
此规则替代前文两张指标表输出参数请求/配置/六来源列的旧说明。

本机模式B验证：

```powershell
python -m pytest tests/test_batch_report.py tests/test_parameterized_batch_cli.py tests/test_config_users_only.py tests/test_batch.py -q
```

## 指标来源路径更新：相对于每行output_dir

`batch_metrics.csv`与`batch_daily_metrics.csv`中的`source`、`param_source`
统一保存相对于该行`output_dir`的文件路径，替代上一节仅文件名的param_source规则。
例如`source=metrics_daily.csv`、`metrics_daily_chain.csv`，或状态回退来源
`predictions/inference_result.csv`；`param_source=meta.json`。
整体raw来源也明确写入metrics_by_split.csv、旧产物metrics.json或infer的offline_metrics.json。
推理若从其他训练目录继承切分信息，将保留真实相对路径，例如
`meta.json;../../train/<训练运行目录>/meta.json`，不会把不同目录的同名meta.json合并丢失。
路径统一使用`/`，支持Windows/POSIX；来源缺失或Windows跨盘无法表示相对路径时留空。
不修改output_dir自身、状态/时间段表或历史CSV；六实际参数与评估数值不变。

## 按运行日期/时间清理单用户模型产物（独立脚本）

新增`scripts/cleanup_single_user_outputs.py`，仅清理
`<output-root>/<user_key>/train|infer/YYYYMMDD_HHMMSS[_n]/`运行目录。
**时间指输出目录名中的运行生成时间，不是CSV内的用户数据日期，也不是文件修改时间。**
默认dry-run，仅列出候选；真正永久删除必须同时传`--execute --yes`。
请先预览确认，停止相关训练/推理进程后再删除。删除不可恢复，不自动删关联推理或重建汇总。

单用户指定日期（整天）：

```powershell
python scripts/cleanup_single_user_outputs.py --user-key 800080270733_4206673297219 --stage train --at 2026-09-10
```

精确时间点（秒），或指定多个用户/多个日期时间：

```powershell
python scripts/cleanup_single_user_outputs.py --user-key 800080270733_4206673297219 800080270712_4206880368269 --stage all --at 20260910_123456
python scripts/cleanup_single_user_outputs.py --user-key 800080270733_4206673297219 --stage infer --at 2026-09-10 "2026-09-11 12:34:56"
```

按data目录用户批量选择（默认stage=all，取data/trains和data/infers用户并集；
指定train或infer时只扫描对应数据根，不要求CSV完整；仅清理这些用户的输出，绝不删除data）：

```powershell
python scripts/cleanup_single_user_outputs.py --all-data-users --data-root data --output-root outputs --stage all --at 2026-09-10
```

仅按配置文件用户批量选择（data额外用户不参与，配置不修改、不备份）：

```powershell
python scripts/cleanup_single_user_outputs.py --config-users-only --time-filter-config configs/time_filters-single.json --stage train --at 2026-09-10
```

上述预览确认后，在同一命令末尾追加`--execute --yes`执行删除。
三种用户选择方式互斥且必须指定一种；配置名单为空时不回退data。
--at支持YYYY-MM-DD、YYYYMMDD、YYYYMMDD_HHMMSS、带引号的YYYY-MM-DD HH:MM:SS及T分隔时间；
精确秒匹配同时包含同秒碰撞后缀目录（如20260910_123456_1），日期匹配整天。
不支持通配符/默认删除全部历史，不处理latest、batch汇总目录或任意非时间戳目录。
运行目录内已完成或失败产物都会删除，不以_DONE作为清理前提。

安全边界：先校验完整计划，再逐目录删除前复查；拒绝目录层级中的符号链接/Windows reparse point、
仓库根或其上级、data树及.git作为output-root。保留用户/stage父目录。
清理训练产物会使后续推理缺失模型或改变latest选择；已有推理meta/批量汇总可能指向已删除产物，
脚本不静默重写这些历史引用。失败继续处理后续目标并以非零退出；没有匹配目录则0项正常退出。

本机模式B测试（测试仅操作pytest tmp_path临时目录，不触碰真实outputs）：

```powershell
python -m pytest tests/test_cleanup_single_user_outputs.py -q
```

本轮沙盒仅语法/diff检查，没有执行清理、pytest、训练或推理。

## 目标负荷分路内部/时序漂移详细分析（只读独立脚本）

入口`scripts/analyze_target_drift.py`，不训练模型、不修改原始CSV、不写回或备份配置，
不影响V1/V2/V3运行链路。分析“同一用户目标分路随时间是否变化”，不是跨用户泛化检验。

### 用户范围与示例

四种需求由三种互斥选择方式覆盖：`--user-key`一个或多个完整用户键，
`--all-data-users`扫描data对应阶段目录，`--config-users-only`仅配置用户。
配置文件必须指定，用于真实target_col、branch_scale、阈值及时间范围，不猜测目标分路。

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
# 单用户；多用户直接在--user-key后继续填写用户键
python scripts/analyze_target_drift.py --user-key 800080270733_4206673297219 --time-filter-config configs/time_filters-single.json --stage train
# data目录全部用户：stage=all取trains与infers用户并集，逐阶段独立分析
python scripts/analyze_target_drift.py --all-data-users --time-filter-config configs/time_filters-single.json --stage all
# 只配置文件用户，不纳入data额外用户
python scripts/analyze_target_drift.py --config-users-only --time-filter-config configs/time_filters-single.json --base-config configs/base_optimal.yaml --stage train --reference-days 28 --window-days 7 --min-samples 96 --min-coverage 0.8
```

默认data-root=data、output-root=outputs/target_drift、stage=train、sample-minutes=15。
可用`--target-col p1+p2`覆盖所有选择用户的目标，`--on-thr 10`固定分析用阈值；
只有确认所有选中用户均适用相同目标时才使用全局覆盖。
当data用户无明确用户/_default target_col且无CLI覆盖时记录FAILED，不自动补p1配置。
数据只读目标分路文件，不要求总线存在，支持复合目标并对每个组成分路单独统计。

### 分析内容与产物

输出到`outputs/target_drift/drift_<时间戳>/`：

| 文件 | 内容 |
|---|---|
| `status.csv` | 所有用户/阶段成功或错误、日期范围、目标/阈值、重复与非法时间行、可用比较数 |
| `manifest.json` | 配置/源码/输入文件SHA256、文件库存、加载报告、缩放、阈值决策、运行参数与依赖版本 |
| `summary.md` | 按用户/阶段列出相对早期参考段变化较大的目标窗口及覆盖不足提示 |
| `daily.csv` | 目标及组成分路逐日覆盖、均值/标准差/极值/P01~P99/零负值占比；目标开启占比/开启幅值/关机均值/日内开段统计 |
| `windows.csv` | 参考段与后续窗口的同类统计 |
| `comparisons.csv` | 当前窗口对固定参考段及相邻前窗：KS距离、精确经验一维Wasserstein、归一化W1、PSI、JS、均值/中位数差、目标开机占比差、条件on/off幅值变化、同小时/星期槽位均值差 |
| `profiles.csv` | 每窗口的24小时与星期一至星期日（0~6）分组统计，辅助识别运行日程变化 |
| `gaps.csv` | 目标/分路连续缺失的起止时间及缺失点数，不跨时间排除段合并 |
| `README.md` | 指标定义/读表顺序及诊断限制 |

### 统计和解读边界

- 第一段默认28个日历天固定参考，后续按7天不重叠窗口，最后不足7天仍记录覆盖。
  不按样本量重新随机切分，不用未来数据拟合参考分箱或阈值。
- 原有CsvBranchLoader排序、重复时间保留首条的规则复用，重复/非法时间库存明确记录。
  应用配置branch_scale及train/infer include/exclude；不插值、不裁负值、不移动时间戳。
  复合目标任何组成分路缺失则目标缺失，不能把缺失当0。
- 在指定固定采样网格统计缺失和覆盖，配置明确排除的时间不计缺失；离网时间戳报错，
  不静默重采样。有效范围从实际数据首日至末日，不推测配置范围外未采到的历史。
- `on_thr_w=auto`时仅用参考段目标调用现有阈值解析（无总线条件），冻结用于后续窗口，
  决策理由/置信度存manifest。这是分析阈值，不承诺等同生产含总线校准；infer auto同样仅属事后诊断。
- 至少96有效点且双方覆盖>=0.8才输出整体漂移统计，否则INSUFFICIENT_DATA；
  on/off条件幅值还须双方各有足够子集样本。组件行不独立套用整体目标开关阈值。
- PSI/JS固定使用参考分位数分箱及两端尾箱、平滑；常量参考可比较，但不套用通用“显著漂移”阈值。
  KS是效应量，无IID p值，考虑到时序自相关不假设样本独立。多窗口排序只用于探索，不是模型挑选。
- 开机占比变化可能来自季节/工况，开启条件幅值变化也不证明设备故障、倍率错误或传感器漂移。
  小时/星期画像为匹配槽位描述，不是已消除季节性或协变量差异的因果估计。
- sampled_energy_proxy=有效采样功率之和×名义间隔小时/1000，单位沿用配置缩放后的分路功率
  （运行链路约定W则为kWh近似）；瞬时采样及缺失场景下不是实测电量，不填补缺测电量。
- 开机段按采样网格/自然日/缺失分断，边界段可能截断；没有监测窗口不等于没有漂移。
- 不执行总线对齐/质量day_gate/模型train-val-test分割，因此不是正式训练链路回放。
  `--stage all`分别分析两个数据根，不把重叠train/infer数据拼接，也不声称已做跨域假设检验。
- 用户/阶段异常隔离继续批量，任一失败返回非零；无标签的infer无分路时明确失败，不生成虚构诊断。

本机模式B验证（新增合成fixture；本轮沙盒未运行pytest或实际数据分析）：

```powershell
python -m pytest tests/test_target_drift.py -q
```

建议先回收status、summary、comparisons、daily、manifest，结合gaps/profiles解释，
勿直接据某个PSI/KS数值删除数据或调整生产参数。

## 时间段表来源路径

`batch_data_periods.csv`的`source`也统一使用相对于本行`output_dir`的文件路径：
训练为`predictions/train_predictions.csv`，推理为`predictions/inference_result.csv`。
缺失来源留空，空表仍保留source列；路径/分隔规则复用指标表的跨平台转换。
不修改output_dir、实际数据时间段、指标或历史CSV。

## 漂移分析目标分路强制质量门禁（更新）

`analyze_target_drift.py`现先检查质量，质量不达标不执行漂移分析，也不自动定开启阈值。
此规则替代旧版本“只在比较窗口过滤覆盖率”的方式，原有命令无需新增开关。

1. 合并`base-config.quality`和用户级`quality`（用户覆盖同名字段）。使用
   `max_missing_rate`、`min_coverage`、`min_score`、`min_days`、`max_daily_missing_rate`。
   缺省分别为0.3、0.5、50、14、max_missing_rate；未新增放宽门槛的CLI。
2. 在时间配置过滤后的**完整允许采样网格**上检查每个组成分路及合成目标。
   缺失时间戳算缺失；include/exclude明确排除的区间不算缺失。
   覆盖率=有效点/允许网格点，质量得分/负功率异常规则复用既有validator；无有效点强制失败。
3. 任一目标/组成分路整段质量失败，或全部组成与目标同时合格的日期不足min_days，
   对应用户/阶段标为`DATA_QUALITY_FAILED`，不产生该对象的daily/windows/profiles/comparisons/gaps漂移行。
   只输出status及质量证据，继续处理其他用户/阶段，整体返回非零。
4. 整段通过后，逐日按min_score、min_coverage及max_daily_missing_rate筛选，
   不合格日期不参与后续阈值和漂移分析，并从后续预期网格中排除，避免被重新当样本带回。
   参考段从首个通过日期起算，仍是日历长度，不把分散日期压缩为连续时间。
5. 新增`quality.csv`（目标及组成分路整段检查）、`quality_daily.csv`（逐日检查），
   manifest记录实际门槛、合格/剔除日期、失败原因和validator源码SHA；summary对质量失败明确提示未分析。

这里只判断目标分路，不要求总线质量，不改生产day_gate/gate_scope；这些生产开关不能绕过分析门禁。
不插值或裁负值来人为修复质量；负功率按base preprocess.allow_negative_power判定。
正常完整全零日期不是自动质量失败（零编码真实性仍不能仅靠统计识别），也不以“有无漂移”决定数据合格。
全范围门禁默认先于逐日过滤：若长缺口导致整段不达标，不会只拿少数好日继续分析。
若要分析确有依据的连续可用时间段，应明确配置对应include/exclude后重新运行，不应事后删难样本追求好指标。
旧analyze_data回传和历史报告不自动修改，不宣称旧结果已经通过新门禁。

本机模式B验证（本轮未执行pytest/真实数据分析）：

```powershell
python -m pytest tests/test_target_drift.py -q
```

## 更新：漂移分析仅使用有目标数据且当天得分达标的日期

本节替代上节“整段先判”的分析门禁口径（不改变生产训练门禁）：

- 时间配置过滤后，目标当天至少有1个有限有效点才是候选日。复合目标须同一时刻所有组成分路均有效；完整零日仍是有数据日。
- 用现有validator的逐日质量评分公式（`_day_score`），按实际采样间隔对应的每天预期点数评分，保留当天缺失、异常负值惩罚。目标与每个组成分路当天得分均须`>= quality.min_score`，用户级配置覆盖base，缺省50。
- **只将合格日期送入阈值计算和全部漂移统计**。整段质量得分只作诊断，不再因整体差、长缺口、min_days或整体缺失/覆盖阈值否决其中的好日；窗口比较本身的min_samples/min_coverage仍生效。
- 当天只有少量数据不等于合格；例如96点/日只有48点有效、无异常时得分50。完整全零日得分100。配置排除了部分时段也不会凭剩下少量点冒充完整高分日。
- 无数据日期不进入分析分母、daily/windows/profiles/gaps；得分不达标日期同样排除。无合格日记DATA_QUALITY_FAILED，不定阈值、不分析。quality_daily保留有数据日的评分/原因，manifest分别记录observed_days、no_data_days、qualified_days、rejected_days，status记录对应数量。
- 参考/周窗保留真实日历日期，不拼接跨空窗的日期；完全无合格样本的窗口不输出，previous比较指向前一个实际有样本窗口并记录reference_window_id。报告覆盖率仅代表所选合格日期，不能解释为全日历覆盖率；长缺口通过manifest无数据日期审计，不当作关闭或插值填补。
- 旧回传不改写，需要重新运行脚本得到新口径结果。命令不变。本轮仅AST/diff静态验证，合成回归交本机执行。

## 漂移分析CSV中文表头

`analyze_target_drift.py`新生成的8个CSV（status、quality、quality_daily、daily、windows、comparisons、profiles、gaps）统一使用中文表头，仍为UTF-8 BOM，便于Excel打开。文件名、数据数值、状态/枚举值及内部计算英文字段不变。旧CSV不会回写。

常用对照：user_key→用户标识、stage→数据阶段、channel→分析通道、quality_score→质量得分（0至100）、mean→平均功率（W）、on_ratio→开启占比（0至1）、status→状态。生成目录的`csv_headers.json`提供完整英文→中文映射，manifest注明表头语言和映射路径；原有读取CSV英文字段的下游代码需要更新，可用该映射反向rename恢复内部字段名。manifest本身仍使用英文字段。

README增加枚举解释：target是目标整体，pN是组成分路；train/infer是训练/推理数据；reference/monitor是参考/监测窗口，reference/previous比较分别对照固定参考段/前一实际有样本窗口。小时编号0至23，星期0周一至6周日。覆盖率/比例为0至1，功率变化是当前减对照；单位以配置缩放正确为前提。

表头翻译统一在导出层处理，含空表以及开启/关闭条件分布动态字段；缺少映射会明确报错，防止新增字段静默漏翻。仅修改本分析脚本输出，不影响训练/推理或batch_report CSV。

## 全时间段目标功率档位区间统计

漂移分析新增两张中文表头CSV：
- **power_bins.csv**：每用户、每stage的全时段目标功率区间汇总（主表）。
- daily_power_bins.csv：逐日区间明细，用于追溯主表。

沿用有目标数据且当天目标/组成分路得分达标的日期集合、branch_scale和时间过滤，不纳入无数据或低分日期。仅统计channel=target，不重复累计组成分路；train/infer分开统计。这里的“档位”是固定数值区间，不代表已识别设备真实物理档位。

默认边界（W）：0、10、100、200、300、500、800、1000、1500、2000、3000；自动补(-∞,0)及[3000,+∞)等尾区间。全部左含右不含，零属于[0,10)，精确边界属于右侧区间。负功率不裁剪（是否保留对应日期仍由日质量规则决定）。固定边界跨日期、用户一致，也可显式自定义：

```powershell
python scripts/analyze_target_drift.py --user-key <完整用户键> --time-filter-config configs/time_filters-single.json --stage train --power-bin-edges 0 10 100 300 500 800 1000 2000
```

主表每区间包括：区间上下界、实际出现天数、点数、全时段有效点占比、观测时长、平均/实际最小/最大功率、达到目标开启阈值点数和估算电量。全时段实际纳入天数、有效/缺失点数及时间跨度也在表中；这些总数在每个区间重复呈现，不应再次跨区间累加。上下界空值表示无穷，不是漏算。

- 主表点数、时长、电量由每日对应区间累加；平均功率按点数加权，**不平均每日占比**。区间占比=该区间全时段点数/全时段有效目标点数。
- 所有区间均输出，空区间点数/占比/时长/电量为0，平均/最小/最大留空。
- 缺失不当成零，观测时长=点数×采样分钟，不是连续运行时长；估算电量=采样功率和×采样小时/1000，不补缺失，负功率可产生负估算电量。默认10W分箱边界不代表用户开启阈值必为10W，实际阈值见表。
- 跨日汇总不要求日期连续，开始/结束只表示跨度；质量筛选后的覆盖不能代表全日历覆盖。
- 参数与边界在manifest.arguments中留痕。新表仍依赖该对象通过既有参考样本/阈值分析流程；质量失败或参考样本不足时不声称已产出有效统计。原脚本无新必填参数，旧回传不修改。

静态验证AST/diff通过；新增合成测试覆盖加权汇总、区间边界/尾部、NaN/无穷、空区间及错误参数，未执行pytest或真实用户分析。

## 更新：全时段统计改为“开机功率”区间

本节替代上节全功率分箱口径。`power_bins.csv`和`daily_power_bins.csv`文件名不变，但仅对质量达标日期中有限且`target >= 实际on_thr_w`的样本统计。阈值取原有固定配置/参考段自动解析结果，不另猜测10W。区间从实际阈值开始，仅保留高于阈值的--power-bin-edges边界，右端补正无穷、左含右不含。例如阈值25W、边界0 10 100 200时，区间为[25,100)、[100,200)、[200,+∞)。不再输出负功率/关机区间。

占比以开机采样点总数为分母；平均功率、最值、观测时长及估算电量也仅来自开机样本。全段按每日点数累加，不平均每日比例。每日/全段仍保留有效、关机、缺失点数，主表增加有开机样本天数作为背景；这些重复总数字段不可跨区间累加。

质量合格但全关的日期仍保留：不贡献开机点数；无开机样本时`开机区间统计状态=NO_ON_SAMPLES`，区间点数/时长/估算电量为0，占比及功率均值/最值留空，不能视为“开机功率为0”。整体分析状态OK也可能存在NO_ON_SAMPLES，含义不同。

不同用户阈值不同时区间首段可能不同，比较前应核对阈值与上下界。其他质量日筛选、漂移计算及参考条件不变。旧CSV不回写，读取旧区间占比中文列名的程序需适配新的“区间占开机有效点比例（0至1）”。这是描述性数值分箱，仍不推断真实设备物理档位。

## 更新：按全量每日启动平均功率构建用户统一档位

本节替代此前所有power_bins/daily_power_bins分箱说明。已删除旧固定边界分箱函数、--power-bin-edges参数和daily_power_bins.csv生成；不删除历史报告文件。power_bins.csv复用文件名但内容为**每日启动均值构建的档位**，不再是采样点直方图。

默认--stage all，统一档位强制同时扫描data/trains和data/infers；--stage train/infer现明确报错，避免误以为已拟合全量档位。仍保留各阶段include/exclude和目标/组成分路日质量得分筛选：“所有数据”指训练推理两侧所有通过既有筛选的数据，不放宽质量门槛。不存在或不合格一侧会在status留失败证据，可用一侧仍形成描述性档位；须结合manifest.level_fit_audit.stages核查实际参与来源，不把缺少一侧称为完整数据。

构建流程：同用户训练与推理合格目标序列合并，相同时间戳保留首个有效值（训练优先），同自然日只计一次。统一开启阈值由--on-thr或用户on_thr_w配置解析；auto在合并全量有效目标上描述性估算（与各阶段漂移参考阈值分开记录），不可作为生产模型校准或验证选参。某来源参考样本不足导致漂移失败时，已经通过日质量门禁的数据仍参与档位拟合。

“每日启动平均功率”定义为当天>=统一开启阈值的全部有限有效功率均值，不是启动瞬间冲击、不提取每次启动首点。无开启点的合格日标记“未开机”，不参与档位拟合。启动均值升序排序，分组内最大均值减最小均值不超过max(绝对容差, 相对容差×组内最小均值)，默认100W、0.2；按组功率升序编号档位1/2/...，防止仅按相邻差链式合并。

power_bins.csv每用户一套（stage=all），包含启动档位、档内日均值实际上下限、中心（日均值等权）、所属开机天数、占全部开机天比例、开机点数、合格日/开机日总数、阈值及容差。上下限是经验范围，不是覆盖全部功率轴的判别区间。全无开机样本时输出NO_ON_SAMPLES，无虚构数值档位；每日标记未开机。

daily.csv中channel=target新增“启动档位”“每日启动平均功率（W，训练推理合并）”“档位统计开机点数”“档位统一开启阈值（W）”；相同用户日期跨来源使用相同合并日均值及标签。组成分路行留空（不把目标档位冒充单分路档位）。原on_mean仍是该阶段自己的开机均值，不保证与合并日均值相同，实际阈值也可能不同。缺少漂移日行时补充目标档位行，原漂移统计列留空，需结合status判断漂移是否成功。

```powershell
python scripts/analyze_target_drift.py --user-key <完整用户键> --time-filter-config configs/time_filters-single.json --stage all --level-abs-gap-w 100 --level-relative-gap 0.2
```

仅用于离线描述性经验档位，不等同设备真实物理档位，不承诺跨新增数据重跑编号稳定。manifest含合并来源/重复时间戳/统一阈值决策，CSV继续中文表头。新旧power_bins结构不兼容，应重新运行后查看，不混用历史结果。

## 独立判定上下限及裕度/冲突规则

保留power_bins.csv的实际观测上下限与每日等权中心，不改变分组及daily启动档位。新增独立判定下限/上限、原始扩展范围、端点包含标志和相邻冲突调整标志。

设某档观测范围[L,U]、中心C、统一开启阈值T：单侧裕度M=max(A,B*C)，默认A=30W、B=0.05；初始判定范围[max(T,L-M),U+M]。参数--level-margin-w和--level-margin-ratio独立于100W/20%的拟合分组容差，两者均须有限非负，设为0可关闭外扩。这是可配置工程默认值，不是从噪声或置信区间估计的保证。

按档位功率顺序逐对检查初始判定区间，若低档上限>=高档下限（包括刚好接触），则以b=(低档实际观测上限+高档实际观测下限)/2作为共享分界：低档上限改为b且不含b，高档下限改为b且包含b。采用观测间隙中点而不是中心中点，确保已有每日样本保持原分组。中间档可同时调整左右两端；比较原始范围而非被前一次修改的范围，结果确定。极不对称裕度时，共享分界未必在原扩展交集中，因此属于边界“调整”，不保证只向内裁切；最终范围以判定上下限为准，原范围和调整标志完整留痕。

未冲突的区间保留两端闭合，所有下限包含；冲突处边界归高档。保留未覆盖间隙和首尾外侧未匹配空间，不用无限延伸或最近中心强制归档。classify_daily_mean辅助函数执行冻结规则：无有限均值→无有效启动均值，低于T→低于开启阈值，有范围匹配→对应档位，其他→未匹配。无开机档位不生成判定范围。

示例：日均值200、220、290、310、800、850W，默认分组为[200,290]、[310,310]、[800,850]，中心236.67/310/825W，初始判定范围[170,320]、[280,340]、[758.75,891.25]。前两档重叠，以(290+310)/2=300切分，最终[170,300)、[300,340]、[758.75,891.25]；300归档位2，500未匹配，891.25归档位3。

CSV列显式标明端点是否包含，避免将所有上限误当右开。旧表结构增加列，文件名和已有列保持。命令在原--stage all基础上可加--level-margin-w 30 --level-margin-ratio 0.05。manifest.arguments记录参数。当前daily依旧输出拟合分组标签，不自动用冻结区间重判或修改生产模型；未来数据应使用同一尺度/阈值/冻结档位，重跑全量拟合仍可能改变编号。本功能仅描述性，不构成物理档位/概率置信界或生产验收。

## 目标负荷档位构建完整设计与按档位划分数据集

### A. 分析脚本：输入、日均值与经验档位

1. `scripts/analyze_target_drift.py`默认且要求`--stage all`。同时读取同用户data/trains、data/infers，解析显式target_col（单分路或逐点求和的复合目标，任一分量缺失则目标缺失），应用branch_scale、各阶段时间过滤与逐日质量得分门禁。无数据日不参与，质量低分日剔除，完整零日是有效观测。
2. 合并两侧合格目标，有限有效同时间戳训练侧优先。同自然日只统计一次。统一开启阈值T由--on-thr或用户on_thr_w解析；auto在全量有效合格目标上估算，仅供描述性分析，不可拿此全量档位表当生产切分的外部标签。
3. 设ON_d={t:目标功率P(d,t)有限且P(d,t)>=T}，每日启动均值M_d=sum(P(d,t),t属于ON_d)/|ON_d|。未开机日标记“未开机”且不拟合数值档位。它是开机期间均值，不是启动冲击或每次启动首点均值。
4. 将M_d升序排序，从最低值开始贪心分组。当前组最小值m，新日均值x满足x-m<=max(G_abs,G_rel*m)则加入，否则新建下一组。默认G_abs=100W、G_rel=0.2。比较当前组最低值而不是相邻点，避免相邻小差链式拼成大档。每个日期等权；无最少开机点/最少组内天数保证，单日也可能独立成档。编号按功率升序，新增数据重拟合编号可能改变。

### B. 输出观测下限、上限、中心的计算

对第k档的日期集合D_k：

- 观测下限L_k=min(M_d,d属于D_k)。
- 观测上限U_k=max(M_d,d属于D_k)。
- 档位中心C_k=sum(M_d,d属于D_k)/|D_k|，每日等权，不按开机点数加权，不是(L_k+U_k)/2。

上下限是已经观测到的**日均值极值**，没有外扩裕度，不是原始功率点极值、置信区间或完整分类边界。只含一天时L=U=C。

### C. 独立判定上下限及冲突规则

保留L/U/C不变。单侧工程裕度m_k=max(A,B*C_k)，默认A=30W、B=0.05，两个参数独立于分组容差。原始判定范围为[max(T,L_k-m_k),U_k+m_k]。

对按功率排序的每对相邻档，若原始低档判定上限>=原始高档判定下限（包含接触），共享分界b=(低档观测U_k+高档观测L_(k+1))/2。最终低档上限=b且不含，高档下限=b且包含；未冲突上限包含，所有下限包含。中间档可两端调整。以观测间隙中点而非中心中点保证拟合日均值不跨原组；极不对称裕度时可能有一端向外调整，不承诺只裁切，CSV保留原始范围及调整标志。

不消除未覆盖空隙、不无限延长首末档，冻结判定函数classify_daily_mean对空隙/范围外返回“未匹配”、低于T返回“低于开启阈值”、非有限值返回“无有效启动均值”。工程裕度不是噪声置信界。daily启动档位依旧是拟合分组标签，不自动用判定区间改写。

### D. 数值算例

假设合格日开机均值为200、220、290、310、800、850W，T=10W。200W起组允许跨度100W，所以200/220/290同档，310另档；800/850同档（允许跨度160W）。

|档位|所属日均值W|观测L/U W|中心C W|单侧裕度W|原始判定范围W|最终判定范围W|
|---|---|---|---:|---:|---|---|
|档位1|200、220、290|200/290|236.6667|30|[170,320]|[170,300)|
|档位2|310|310/310|310|30|[280,340]|[300,340]|
|档位3|800、850|800/850|825|41.25|[758.75,891.25]|[758.75,891.25]|

第一二档共享分界=(290+310)/2=300W，所以300归档位2、500未匹配、891.25归档位3。档位1中心236.6667不等于观测中点245W。各档范围是每日均值范围，不意味着每个瞬时功率点也落在其中。

### E. 落盘及边界情况

分析目录power_bins.csv保存每用户一套stage=all档位、观测/判定范围、中心、天数及占比、参数和端点标志；daily.csv的target行保存合并日启动均值、启动档位、统一阈值，同日不同来源使用同一标签；组成分路行不标目标档位。无开机样本输出NO_ON_SAMPLES，不虚构数值档位。缺少一侧来源或漂移阶段失败需结合status及manifest核查，不能假设来源完整。旧daily_power_bins.csv生成已移除，历史文件不删除。

### F. 新增训练数据集策略：stratified_by_level

**与全量分析档位分开**：不读取上述含推理标签的power_bins.csv，不扫描infer数据；仅在当前生产训练候选池的日期集合上，用该池目标的每日开机均值重新构建档位。候选池沿用现有质量、时间过滤、day_gate等处理；不另行改变既有质量门禁。默认策略及已有实验配置完全不变。

启用示例（用户JSON或_default）：

```json
{
  "800080252842_4206894986488": {
    "target_col": "p1",
    "on_thr_w": 10,
    "split_strategy": "stratified_by_level",
    "split_ratios": [0.6, 0.2, 0.2],
    "power_level_split": {
      "abs_gap": 100,
      "relative_gap": 0.2,
      "margin_w": 30,
      "margin_ratio": 0.05
    }
  }
}
```

- 训练入口要求显式固定数值on_thr_w；auto明确拒绝，不用候选池标签自动调阈值。power_level_split可省略，使用与分析相同算法默认参数；不识别的选项报错。裕度只用于审计判定范围，分层依据仍为日均值拟合分组。
- 未开机单独一层，各开机档位各一层；无有效目标单独记为“无有效目标”，不能当关机，实际drop_invalid_rows阶段去除其无效样本。
- 每层按日期升序，用现有_ratio_assign按比例划分：n1=round(n*r_train)，n2=round(n*(r_train+r_val))；前n1天train，中间至n2天val，剩余test。没有随机点级打散、复制或重采样，日内不拆分。例：每档10天、比例0.6/0.2/0.2，按日依次分6/2/2；一个只有1天的稀有档不可能三集均覆盖，不能人为复制。
- 后续仍按现有语义应用显式splits include/exclude锚定、全局空集修复。新策略最终检查日内掩码是否一致且互斥，遇到部分日锚定/排除拆日会报错，要求改为整日配置。锚定优先、修复和特征无效剔除可能改变原分层比例；不承诺强制每档三集覆盖，不静默回退time。
- 在原始候选日确定切分后，各集合独立构建特征，再去除无效特征/目标行；不混入另一个集合的历史特征。滞后与窗口造成样本减少，训练不足一个window时明确失败。序列窗口仍沿用既有连续性检查；按档位分层不保证整个集合为连续日历块。
- 输出power_level_split.json（档位定义、候选池范围说明、最终各档train/val/test天数、逐日归属、风险说明）及power_level_split_days.csv；meta.json的split_decision.power_level_split同步保存。实际归属按特征无效剔除后的样本核算，无任何剩余样本日期标excluded。

**评估限制**：此策略显式使用训练候选池目标标签（其中包含待划为val/test的目标）进行分层，是目标分布覆盖评估，不是严格零标签可见的未来时间外推，也不能宣称完全无测试标签参与。不要据test表现调整档位容差/阈值；未来泛化仍应用time/连续时间外推另验。禁止加载训练+推理全量分析档位来选择或改善测试分数；生产推理接口与pooled_runtime策略本轮不改。

本轮仅AST/diff验证，新增合成回归交本机执行：`python -m pytest tests/test_splits.py tests/test_target_drift.py -q`。未执行训练/推理或真实划分。

## V3用户内部档位分层支持（新增，替代此前“不支持”结论）

V3两个入口现在支持`--inner-split-strategy stratified_by_level`：仅覆盖**当前折训练用户内部**日划分，不改变外层站点留组、内层OOF留组和留出组全test。未传新参数则仍沿用用户显式策略>pooled.split_strategy；CLI显式覆盖优先级最高，写入runtime_base/本折有效策略审计。当前11户JSON全写auto，仅改base默认不会覆盖它们，可用新选项明确切换。

### 1. 标准分组OOF入口

```powershell
python scripts/run_v3_group_oof.py --stage check --inner-split-strategy stratified_by_level
python scripts/run_v3_group_oof.py --stage loo --confirm-sites --inner-split-strategy stratified_by_level
```

注意：执行stage的允许值以`--help`为准；--confirm-sites仅在完成物理站点/共同总线/接线验证后使用，不因编号相同而盲目确认。示例不授权或表示已经启动训练。旧运行resume因代码/配置变化应拒绝或失效，使用新输出目录。

### 2. 通用训练入口

```powershell
python scripts/run_v3_pooled.py --time-filter-config configs/time_filters_v3_group11.json --base-config configs/base_v3_group_oof.yaml --stage train --loo --inner-split-strategy stratified_by_level
```

标准嵌套OOF还要求base中有明确且已确认的site_groups，可由分组入口注入；不能拿缺少确认映射的裸base命令绕过检查。也可在用户JSON设split_strategy=stratified_by_level，或取消用户显式策略后设置pooled.split_strategy。本轮不改已有实验配置和默认行为。

### 3. 统一算法与数据范围

- 单用户与V3复用`nilm/common/power_level_split.py`的日标签构建及`nilm/analysis/power_levels.py`的分组/中心/判定边界。单用户兼容原helper导入名，不复制一份将来可能漂移的档位算法。
- 每用户独立拟合，V3训练用户配额[1-val_ratio,val_ratio,0]，默认0.8/0.2/0，未开机单独层；各层日期升序比例分配，沿用_ratio_assign取整。同输入同比例基础日归属应与单用户initial_split一致。
- 仅本折训练用户进入档位拟合，内层每次重新适配其训练用户；内外留出组仍全test，不用其目标构建分层。不得读取data/infers或全量分析power_bins.csv。候选日仍沿用V3质量/时间过滤及原有效特征候选池，不借本次改动统一所有auto/质量算法。
- 目标日均值使用本用户质量过滤后的物理目标序列，并限制在候选日期内；允许完整候选日功率参与日均值，避免滞后NaN删除首几点改变标签。不是跨用户合并档位。
- 必须固定数值on_thr_w；LOO原有全用户固定阈值检查保持，新分层另检查当前训练用户的配置，不接受已由auto解析成数字的伪固定阈值。
- 参数可配置在用户power_level_split（覆盖同名base参数），或pooled.power_level_split：abs_gap=100、relative_gap=0.2、margin_w=30、margin_ratio=0.05。裕度只记录判定范围，不改变拟合日标签。未知选项/非法参数报错。

### 4. 特征、验证子集及样本不足

档位标签/日归属确定后，仅对采用新策略的本折训练用户，按train/val分别重建总线特征并归一化，不混入另一个split历史特征；不修改共享pre对象或影响其他折，留出组原预处理不变。重建后与原候选索引求交，不恢复原先被剔除的数据。cap仍遵循既有用户总线归一化/训练户回退规则，不宣称所有输入侧尺度都只在train日期估计。

全局train为空或新策略导致val为空明确失败，不静默改成time；稀有档可以只在train或val出现，不复制日期保证覆盖。各split仍按时间连续性构造窗口。V3后续val的model-stop/calibration/policy-score三段分工、信号训练坏总线用户排除及内层OOF冻结策略保持不变。

V3本次不引入单用户显式splits锚定/空集修复，也不移植单用户auto净水逻辑；统一范围是档位语义、日标签和给定配额的基础分层，不宣称两条链路候选日期、特征有效点和所有策略完全一致。

### 5. 审计、缓存及评估边界

每个外层/内层实际拟合目录新增power_level_split.json及power_level_split_days.csv，记录用户档位/参数/判定范围、候选日标签/分配、特征重建后每日有效点、各档原始及有效train/val天数、隔离模式和稀有层风险；light-inner与普通meta.json均保存power_level_split。validation_day_partitions仍记录验证三段日期；最终训练还需结合excluded_signal_users等既有字段核查信号训练可用性，不能把所有特征有效点都称为最终信号训练点。

共享档位源码已纳入V3 fold cache指纹及标准实验环境源码清单，避免共享模块更新后复用旧结果。档位分层是候选池目标标签知情划分，不是严格未来时间外推或完全不接触待验证标签；禁止按外层test结果调整档位容差或阈值。外层/内层站点隔离不变，状态与功率验收不放宽。

验证建议：`python -m pytest tests/test_v3_power_level_splits.py tests/test_splits.py tests/test_target_drift.py -q`。本轮仅AST/diff静态验证，未执行pytest、真实数据划分或任何V3训练/推理。

## 单用户/批量训练六项参数逐项优先级（更新）

两个入口auto_run_steps2to5.py、run_batch_users.py统一规则：

**显式CLI值 > 当前用户配置 > 配置_default > 原有入口/硬编码默认。**

|命令行选项|JSON字段|
|---|---|
|--on-thr|on_thr_w|
|--decision-thr|decision_thr_w|
|--min-on|post_min_on|
|--fill-off|post_fill_short_off|
|--pbus-mode|pbus_mode|
|--split-strategy|split_strategy|

六项独立判断是否传入，不要求同时传全。显式auto表示本次启用自动解析，不回退使用配置里的旧固定值；min-on/fill-off显式0是有效覆盖，不因真假值判断丢失。未传某项就保留该用户配置的该项（含_default继承），不因其他项传了auto而整组重置。

已有用户CLI差异仍使用本次overlay，不默认改写原JSON；值一致可直接沿用原文件。先合并CLI再校验配置，允许本次用合法CLI覆盖旧非法同字段。新用户但配置_default已有这六项时优先继承；没有对应配置值才采用历史新用户auto默认。不存在配置文件的行为不新增自动创建或静默空配置，仍沿用原有文件读取/错误路径。

批量显式值逐户透传，未传项由每户自己的配置决定，不沿用前一户解析结果。--save-config/--force仍保持既有保存最终解析数值与备份规则，CLI传auto不表示最终保存一定是字符串auto；参数优先级不等于联合验收或校准置信保证。档位分层仍要求最终生效on_thr_w为固定正数，不能因优先级改变绕过该限制。

例如配置on_thr_w=50、post_min_on=2、pbus_mode=raw，而命令仅传--on-thr 10 --fill-off 0，则本次on=10、fill_off=0，min_on仍2、pbus仍raw，其他未传项也不变。单用户与批量同理；若要重新训练而非复用旧_DONE，仍需按原机制使用--force。

## 档位分层支持 auto 开启阈值：独立训练日校准、一次冻结

现在单用户和批量入口可同时使用 `--on-thr auto --split-strategy stratified_by_level`。
本节替代上节“档位分层不能使用auto”的限制，数值阈值及其他划分策略行为不变。

- 校准数据默认采用训练日期，而不是全候选池、infer或最终val/test。
- 有 `splits.train.include` 时，采用这些训练锚定日期；应用train.exclude，并剔除显式val/test.include日期（评估日期保护优先）。要求整日，日内拆分报错。
- 没有显式训练日期时，为打破“阈值决定档位、档位决定训练集”的循环：在当前训练时间范围、既有过滤后、目标分路日质量得分达标的日期中，按时间升序取 `floor(有效日期数 * split_ratios[0])` 个可用日期作为预留训练校准日期。这个选择不使用功率振幅标签，不是最终分层后再倒推校准日期。
- 只在这些日期估计一次阈值；至少96个有限采样点，且估计器confidence必须high。低置信/回退、无训练日期均停止，要求扩展日期或显式固定数值，不静默固化10W回退。
- 初步质量/清洗准备使用10W临时参考，不执行全池自动定阈；临时值不是最终真值，也不用于档位划分。质量过滤后校准，最终冻结值更新开机分析和下游标签；不会执行其他策略的自动重校准。
- 采用冻结阈值构建日开机均值档位、分层；校准日期最终强制归train，从val/test移除。移除后val/test为空则停止，不重选校准日期、不通过空集修复把校准数据移入评估。
- **训练日期保护优先于划分比例和每档覆盖**。预留训练日期之外，原档位算法仍可能分配其他train日期，因此实际训练比例可能高于split_ratios[0]；如需更强的全池档位分层自由度，可显式配置较小但有代表性的splits.train.include校准训练日期。不要把整个候选范围都配置为splits.train.include，否则可能没有评估日期。
- 保持各split独立特征构建，窗口不跨日期缺口。该设计仅保证校准数据不进val/test，不将目标标签参与的档位分层宣称为严格未来时间外推。

成功后 `on_thr_calibration.json` 及 `meta.json.on_thr_w_decision` 记录最终阈值、校准日期、日期来源、有限样本数、置信度及frozen标记。保存配置仍遵守原 `--save-config --force` 行为。显式CLI auto覆盖配置数值，未传沿用配置。

配置示例（仍使用原有splits字段，不新增必填选项）：

```json
{"splits": {"train": {"include": [["2026-01-01", "2026-01-05"]]}}}
```

这些日期需确有目标分路数据且当日质量达标；若仅包含单一功率簇导致低置信，需补充有真实开关工况的训练日期或人工定阈，而不是根据测试F1调整阈值。

## 校准拒绝与训练失败传播修复

- `on_thr_calibration.json`：仅通过有效性/高置信检查后才`frozen=true,status=accepted`；拒绝时`frozen=false,status=rejected`，保留候选值、校准日期、置信度与拒绝原因。无可用日期/样本不足也按校准业务拒绝处理。
- 新状态`CALIBRATION_REJECTED`，不再混入未分类内部错误；未放宽低置信保护，也未新增自动接受低置信的开关。每次`--on-thr auto --force`仍重新估计，不需要删除冻结字段。
- 子批次有失败或空批次返回非零；外层立即退出，不窗口检查、不同步阈值、不保存本次解析配置、不打印成功。
- `--force`/`--no-resume`必须有本次新增_DONE且meta.json存在，不允许把历史_DONE当本次成功。正常续跑仍允许复用既有完成产物；窗口检查使用选定训练目录。
- 已有用户CLI仍用overlay；新用户初始化配置沿用原规则，不等同于训练成功后的参数固化。

## 新增总线基线诊断（训练与推理）

每次运行输出`bus_baselines/`：

|文件|内容|
|---|---|
|daily.csv|合格总线日的点数、日电量、目标数据可用性及确认全关标记|
|comparisons.csv|每个合格日两种基线的曲线/电量关系及缺失原因|
|curves.csv|15分钟当日总线、基线、带符号变化与目标曲线，中文表头|
|latest_off_bus.csv|本次范围内最新确认目标全关日总线曲线；日期见summary.json|
|summary.json|统计口径、最近全关日、两类基线的跨日总量相关系数|
|report.html|中文对比表及逐日变化/目标曲线，无外部依赖|

1. 总线仅使用当日总线质量得分≥阈值的日期。目标曲线/关系仅使用有目标分路且分路当日质量得分达标的数据。总线合格而目标缺失时，仍报告总线变化，不伪造目标或全关状态。
2. 常规基线必须是**日历前一天**，前一天缺失或不合格则标不可用，不回退上一合格日。
3. 第二基线必须是**严格早于当前日**的最近确认目标全关日。先对比再更新，不能当天与自身比较。确认全关需目标96个15分钟点均有限且均<已接受on_thr_w，且当日总线和分路均质量达标；不足整日不认定全关。
4. 差曲线=当日总线-基线，保留负值。按同一时刻对齐、不补零、不插值；计算与当日目标的Pearson相关、MAE、RMSE。常量曲线/不足3个共同点时相关系数为空，不伪造0或1。
5. “总量”采用日电量kWh：sum(W)×0.25/1000，统一PT/CT后的总线W与已换算的目标W。总线当日/基线日电量、带符号变化独立报告；整日缺点则日电量留空。共同点电量单独标注，绝不将残缺日外推为完整日电量。
6. 在完整总线变化与目标日能量同时可用的日期上，计算跨日总量相关系数；逐日同时保留变化电量减目标电量的共同点残差。其他负荷、天气与生产变化会影响差曲线，相关不代表目标负荷的因果贡献，设备“全关”也不代表分路功率严格为零。
7. 作用域为本次train/infer时间过滤范围；最近全关曲线随日期顺序在内存更新并落盘，**不跨运行自动加载**，不把infer未来数据用于train。推理即使无分路文件也可生成总线前日比较，但无法识别全关日。
8. 自动阈值未接受时，先产出不含全关识别的总线诊断（前日曲线及目标关系可用），便于诊断789类失败；成功确定最终阈值后覆盖生成完整诊断。临时10W不参与全关基线识别。报告不参与模型训练、阈值选择、质量放行或配置保存。

## 总线分析V2：训练侧全部CSV、上一合格日、统一kW（替代上一节相关口径）

本节以最新需求为准，替代旧“日历前一天 / 训练范围内 / W输出”说明。

### 分析范围与资格

- 训练侧分析使用训练侧CSV清洗、15分钟重采样后的**全部总线日期**，不应用`train.include/exclude`，不按train/val/test划分裁剪，不受训练时目标分路与总线交集或训练池净化裁剪影响。
- 只为总线日质量得分达标的日期生成comparisons/curves/daily记录。不合格日期直接过滤；即便存在分路数据也不产生对应总线记录。
- 合格总线日若目标分路缺失或目标日质量不达标，保留该总线日，但目标值、占比与关系指标留空，不参与全关日识别。这不改变“目标关系仅使用有分路且分路日达标数据”的规则。
- 推理侧沿用自身infer时间范围，不把推理侧数据并入训练侧全CSV分析。

### 两类严格历史基线

1. 常规基线：上一**总线质量达标日**，允许跨过日历缺口和不合格日期；不再限定日历前一天。
2. 全关基线：此前最近确认目标全关且总线达标日。目标需96个有效15分钟点、目标质量达标且全低于生效阈值；先比较，再更新全关记录，不能与当日自身比较。不跨运行读取旧基线。
3. 无对应基线则对应日期、基线值、对比计数和差值留空，不中断；比值分母为零也留空，不输出inf。负变化与大于1的占比原样保留，不裁剪。

### 三个CSV的精确列契约

- `comparisons.csv`：日期、基线日期、状态、共同点数、总线对比有效点数、当日总线日电量_kWh、基线总线日电量_kWh、最近全关日总线日电量_kWh、分路目标负荷总电量_kWh、分路目标负荷占比、总线日变化电量_kWh、总线开关日变化电量_kWh。
  - 每个合格总线日两行，状态固定“常规基线 / 全关基线”；基线日期和基线总线日电量指该行状态对应的基线。
  - 两种变化电量分别固定表示当日减上一合格日、当日减最近全关日，不因行状态改变定义；两行可重复展示这两个结果。
  - 共同点数为该行基线差曲线与目标均有效的点数；总线对比有效点数为当日与该行基线总线均有效的点数。
- `curves.csv`：日期、时刻、当日总线_KW、基线总线_KW、关机日总线_KW、总线变化_KW、开关日变化_KW、目标负荷_KW、目标负荷占比。
  - 每个合格日96行，同一行并排两类基线，不再每种基线重复一组曲线行。
- `daily.csv`：日期、总线有效点数、目标有效点数、目标是否确认全关、总线日电量_kWh、目标日电量_kWh。

### 单位、关系分析与缺点

- 分路CSV目标功率已为kW（默认branch_scale=1），诊断不再对其除以1000。若用户显式配置branch_scale，仍尊重现有加载换算，只换算一次。
- 原始总线经过既有PT/CT及W→kW处理后直接用于诊断，不再乘1000。曲线统一kW；日电量为96点`sum(kW)*0.25`。
- 开启阈值继续与调用链目标原生数值采用同一单位比较，不增加分析专属的1000倍阈值转换；本次不改训练定阈/标签算法与历史字段名称。
- 占比为目标/当日总线，输出小数而非百分号字符串。日占比使用各自完整日电量；点占比使用同一时刻有效功率。
- 缺点不补零，缺点日不外推整日电量，对应完整日电量留空。共同点曲线关系仍可计算。
- 为保持指定CSV列不增加字段，曲线Pearson/MAE/RMSE及共同点电量移至`relationships.csv`，跨日总量相关性保留在`summary.json`，`report.html`同时呈现两类关系和逐日曲线。
- 自动开启阈值未接受时，全部合格总线日期的常规诊断仍可产出，但不确认全关日；最终阈值接受后重新生成全关基线。仅诊断，不参与训练划分或阈值选择。

## 总线诊断V3：comparisons按日去重、最近全关日期、目标缺点前填

本节替代V2关于comparisons每日两行的说明：

- `comparisons.csv`每个合格总线日仅一行，不再输出`状态`列。
- 在`基线日期`之后新增`最近全关日期`，记录严格早于该日的最近确认目标全关日期；尚无记录则留空。`基线日期`和`基线总线日电量_kWh`始终对应上一合格总线日。
- 最近全关日电量、总线开关日变化电量等列仍保留，常规与全关两类数值并排，不重复输出全关基线行。
- `共同点数`/`总线对比有效点数`对应常规基线。双基线独立曲线关系仍在`relationships.csv`中以状态区分，不因主表去重丢失关系分析；summary直接从去重后的日期计算两类能量相关。
- 目标分路在既有日质量判定通过后，**按当日15分钟顺序ffill**。已知值不变；日初没有前值的缺口、整日缺失、目标质量不达标日不填，不跨日沿用旧值，不使用后值倒填。总线不填充。
- 填充只作用于诊断副本：curves目标、占比、diagnostic日电量/点数及关系分析一致使用填充后数据；不修改训练标签、原始CSV或质量分数。
- 为避免凭填充数据虚构全关基线，全关确认仍检查原始传入诊断的目标曲线96点完整。summary记录`目标填充点数`和填充规则。填充后仍缺点时整日电量继续留空。

comparisons完整列顺序：日期、基线日期、最近全关日期、共同点数、总线对比有效点数、当日总线日电量_kWh、基线总线日电量_kWh、最近全关日总线日电量_kWh、分路目标负荷总电量_kWh、分路目标负荷占比、总线日变化电量_kWh、总线开关日变化电量_kWh。

## 总线诊断V4：总线缺点也按前值填充

替代V3“总线不填充”的说明：总线在日质量判定通过后，对当日15分钟曲线执行ffill，内部连续缺点使用前一个有效值。日初无前值不填、不跨日、不补整日缺失或质量不达标日；不存在的常规/全关基线继续留空。

填充在诊断曲线层完成，再一致重算comparisons的当日/基线/最近全关日电量、日变化/开关日变化及目标占比，curves、daily、relationships、HTML和最新全关基线曲线保持同一口径。不对CSV汇总列直接ffill，避免日电量与曲线不一致。剩余日初缺口导致整日不完整时，完整日电量仍留空。

summary.json新增`总线填充点数`和填充规则；daily的总线有效点数为诊断填充后点数。质量得分仍使用填充前数据，训练与原始CSV不变。目标缺点填充及全关目标判定规则不变。

## 总线诊断V5：节假日不更新全关基线、日初缺口后填

本节替代V4关于日初缺口不填的规则。

### 中国大陆官方节假日保护

- 使用新增核心依赖`chinese-calendar>=1.12.1,<2`，按中国大陆官方放假/调休日期识别，不是简单周末判断；请在运行环境执行`python -m pip install -r requirements.txt`。
- 仅“官方放假且有节假日名称”的日期被排除出全关基线更新。普通周末仍可更新；调休工作日不因关联节日名称而被误判为假日。
- 节假日仍照常分析，daily的目标是否确认全关仍如实记录，常规上一合格日仍更新；只是节假日全关时不替换最近全关日期和对应曲线，后续继续使用更早的非节假日全关基线。
- 若此前无非节假日全关记录，全关日期/基线继续留空，不用节假日兜底。不跨运行加载。
- 日历库不覆盖的年份无法可靠判断，保守跳过该日的全关基线更新，不中断常规分析；summary.json的`跳过更新全关基线日期`记录日期、原因（节假日/日历未覆盖）及日历说明。请按需升级日历库。

### 合格日内缺口填充

- 总线和质量达标的目标分路，均先`ffill()`：内部缺口优先使用前一个有效值；再`bfill()`：仅剩余的日初缺口使用当天第一个后续有效值。
- 不跨日、不填整日缺失、不以填充提高质量分数或救活不达标日；无有效基线仍留空。
- 只改变诊断副本，comparisons/curves/daily/relationships/HTML及基线保存使用一致的填充数据。使用后续值仅用于离线诊断，不进入模型特征、训练标签或自动定阈。
- 目标全关确认仍使用填充前完整96点，不因补齐目标数据而虚构全关日。summary中的填充点数同时计入前填与日初后填点数。

## 批量总表decision+runs补齐整体功率回归指标

修复`batch_metrics.csv`链口径行五项回归指标为空的问题，适用于stratified_by_level及其他划分，不改变训练/选模或推理功率：

1. 分类指标仍累计TP/FP/FN/TN后重算F1/Precision/Recall/Accuracy，绝不平均每日F1。
2. 功率回归优先匹配**当前运行目录、相同模型、相同split**的`metrics_by_split.csv`（历史回退`metrics.json`；infer为`offline_metrics.json`），复制有限的mae/rmse/r2/sae/mape。同一份功率不因decision阈值及游程改变，不能把状态置零当功率参与回归。
3. 若原始日级和链日级均提供日期/点数信息，必须一致才复用；信息不全时仅在无excluded_days的现有同模型同split产物契约下复用。有排除日期而无法验证或检测到范围冲突时转逐点回退，不强行拼接。
4. 源整体指标缺失、非有限或口径不符时，从本次`predictions/train_predictions.csv`或`inference_result.csv`流式计算缺项；限定模型/split、排除excluded_days、无标签/非有限功率/状态行，并核对有效样本混淆计数以及可用的链日级日期点数。匹配失败保持空白，在batch_status.csv.report_warning记录，不写0、不搜索历史运行。
5. 整段公式与现有注册表一致：MAE、RMSE、R2（近零方差记0）、SAE=abs(sum(pred)-sum(target))/(abs(sum(target))+1e-9)、MAPE=mean(abs(error)/(abs(target)+.001))。不对每日回归指标简单平均，特别是SAE/R2/RMSE。
6. 新增`regression_source`为回归指标来源（相对本运行目录，多来源以分号分隔）；原`source`继续标识分类计数来源；`regression_scope=raw_power_no_state_gating`说明回归使用原功率，未经状态门控。逐点CSV存在导出舍入，回退数值可能与内存整体指标略有差异。

只修改报告层，新批次自动生效；历史batch_metrics.csv不会自动改写，也不需要为此重训模型，已有完整单次产物可以重新调用write_batch_report生成报告。

## 显式指定多个用户训练/推理

批量入口新增 `--user-keys KEY1 KEY2 ...`，与旧 `--user-key KEY` 互斥。多项用空格分隔，重复键去重，格式须为数字设备ID_数字用户ID。未传两种选项时，仍按原规则扫描/配置选择用户。

```powershell
# 仅训练这两户
python scripts/run_batch_users.py --time-filter-config configs/time_filters-single.json --user-keys 800080270753_4206666832809 800080270789_4206680982373 --stage train --force

# 仅推理这两户（需各自已有可用训练模型）
python scripts/run_batch_users.py --time-filter-config configs/time_filters-single.json --user-keys 800080270753_4206666832809 800080270789_4206680982373 --stage infer --force

# 每户训练+推理，携带参数覆盖/配置保存
python scripts/run_batch_users.py --time-filter-config configs/time_filters-single.json --user-keys 800080270753_4206666832809 800080270789_4206680982373 --stage all --on-thr auto --decision-thr auto --min-on auto --fill-off auto --pbus-mode auto --split-strategy stratified_by_level --save-config --force
```

- 仅处理显式所选用户，不把其他配置用户或数据目录用户带入任务。
- `--stage train/infer/all`、六项参数逐项覆盖、`--force`、`--no-resume`、失败隔离及最终批量汇总均沿用原规则；并非并行训练开关。
- 使用 `--config-users-only` 时，全部所选用户都必须在配置中；不符合则拒绝，而不是悄悄丢弃。
- 直接批量执行中，所选某户缺对应train/infer目录时，为该户该阶段记录DATA_MISSING_BUS，不因其他用户成功而漏报；其他用户照常执行，批次返回失败码。参数化编排仍使用既有逐户失败与汇总机制。
- 原单用户 `--user-key` 命令及未指定用户时的扫描方式不变。单用户一键入口auto_run_steps2to5.py保持单用户；多个用户使用run_batch_users.py。

## batch_metrics链口径回归改为最终状态硬门控（最新口径）

本节替代此前“decision+runs继承raw整体回归”的规则。只修改批量报告计算，不改模型训练、选模、原始预测文件或部署功率。

- `batch_metrics.csv`中`metric_scope=decision+runs`使用：`gated_pred = pred if final_pred_state == 1 else 0`。真实target保持原值，漏报真实开态必须保留回归误差。最终开态保留原预测值，不额外截断或放大。
- 训练取同模型`pred_<model>`/`pred_state_<model>`，推理取`pred`/`pred_state`。直接使用已导出的最终阈值+游程处理状态，不重新判态/平滑，不使用真实状态来门控。
- 按同模型同split全部有效点重算mae/rmse/r2/sae/mape，不复制raw整体或每日回归值、不平均每日指标。保留既有公式、EPS、零方差R2及MAPE近零分母规则。
- 只读取本次运行目录，排除excluded_days/无效标签/非有限功率/缺失或非0/1最终状态；与原分类链混淆计数及可用的日期点数核对。样本不完整/不一致时五项回归留空，batch_status.report_warning写明原因，不能回退未门控指标。
- `regression_scope=final_state_hard_gated_power`，`regression_source`指向逐点预测CSV；分类source和分类计数/F1等不变。预测CSV舍入精度可能影响重算，来源已明确。
- `raw_on_thr`整体指标仍为未门控原功率。本次需求仅针对batch_metrics整体表：`batch_daily_metrics.csv`仍透传原日级产物，新增/明确`regression_scope=raw_power_no_state_gating`，不要将其回归值当成门控后的日级指标。

已有模型不必重训；可用原完整预测产物重新生成批量报告。历史预测若不含最终状态或功率则无法可靠重算门控指标。
