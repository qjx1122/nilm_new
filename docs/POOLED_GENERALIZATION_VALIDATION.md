# Pooled 通用模型 AUTO 验证：实现说明与本机运行步骤

## 范围与约束

这轮实现只改变 pooled 通用训练/验证链路，不运行或要求 Agent 运行真实用户数据。真实 LOUO、最终模型拟合和独立审计均由用户本机执行。

新增行为：

1. **每个 LOUO fold 的 pooled `pbus_mode=auto`**：为避免每折额外拟合 raw/scaled 两个候选模型，`auto` 现在是兼容别名，不再做候选训练或验证集选模，而是直接使用 `pooled.pbus_mode_auto_fallback`（仅允许 `raw`/`scaled`，默认 `raw`）。`meta.json` 会记录 `candidate_training=false`、请求模式、实际 fallback 及选定模式。需要 scaled 时可将 fallback 设为 `scaled`，或显式指定 `pbus_mode: scaled`。该选择减少训练耗时，但不再代表逐折验证集自动比较结果。
2. **`split_strategy=auto`**：用户级显式配置值会传入 pooled 的内层划分器。若用户没有显式配置该项，pooled 使用 `base_universal.yaml` 的 `pooled.split_strategy`，不会让 resolver 注入的单用户硬编码默认值覆盖它。对每个训练用户，使用 quality-aware 连续日期块切分器在 80/20 train/val 间选择；held-out 用户仍由 LOUO 外层整户指定为 test，不参与 auto 切分。提供有效样本覆盖率、日质量表与开关状态供 auto 选择。
3. **共享后处理参数**：训练用户的验证日期按时间分为模型早停、用户级校准、策略评分三段。每户阈值只从校准日期估计；median/mean/q25/q75 聚合策略在独立策略评分日期上比较。验证天数不足时固定回退 median，不在同一批校准日期上挑策略。留出用户测试标签不参与校准或选择。推理时若模型 meta 有 pooled 校准结果，则优先继承它，而不采用新用户 JSON 中的单户决策/游程值。
4. **审计产物**：fold `meta.json` 写入 pbus 请求/选择/fallback、`candidate_training=false`、逐户 split 策略与实际逐日 split 归属、阈值校准/策略评分日期、训练配置快照与摘要、每户训练样本数。另输出 `metrics_postprocessed_by_user.csv`、`metrics_postprocessed_by_split.csv`；LOUO 根目录也会输出 `louo_postprocessed_summary.csv/json`，与原始 `louo_summary.csv/json` 分口径汇总。带真值的 pooled infer 另生成 `offline_postprocessed_metrics.json`。

### 重要口径

- `on_thr_w` 仍逐用户定义真值开机状态，并用于原有回归预测的 F1；需要保证目标、阈值和 scaler 全为相同 kW 口径。
- AUTO 后处理采用按时间分开的“用户级校准日期 / 策略评分日期”；LOUO held-user 的 postprocessed test 指标才是外层最终评估。若验证日太少，策略评分会退回 median，并在 meta 标记。
- `pbus_mode=scaled` 是在 cap 归一化后的 pbus 列基础上再由训练样本 scaler 标准化；raw 保持原 pooled cap 归一化值，不代表未做任何变换。
- 由于 `target_col` 包含单路及合计列，虽然配置声明共同语义，正式解释前仍需核对现场测量边界确实可比。代码测试不证明物理标签语义成立。

## 本地验证步骤

### A. 准备配置与数据

1. 将用户提供的新 JSON 保存为单独文件，例如 `configs/time_filters_generalization.json`，先不要覆盖其他用户配置。
2. 确认训练数据根目录包含这些用户的训练 CSV，位置符合 `scripts/run_pooled.py` 的约定：`data/trains/<user_key>/`。
3. 核对实际点位/台账确认目标均为 kW；输入 JSON 未写 `branch_scale`，因此会走配置默认值。不要只因 JSON 声明 `target_semantic=CAC_P` 就推断 `p1`、`p2`、`p1+p2` 物理范围相同。
4. 此配置含 9 个候选训练用户：
   - `800080252842_4206894986488`
   - `800080252844_4206894986488`
   - `800080270708_4206602981958`
   - `800080270721_4206626113953`
   - `800080270750_4206668913762`
   - `800080270815_4206668913762`
   - `800080270818_4200008006073`
   - `800080270836_4206692360301`
   - `800080270856_4206810972139`

> 上面实际只有 **9 个**逐户用户条目（请以 JSON 解析结果为准）；将它们全作为开发池时，外层 LOUO 会产生 9 折。`_default` 不是用户。若要独立审计，再准备一个不在这 9 户中的真实用户。

### B. 合成数据实现测试（不触碰真实数据）

在仓库根目录执行：

```bash
PYTHONPATH=. pytest -q tests/test_pooled.py
PYTHONPATH=. pytest -q tests/test_pooled.py tests/test_auto_thresholds.py
```

预期：两条命令均通过。新测试会用合成 2 用户数据覆盖 `split_strategy=auto`、混合用户 raw/scaled 配置触发 pooled 全局 AUTO、val-only 后处理校准、LOUO held user 不进入校准用户清单，以及 pooled infer 的推理链路。

若本机 `pytest` 不存在，先在项目虚拟环境安装基础测试依赖（`pytest numpy pandas pyyaml scikit-learn tabulate`）。上述 pytest 用例不启动七户真实训练；测试中的 pooled smoke 使用临时合成 CSV 和 Ridge。

### C. 本机运行 LOUO（真实数据；由用户执行）

在 Windows PowerShell 可将用户清单作为数组传入；以下命令假设文件已保存到 `configs/time_filters_generalization.json`，真实数据在 `data`：

```powershell
$users = @(
  '800080252842_4206894986488',
  '800080252844_4206894986488',
  '800080270708_4206602981958',
  '800080270721_4206626113953',
  '800080270750_4206668913762',
  '800080270815_4206668913762',
  '800080270818_4200008006073',
  '800080270836_4206692360301',
  '800080270856_4206810972139'
)
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters_generalization.json `
  --base-config configs/base_universal.yaml `
  --data-root data `
  --output-root outputs/pooled_auto_louo `
  --target-col p1 `
  --stage train `
  --users $users `
  --loo
```

`--target-col p1` 在此作为任务级回退键；逐用户目标仍由 JSON 的 `target_col` 指定。使用独立 output root，避免覆盖旧产物。请保存完整 stdout/stderr 日志和实际命令。

### D. 逐折验收

对每个 `loo_hold_<user>` 检查：

1. `_DONE` 存在；`meta.json` 的 `test_users` 仅含该 held 用户，`train_users` 不含该用户。
2. `split_strategy_effective_by_train_user` 对训练户均为预期的 `auto`；`test_users` 仍整户 test。
3. `pbus_mode_requested` 为 `auto` 时，`candidate_training` 必须为 false，`pbus_mode_selected` 应等于配置的 `pbus_mode_auto_fallback`；不能再有 raw/scaled 候选模型拟合记录。
4. `postprocess_validation_calibration_by_model.<model>.calibrated_users` 必须是 `train_users` 子集，不含 held 用户；`selection_split` 应为 `separate_training_validation_day_blocks`，并检查校准日期与策略评分日期不重叠。
5. 同时查看 `metrics_by_user.csv`（原始预测评估）和 `metrics_postprocessed_by_user.csv`（后处理状态评估），重点查看 held 用户 `split=test` 行；不要用 val 分数作为最终泛化成绩。
6. 查看 `metrics_postprocessed_by_split.csv` 和 `louo_summary.csv/json`，检查每折是否完成、模型是否异常退化、阈值/参数有无异常跳变。摘要里的旧 F1/R² 与后处理后状态指标是不同口径，应分别报告。

### E. 最终拟合与独立用户审计

只有在 LOUO 结果检查通过、物理目标定义通过后，才用开发池全体用户做非 LOO 最终拟合，输出到另一个目录：

```powershell
python scripts/run_pooled.py `
  --time-filter-config configs/time_filters_generalization.json `
  --base-config configs/base_universal.yaml `
  --data-root data `
  --output-root outputs/pooled_final `
  --target-col p1 `
  --stage train `
  --users $users
```

检查最终训练根 `meta.json` 中的全开发池 pbus 与 postprocess 校准记录，并确认 `infer_model` 锁定为 `transformer`。随后只对独立审计户运行 `--stage infer --user-key <audit_user> --universal-dir <final_train_dir>`。审计户不得出现在开发池、参数选择或阈值校准中。若审计后改参，该户转为开发数据，必须另换未触碰用户。

## 故障排查：`pooled split_strategy 仅支持 auto/stratified_by_state/time: stratified_day`

若 `time_filters.json` 某户省略 `split_strategy`，`resolve_user_config` 会补上单用户硬编码默认值 `stratified_day`。此前 pooled 代码误把该默认值当成用户显式配置，传给只接受 `auto`、`stratified_by_state`、`time` 的 pooled 切分器而报错。修复后：**只有 time_filters 用户层/`_default` 等配置明确提供的 split strategy 才覆盖 pooled 策略；resolver 标记为 `default(硬编码)` 的值忽略，回退 `base_universal.yaml: pooled.split_strategy`**。因此缺省用户会使用 pooled 默认策略，显式 `auto` 用户仍走 AUTO 切分。

## 回传给 Agent 的验证包

请回传：LOUO 输出目录（或至少汇总与每折 meta/指标 CSV）、最终训练 meta、独立审计结果、实际配置文件、命令和日志。不要只给截图或单一宏平均数；我会核验 held-user 排除、逐折选择记录、物理参数口径及指标一致性。
