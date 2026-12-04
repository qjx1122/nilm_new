# 通用模型判决策略与消融说明

本方案针对跨用户阈值和状态误报/漏报，不对特定用户硬编码。每折每模型仍只拟合一次；校准和策略选择复用该模型的预测，不做内层伪 LOO 拟合。

## 口径

- `on_thr_w` 用于定义目标状态真值；功率回归路径使用单独的 `decision_thr_w`，状态头路径使用概率阈值。两类阈值不可互换。
- 每个模型在训练用户验证日的策略评分块比较功率路径与状态头路径。只有至少两个用户在评分块同时含开关两类，状态头宏 F1 至少提高 0.01 且最差用户 F1 不比功率路径下降超过 0.05，才选择状态头；否则选功率路径。无独立评分块也选功率路径。老模型没有该字段时继续遵循旧版状态头优先行为。
- 功率路径在独立策略评分日比较原绝对阈值基线与 `on_thr_w × ratio` 相对阈值及整数后处理网格。若选择状态概率软融合，比较时使用融合后的部署功率，避免使用融合前的阈值评估结果。相对策略要求至少两个开关两类均有的训练用户、宏 F1 较绝对基线提升 0.01、最差用户 F1 下降不超过 0.05。验证不足时保留绝对基线，不根据留出用户标签改变选择。
- `on_thr_w` 只是相对搜索锚点，不是强制预测阈值。状态头概率阈值不使用功率锚点。后处理按连续 15 分钟块执行，缺口两侧不拼接游程。
- 这些护栏及候选网格是可复验的实验选择，并非保证泛化。绝对候选、相对候选、状态路径和融合均使用同一个训练用户策略评分块，仍可能选择过拟合；须用未参与任何调参的完整外层 LOO 验收。

## 配置与消融

`configs/base_universal.yaml` 中：

```yaml
pooled:
  relative_threshold_enabled: true
  relative_threshold_ratios: [0.5, 0.8, 1.0, 1.5, 2.0]
  state_path_selection_enabled: true
  ridge_user_balanced: false
  transformer_regression_state_balance_power: 0.0
  transformer_regression_on_weight: 1.0
  transformer_regression_off_weight: 1.0
```

`relative_threshold_enabled: false` 禁用相对候选。`state_path_selection_enabled: false` 恢复 Transformer 有状态头时优先使用状态头。可分开关闭以观察差异。后处理断口修正始终生效，因此两项都关闭也不代表旧版逐位复现。

可选单变量训练消融：

1. Ridge 可设 `pooled.ridge_user_balanced: true`；`models` 中 Ridge 的 `off_weight` 可尝试大于 1。通用训练的关态权重由各用户物理状态标签决定，不将归一化目标与物理 `off_thr_w` 直接比较。默认仍不增加这两种权重。
2. Transformer 可设 `pooled.transformer_regression_state_balance_power` 为 0 到 1 之间的值，或者试验 `transformer_regression_on_weight`、`transformer_regression_off_weight`（均须大于 0）。这些参数仅当模型启用 `user_balanced` 时生效；按训练用户配置的物理开关标签计算权重，并保持每位训练用户的回归权重总量不变。默认 0 / 1 / 1 保持原行为，状态头的 `state_balance_power` 独立。可单独比较开态加权对低估和关态加权对虚报的影响，绝不对留出用户结果进行定参。
3. 每次只改一个参数并重新进行七户 LOO，与额外第八户单独对比，不得以留出用户结果反向选择单户参数。核对状态 F1、Precision、Recall、FP/FN，同时检查功率 MAE、SAE 和最差户回退。

## 可追溯产物

- `louo_summary.csv`：功率原始评估；`louo_postprocessed_summary.csv`：功率路径后处理，功率为实际融合后的功率。
- `louo_state_head_summary.csv` / `louo_state_head_postprocessed_summary.csv`：状态头原始/后处理；仅对有状态头模型有行。
- `louo_deployed_state_summary.csv` 与折内 `metrics_deployed_state_by_user.csv`：该模型实际选用的状态路径、有效阈值和每户指标。
- 折内 `meta.json` 的 `postprocess_validation_calibration_by_model` 记录功率阈值模式、相对系数、候选验证结果；`state_gate_calibration_by_model` 记录概率阈值、状态头后处理及路径选择依据。相对策略中 `decision_thr_w` 只是按训练用户阈值中位数计算的参考值，真正逐户值见状态汇总或推理 meta。
- 推理 `meta.json` 的 `deployment_state_path`、`threshold_resolution`、`power_threshold_mode`、`power_threshold_ratio` 和状态头字段说明实际口径；旧产物仅在母线 cap 有效时继续按旧行为推理，cap 无效时需重新训练（见下文）。

## 防泄漏及限制

LOO 模式拒绝任何参与用户配置 `on_thr_w: auto`：自动估计需使用该用户分路标签，而每个用户都会在某一折被留出。请提供部署时已知的数值阈值。用户配置的目标分路组成是输入特征，而不是从留出标签推断的设备数量。

当前 cap 是从用户预处理后的总线区间分位数计算，包括留出用户的整段总线数据；这是无标签、整段可见的离线 transductive 口径，不是严格实时因果口径。若业务部署只允许历史总线数据，必须另行实现历史窗口 cap 并重新对齐训练/推理后验证。推理新用户 `on_thr_w: auto` 且无历史元数据时采用现有兜底，不能解释为从该用户标签得到的阈值。

原始业务输入数据与可用的完整运行环境准备好之后，将输出目录指向一个全新目录，运行 `scripts/run_pooled.py --stage train --loo`（按实际业务配置传入其他参数）；不要覆盖现有 `output_tmp/`。真实七户及第八户指标必须以新产物为准。

## 母线 cap 无效时的降级（V1 新训练产物）

805 折的 `cap=1` 和其全关结果相关，但旧产物没有母线原始分位数或回退标记，不能判断它是否真的发生了 cap 回退，不能认定根因。重新运行后检查折内 `cap_diagnostics_by_user`：它记录有限母线点数、原始分位数、`fallback_used`、原因、实际使用的 cap 和来源。**实际分位数等于 1 且为正是有效值，不会触发回退**。先核实母线功率、PT/CT、分路倍率及阈值的现场单位；如原始母线虽为正但尺度错误，本保护不会检测到。

- 当母线分位数非有限或不大于 `1e-9` 时，该折用**其他训练用户**的有效母线 cap 中位数作为参考；训练和推理以同样参考尺度重新归一化。训练用户中没有有效母线 cap 时训练失败，而不是伪造尺度。参考值不依赖留出用户分路或状态标签。
- 对 cap 无效的用户，实际部署状态改用低可信的 15 分钟时段先验，而不是声称状态头得到修复：每个时段先按训练用户训练日各算一个平滑后的开态比例，再等权平均；阈值仅在至少两个具备开关两态的训练用户校准日上按宏 F1 选择，否则固定 0.5。先验反映群体时间规律，不是该用户设备的实时辨识，也可能全关或误报，尤其在用户作息或设备类型不一致时。LOO 配置仍须提供部署时已知的数值 `on_thr_w`。
- `bus_fallback_policy` 在折内 `meta.json` 保存参考 cap、训练用户、时段先验及阈值来源；`metrics_deployed_state_by_user.csv` / `louo_deployed_state_summary.csv` 中回退路径标为 `time_prior_bus_unavailable`。原有功率路径与状态头评估文件仍保留，不能把时间先验 F1 当作状态头 F1。
- 新模型推理采用训练元数据中的 `cap_quantile`。推理 meta 的 `state_quality=low_confidence_training_time_prior`、`power_quality=unreliable_bus_cap` 明确标识降级；输出功率仍供诊断，**不得作为可靠辨识功率或据此控制设备**。修复母线后应重新推理。时间先验的离线指标文件名为 `offline_time_prior_metrics.json`。
- 旧模型在母线正常时保持旧推理行为；母线 cap 无效时因没有已保存的参考和先验会拒绝推理，请重新训练。对于全部训练用户 cap 无效的情形，须先修复现场数据。cap 从整段总线计算的既有离线口径仍然存在，并非实时异常检测。

真实效果须使用原始数据在**新的输出目录**重新跑完整九户 LOO，比较 `louo_deployed_state_summary.csv` 的逐户 F1、精确率、召回率、误报和漏报，并查看 cap 诊断与功率指标。若 805 的 cap 实际有效，本降级不会触发；即使触发，也不能保证其 F1 上升，不能用 805 留出标签调参。参考状态来自分路功率阈值，而非独立启停标注。
