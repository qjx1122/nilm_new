# V2：独立多模型泛化负荷辨识（实验性）

## 泛化模型版本命名

- **V1（旧版）**：泛化通用负荷辨识的 pooled 链路，运行时实现位于 `nilm/pooled_runtime`；相关入口与隔离说明见 [POOLED_CODE_ISOLATION.md](POOLED_CODE_ISOLATION.md)。
- **V2（新版）**：本独立多模型链路，代码位于 `universal_load_model`，入口为 `python -m universal_load_model`。

这里的 V2 指 `universal_load_model`，不是此前已删除的 `general_nilm_v2`；版本名称仅用于区分链路，不表示修改目录、自动迁移模型或兼容既有产物。

V2 是独立实现，不导入既有单用户、V1 pooled 或已删除的 `general_nilm_v2` 链路。四模型为 Ridge + Logistic、直方图梯度提升树、NumPy 手写的因果膨胀残差多任务 TCN 和轻量因果 Transformer；统一 15 分钟特征、训练/评估边界和共同有效区间。TCN 和 Transformer 均为 CPU 参考实现，未用真实七户验证准确度或运行耗时；不要将它视为已达到生产精度。运行前请备份/确认自己的配置与数据。

## 安装和输入

Python 3.10+：`python -m pip install -r universal_load_model/requirements.txt`。训练和推理尽量使用相同的 Python、NumPy 和 scikit-learn 版本，模型跨版本兼容性未保证。不要从不可信来源加载模型：`model.joblib` 使用 pickle，加载恶意文件可执行代码。示例配置 `configs/universal_load_model/users.example.json` 中的用户、倍率和语义纯属示例，不能直接用于现场；字段映射独立保存于 `configs/universal_load_model/bus_fields.yaml`。

目录按 `<data-root>/trains/<设备号>_<用户号>/` 和可选 `<data-root>/infers/<设备号>_<用户号>/`，母线文件名 `e241_<设备号>_<用户号>-Ch<通道>-<起始YYMMDD>-<结束YYMMDD>.csv`，时间列 `event_time`；分路 `<用户号>-<起始YYMMDD>-<结束YYMMDD>.csv`，时间列 `time`，目标列为 `p1` 等。接受文件名的 `-1`、`-infer` 后缀，身份不匹配或未识别的 CSV 会报错。分路时间点须与 15 分钟区间起点精确对齐；不会插值、上采样分路或自动校正时钟。时间戳需无时区且语义一致。母线按实际时间直接落入 15 分钟左闭右开区间取算术平均，默认区间需至少 3 个不同的有效 5 分钟格（`--min-slots` 可显式调整）；非整格时间戳只记录数量，不移位。功率字段按映射 multiplier、PT×CT/1000 转 kW；分路按 branch_scale 转 kW。缺失相量保留缺失掩码，复合目标中任何分量缺失则目标缺失。

配置只使用 `target_col`、`target_semantic`、`pt_ratio`、`ct_ratio`、`branch_scale`、`train`、`infer` 和 `bus_field_map`；`train` / `infer` 仅使用 include/exclude 日期段。**六项禁用参数不访问、不参与模型或报告**：`on_thr_w`、`post_min_on`、`post_fill_short_off`、`decision_thr_w`、`pbus_mode`、`split_strategy`。若现有用户配置没有 `target_semantic`，可以用 `--target-semantic` 明确声明所有目标具有相同语义；与任何用户配置有冲突时拒绝运行。`target_col` 的多个分路是一个负荷组，预测的是组总功率/电量，不会凭空拆成设备级结果。

## 七户严格外层留一（PowerShell）

根据现场路径修改 `--data-root` 和 `--user-config`，先逐户核实 `target_col`、倍率、时间窗和语义；仓库中的默认配置不代表现场的最新配置。显式传入这七户可避免把额外第八户加入实验；也可省略 `--users` 自动发现所有用户（这时不保证是七户）。命令不会使用留出户分路或独立状态标注训练、校准或选择模型。每户内部按有效母线日期前 70% 训练、后 30% 验证，不拟合内层伪 LOO；验证数据只用于训练户状态阈值选择。至少需四个有效母线日，并需足够训练样本。

```powershell
python -m universal_load_model --stage loo `
  --data-root data --user-config configs/time_filters.json `
  --target-semantic CAC_P --models linear tree tcn transformer --tcn-epochs 8 --transformer-epochs 8 `
  --users 800080270768_4206918577333 800080270782_4206793990955 `
          800080270789_4206680982373 800080270802_4206647876376 `
          800080270804_4206692584183 800080270870_4200008003791 `
          800080270875_4206699976725
```

仅当已独立确认母线物理包含整个目标组，可加 `--bus-includes-target` 输出 `other_kwh = (bus_kw - target_kw) * 0.25`；负值不强行截断，而标记 `negative_residual_check`。默认不输出剩余负荷，绝不假定母线包含目标。

## 全用户训练和无标签推理

全用户训练使用同一参数，将 `--stage loo` 改为 `--stage train`。默认模型列表包含四种模型。已有训练产物若不含 Transformer，推理时应显式指定已有模型，例如 `--models linear tree tcn`；新增 Transformer 需要重新训练，不能由旧模型自动生成。训练结果在其 `models/` 下，推理时以下路径替换为实际训练目录（也可以选择某个留一折的 `models/`）：

```powershell
python -m universal_load_model --stage infer `
  --data-root data --user-config configs/time_filters.json `
  --target-semantic CAC_P --user-key 800080270768_4206918577333 `
  --model-root outputs/universal_load_model/train_实际目录/models `
  --models linear tree tcn transformer
```

先尝试 `data/infers/<用户>`，不存在则使用 `data/trains/<用户>` 中的母线文件。推理默认**不打开分路 CSV**，也不从用户分路拟合参数；`metrics.json` 会将功率 MAE/SAE 标为 `power_truth_not_supplied`。如确需使用同目录分路进行事后评估，显式加 `--evaluate-branch`：所有模型先写入冻结预测和 `_PREDICTIONS_FROZEN`，之后才打开分路评估。推理沿用模型保存的母线有效格准入策略，不使用命令行 `--min-slots` 覆盖它。

若有独立设备或目标组状态标注，提供 `--state-truth-root <目录>`，文件名 `<用户键>.csv`，包含 `interval_start,state`，state 取 0/1 或空，时间精确对应区间起点。训练和 LOO 传入时需为各用户提供文件；推理传入时需提供当前用户的文件。无独立标注则真实状态 F1、启停事件指标不可计算。模型可用训练户功率拟合弱状态标签，但训练报告中的 `state_weak_consistency` 只表示弱标签一致性，**不是真实设备状态 F1**；若弱标签不可靠且无足够独立状态，状态头不可用，功率预测仍可输出。事件按连续已观察状态段产生；首尾、缺失边界不虚构启停，匹配容差 15 分钟，不测未观察的真实边界。

Git 提交号、模型版本和训练来源记录说明见 [RUN_PROVENANCE.md](RUN_PROVENANCE.md)。

## 产物与口径

默认在 `outputs/universal_load_model/` 下创建唯一 `train_*`、`loo_*` 或 `infer_*` 目录，不会覆盖已有运行，禁止把输出目录指向 `output_tmp/`。运行完成才有 `_DONE`；异常中断的目录可能只有部分产物，不可作为完整结果。输出包括：

- `models/<模型>/model.joblib`、`model_meta.json`：训练用户、日期划分、特征、倍率、训练户弱标签和验证阈值；LOO 在每个 `loo_hold_<用户>/models/`。
- `predictions_15min.csv`：区间起止、母线功率、目标功率/电量、状态概率/状态及质量；`events.csv` 是可观察状态段；`daily_energy.csv`、`monthly_energy.csv` 给出预测覆盖、预测电量及与真值共有区间的电量。模型输出时间为区间结束后，不是区间开始时的实时预测。
- `metrics.json`：功率 MAE、RMSE、R²、真实与预测共有区间电量、SAE；零真值总电量时 SAE 为 null。状态真值可用时给出 F1 和启停事件；未知的指标用 `not_available` 和原因，不以零冒充。训练模型的 `training_evaluation/<用户>/` 下有训练和验证报告，训练报告不是留出户泛化性能。
- `model_comparison.csv` / `metrics_by_user.csv`、`comparison_common_support.json`：各模型只在相同真值和所有模型均有效的区间比较；状态和功率分别取共同支持。`metrics_summary.json` 汇总用户宏平均、功率微平均、最差户 MAE、汇总 SAE 和可用的真实状态 F1，另列弱标签一致性并标明不是实际 F1。总电量与误差不可外推到缺失时段。

Transformer 使用单层、两头因果自注意力、残差和前馈层，最长窗口为当前及过去 63 个 15 分钟区间；为节省计算，只计算该窗口最后位置的查询，数学上等价于单层因果自注意力的最后一行。历史缺口后的填充位置会被注意力掩码排除。`--transformer-epochs` 单独控制其训练轮数（默认 8），其余训练/验证划分、多任务损失、状态阈值、冻结和评估口径与 TCN 一致；它不使用旧 pooled 模型实现或权重。

每户训练权重均衡；训练户验证阈值只依据独立状态或训练段拟合的弱标签，不能当成对留出户的标签校准。因果特征使用当前已结束区间和历史母线，遇到缺口重置；功率不由状态头门控。模型间没有自动挑选冠军，实际选型应依据七户真实数据的相同支持区间结果、每户覆盖率、指标和业务约束。默认参数是可复现基线，不保证收敛或泛化。

## 测试

`python -m pip install pytest` 后运行：`python -m pytest -q tests/universal_load_model`。测试数据是临时合成数据，七户留一只证明流程/边界，**不证明现场性能**。已包含目标组合、缺失、倍率、因果性、TCN 和 Transformer 有限差分梯度、Transformer 注意力掩码和学习能力、无标签推理、冻结后可选评估、禁用配置、留出真值不影响该折预测及公共支持区间检查。
