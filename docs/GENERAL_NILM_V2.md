# 独立泛化负荷辨识 v2（实验基线）

这是与单用户、pooled 完全独立的实现：入口 `python -m general_nilm_v2`，代码 `general_nilm_v2/`、字段映射 `configs/general_nilm_v2.yaml`，结果默认写 `outputs/general_nilm_v2/` 下唯一的新目录。不会调用旧链路或覆盖 `output_tmp/`。运行需要 numpy、pandas、PyYAML；不需要 PyTorch。

## 方法与限制

- 15 分钟间隔末端识别：使用本区间和更早的总线数据，不使用未来总线数据。历史特征在断口重置，尺度由该连续段此前数据估计，冷启动用训练用户的训练日期尺度中位数。**不是**在区间开始时就能预测该区间。
- 对训练用户的训练日分路功率拟合双成分弱标签；分离不足的用户不提供状态弱监督。弱标签不等于真实开关标注，可能把多级负荷或待机误当成开关。状态分类器与两种状态的功率回归模型按概率融合，构成轻量耦合基线；它们分阶段拟合，并非端到端联合损失或时序神经网络。各用户样本加权均衡。没有校准后的置信区间或逐设备分解。
- 每个训练用户按总线可用日期的前 70% 为训练日、余下为验证日（至少 4 天）。弱标签、模型、全局尺度仅用训练日；全局概率阈值只用训练用户的验证日、训练日拟合的弱标签选择，合格用户不足时回退 0.5。验证状态 F1 只表示弱标签一致性，**不是真实设备 F1**；状态概率也不是经过独立真值校准的概率。
- 外层 LOO 的每折只使用其他用户拟合、选参数；留出用户的分路仅用于最终功率评估，绝不拟合弱标签或选阈值。推理只读总线；留出用户状态指标只有提供独立标注才计算。
- 混合模型无法区分两类、训练状态数据不足时，输出 `state_unavailable` 和空状态/概率，仍尝试基线功率回归。`cold_start`、`state_ambiguous`、训练元数据 `identifiability` 是风险提示，并非准确性保证。组级目标的状态表示整个目标组的弱状态，不代表各台设备独立启停。
- 弱标签质量、预测误差和部署适用性必须用真实数据及独立人工状态标注验证；合成测试通过不等于七户真实 LOO 效果达标。

## 输入与配置

目录沿用 `data/trains/<终端号>_<用户号>/` 和 `data/infers/<终端号>_<用户号>/`；推理优先 infers，缺少时回退 trains，但不读取分路文件。总线命名 `e241_<终端号>_<用户号>-Ch<通道>-<YYMMDD>-<YYMMDD>[-1|-infer].csv`，时间列 `event_time`；分路 `<用户号>-<YYMMDD>-<YYMMDD>[-1|-infer].csv`，时间列 `time`。不同通道按实际时间关联。分路按精确 15 分钟网格取值，不插值。

`configs/general_nilm_v2_users.json` 是独立用户配置快照：八户 `target_col`、`target_semantic`、PT/CT 和分路倍率来自工作区已有 LOO 元数据；时间范围来自当前 `configs/time_filters.json`（用户无单独范围时使用该文件 `_default`）。原文件目前没有大多数目标户的目标列和 PT/CT，直接用它会无法训练或使用不正确的默认倍率，因此七户示例使用此快照。使用真实数据前务必核对时间范围与现场最新配置；快照不读取或重用旧模型参数或数据标签。其他用户请自行提供完整用户配置。传入的用户 JSON 只读取 `target_col`、`target_semantic`、`pt_ratio`、`ct_ratio`、`branch_scale`、`train`、`infer`、`bus_field_map`。显式忽略 `on_thr_w`、`post_min_on`、`post_fill_short_off`、`decision_thr_w`、`pbus_mode`、`split_strategy` 及其他旧配置，即使这些字段非法。支持 `p1`、`p2`、`p1+p2`、`p1+p2+p3+p4` 等 pN 组合；目标列需具备相同业务含义且多列可以相加。`train`/`infer` 的 include/exclude 是包含首尾日期的区间；超出配置日期不参与。LOO 在各户 **train 范围**内评估被留出用户；infer 使用 infer 范围。

默认字段映射独立保存于 `configs/general_nilm_v2.yaml`，复制了当前确认过的总线点位映射；可用 `--field-map-config` 指定其他仅需包含 `bus_field_map` 的 YAML。用户级 `bus_field_map` 会整体替换默认映射而非逐字段合并，因此覆盖时须提供完整映射。总线功率必须有可用的 `ptotal` 或完整的 `pa/pb/pc`，否则报错，不以零代替功率。若映射的 `ptotal` 缺失但三相功率都在，会告警并使用三相之和。电流、电压、功率因数等非必要字段缺列时会告警并继续；模型只利用实际可用的同类通道计算平均值，如果一组全部缺失，模型特征输入用零占位（不代表真实测量为零），预测的可靠性可能下降。若实际存在该列但名称或通道不一致，应按真实点位修改字段映射，不能随意将缺失相映射到其他相。总线有功 W × multiplier × PT × CT / 1000 转 kW，电压 × PT，电流 × CT；分路功率 × `branch_scale` 得到 kW。确保这些约定与现场数据一致。CSV 时间视为现场本地无时区时间，当前日/月覆盖率按每天 96 个点计算，不处理夏令时的 23/25 小时日。

默认每个 15 分钟格要求三个整 5 分钟位置的总线功率完整，否则功率和电量为空；可用 `--min-bus-samples 1|2|3` 放宽并固化到模型。非数值、无穷值和 INT32 极值被视为缺失。多个文件仅部分包含字段时会警告并记录文件级缺列；该文件范围的缺失功率或目标不会填零。多文件同一时间戳按文件名顺序保留第一条并警告，不对冲突作合并；应预先检查重叠文件的一致性。使用放宽的样本数时，三相功率只对三相同时有效的采样点求均值。分路功率列名 `pN` 大小写不敏感；同一文件出现大小写冲突或重复列名会报错。若有效总线格或对齐的非负目标点完全不存在，将给出明确错误。

## 预先检查全部列（无需训练）

更新到包含本检查功能的代码后，可先在 Windows 命令行或 PowerShell 对单户执行：

```text
python -m general_nilm_v2 --stage inspect --data-root data --user-config configs/general_nilm_v2_users.json --user-key 800080270768_4206918577333
```

一次检查指定七户（整行执行）：

```text
python -m general_nilm_v2 --stage inspect --data-root data --user-config configs/general_nilm_v2_users.json --users 800080270768_4206918577333 800080270782_4206793990955 800080270789_4206680982373 800080270802_4206647876376 800080270804_4206692584183 800080270870_4200008003791 800080270875_4206699976725
```

输出 JSON，逐户显示每个映射字段及每个文件的列名、`present`/`partial`/`absent`、目标列、错误与警告；未提供 `--users` 时扫描所有训练用户。总体 `status=error` 时进程退出码为 1；只有可选字段缺失或部分文件缺列时为 `warning`，退出码为 0。增加 `--inspect-scope infer` 只检查推理总线文件，不读取分路（优先 infers，缺目录时回退 trains）。此工具只检查文件头，不能证明数值非空、时间对齐、倍率和物理含义正确，亦不能替代训练及效果验证；运行训练/推理时还会检查数据值。

## 七户严格 LOO

先准备真实数据和上述配置。已确认的共同物理语义通过 `--target-semantic` 显式命名（如果各户配置已有相同 `target_semantic` 可省略；配置值与命令值冲突会报错）：

```bash
python -m general_nilm_v2 --stage loo --data-root data \
  --user-config configs/general_nilm_v2_users.json --target-semantic CAC_P \
  --users 800080270768_4206918577333 800080270782_4206793990955 \
          800080270789_4206680982373 800080270802_4206647876376 \
          800080270804_4206692584183 800080270870_4200008003791 \
          800080270875_4206699976725
```

若要评估额外第八户 `800080270860_4200903202719`，必须显式把它加入 `--users`；不要将其混同上述七户。省略 `--users` 会扫描 `data/trains` 的全部合法用户目录，因此会改变评估范围。标准输出 JSON 给出新结果目录。每折保存本折模型、元数据、预测、事件、日/月电量、指标；顶层 `loo_summary.json` 汇总。`_MODEL_READY` 仅表示模型已写入，`_DONE` 表示整折/整个 LOO 成功完成，失败的目录应视为不完整。

## 训练与推理

训练用 `--stage train`，参数同上；至少两个训练用户。推理指定生成的训练目录或 LOO 某折模型目录：

```bash
python -m general_nilm_v2 --stage infer --data-root data \
  --user-config configs/general_nilm_v2_users.json --user-key 800080270768_4206918577333 \
  --target-semantic CAC_P --model-dir outputs/general_nilm_v2/train_实际目录名
```

状态独立真值可选通过 `--state-truth-root` 提供 `<user_key>.csv`，列为 `interval_start,state`，state 为 0/1/空，时间与输入同一时区且唯一；只在 LOO 最终评估或推理评估中读取，不能参与训练。除了点级状态指标，也计算前后各 15 分钟容差的一对一启停事件匹配 F1；空标签或断口不能凭空构成启停。

## 输出与计量边界

`predictions.csv`：区间起止、总线 kW、预测目标组 kW/kWh、状态概率、二值状态和质量标记。`optional_fields_missing` 和 `optional_features_quality` 按区间列出采样数不足的已配置可选字段（`|` 分隔）；训练模型元数据 `training_data_quality`、留出评估的 `evaluation_context.json` 和推理元数据记录整列缺失及采用的功率字段。可选字段缺失可能使推理分布偏离训练分布，告警和质量标记不是精度保证；本次保留模型特征结构，已有模型可加载，但应使用现场同口径数据重新训练、验证。kWh = kW × 0.25。`events.csv` 每个开态连续片段包含观测边界，`start_observed`/`stop_observed` 标记真实见到的状态切换；数据开始/结束、断口处为开放边界，不能认定实际启动或停止。`daily_energy.csv`、`monthly_energy.csv` 电量仅对有预测的区间求和，覆盖率以完整自然日/月为分母；部分时间窗或缺失数据不会当作零电量。`metrics.json` 中 SAE 是**共同有效区间**上的总电量相对绝对误差，不是缺失时段外推。

只有明确确认目标已被总线包含且口径一致时才传 `--bus-includes-target`，额外输出 `(总线−目标预测)×0.25` 的 `other_kwh`，并累计到日/月；预测未强制小于总线，负残差保留并标记 `negative_residual_check`，不能声称已测得真实其他负荷。
