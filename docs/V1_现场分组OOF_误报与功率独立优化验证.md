# V1：现场分组OOF、误报约束与功率独立验收

## 1. 本轮范围与事实边界

基于fb50ea3的新11户结果实施。只改V1（nilm/pipeline/pooled_task.py和nilm/pooled_runtime），不改V2，不改历史output_tmp，不按709/753/734/721等设备号硬编码参数。

已实现真实内层模型重训，不再只是省略一份验证评分：每个外层现场留出后，内层轮流留出训练池中的现场，重新拟合Scaler和模型，生成未知组预测；仅使用这些预测确定状态模型/路径/阈值/时序参数和独立功率校准；冻结后重训外层最终模型，测试外层现场。

**尚无法完成物理现场确认及真实数据性能验收。** 本环境只有结果产物，无data原始时序，也没有接线/计量资产资料。712/828只是候选同现场映射，默认confirmed=false，运行门禁会阻止未经确认的训练。配置默认值是待验证的候选，不代表已经降低误报、纠正功率或保证F1>0.9。

## 2. 对应四项需求的实现

### 2.1 治理709/753误报，而非只看宏F1

新group_oof模块按以下顺序选择状态策略：

1. 违反召回下限/误报率上限的组数最少；
2. 未达到严格F1目标的组数最少；
3. 最差组F1最高；
4. 平均组F1最高；
5. 误报率更低，参数相同情况下选择较少时序改动。

默认内层约束：FPR<=0.10、recall>=0.85、F1严格>0.90。FPR=FP/(FP+TN)，不是1−precision。单类未知用户不丢弃：全关组用FPR，纯开组用recall；同现场多个设备取最差设备指标作组约束，避免同现场设备数多就支配选择。

候选包括：原始功率相对参照阈值0.5/1/1.5/2/3/5倍；绝对功率门槛10/30/60/100/150；状态概率0.1/0.25/0.4/0.5/0.6/0.75/0.9；最短开态1/2点、短关态填补0/1点。全部在内层未知组预测上选择，没有按外层709/753结果定专属门槛。

若所有候选都违反内层约束，会保留最小违规候选并在frozen_policy中写constraints_satisfied=false；不能把软排名描述为一定满足约束。最终外层独立验收仍会失败，不自动宣称提升。

### 2.2 734/721功率误差与状态分别治理

状态模型与功率模型独立选取：

- selected_model_by_validation保持表示状态模型，兼容原部署状态CSV。
- selected_power_model_by_validation新增表示功率模型，允许状态Transformer、功率Ridge等组合。
- 功率使用全训练池共享的、有界gain/offset_cap校准：max(0,gain*raw_power+offset_cap*cap)。不使用新用户分路标签。
- 校准候选由内层未知组数据评估；对每个内层用户的归一MAE、绝对偏置、SAE、开态/关态误差设退化护栏，未找到安全改善时保持identity。
- 原始metrics_by_user.csv保持原始回归口径；新增metrics_calibrated_power_by_user.csv，根目录louo_selected_calibrated_power.csv只取实际独立选定功率模型。
- 推理先计算最终状态，再加载独立功率模型并校准pred。功率校准不会反过来改变pred_state。已加入一致性测试。

初始功率验收：relative_MAE<=0.10（MAE/cap）、SAE<=0.30、R²>=0。它们是工程候选门槛，不是按测试标签搜索的最优参数；业务可预先冻结其他合理门槛，但不能看到外层分数后放宽门槛冒充通过。

全局校准有意不拟合每户系数，因此不保证能同时纠正721高估与734低估。若inner护栏拒绝所有候选，identity是正常结果，需进一步用模型/输入/目标语义消融解决，而不是删除护栏。

### 2.3 确认712/828后整组留出

configs/v1_11_site_groups.json列出候选映射：712/828都映射4206880368269，其余暂按第二段编号分别映射。**编号只是候选，不是事实证明。**

现场人员应核对：

- 真实物理地址/资产现场标识；
- 两户母线计量点或数据源是否相同；
- p7与p3+p4的目标接线和设备语义；
- 2026-07-01～07-15重叠时段母线是否同源；
- 其他编号是否实际上也共享同一现场。

确认后修正映射并将confirmed改true，或执行--confirm-sites作显式操作员确认（只有核查完成才使用；参数本身不完成核查）。结果包保存确认来源和映射快照。

若确认映射无误，11用户形成10个外层现场折。留出4206880368269时，712和828同时测试，其余9户训练；其他折单户测试，其余10户训练。内层也必须同现场整体留出。直接调用_train_one_fold若把同现场拆进train/test会拒绝。

### 2.4 用真实未知现场OOF选路

外层测试用户的预处理对象不会传给内层build_oof。内层每次独立调用现有_train_one_fold，重新fit Scaler、Ridge/Transformer，导出raw_power、state probability及训练池内留出标签。

每个外层折产物：

```
loo_site_<现场ID>/
  inner_oof/
    inner_hold_<现场ID>/
      meta.json
      oof_predictions.csv
      models/...
    oof_predictions.csv
    frozen_policy.json
  meta.json
  metrics_deployed_state_by_user.csv
  metrics_calibrated_power_by_user.csv
  models/...
```

frozen_policy包含每次内层训练/测试名单、预测文件hash、训练用户清单、状态候选数量/排名和功率护栏诊断。内层不递归套娃；同批内层OOF用于内部调参与选择，仍可能过拟合，只有未触碰外层组是性能评价。不得将inner最高分当作新的独立成绩。

已有训练用户日期验证仍用于权重早停及旧诊断，但不再决定启用OOF模型包的最终模型/路径。meta.model_selection_validation_scope明确标记旧指标为diagnostics。OOF阈值从较少训练组迁移到外层最终模型时，概率尺度可能变化；不使用外层标签再校准，只通过外层结果检验。

## 3. 兼容性与推理

默认旧base_universal.yaml未启用group_oof，原用户级LOO保持原路径。新配置为configs/base_v1_group_oof.yaml，由新入口加载现场映射。

新组折目录是loo_site_*，不再是loo_hold_<user>。旧run_v1_reselect10的审计器不适用于新目录，请使用新入口。

新bundle推理：

- state path从OOF冻结配置加载；关闭功率融合，保持raw-power OOF与实际状态输入一致。
- 如果infer_model覆盖了bundle状态模型，直接报错；提供的新11户配置已经移除该覆盖。
- pred是独立功率模型校准输出，pred_state是独立状态策略；二者不再要求简单阈值等价。
- inference meta记录state model、power model和power_output_variant。
- 坏母线训练用户会使该OOF模式明确停止，要求修数据，不静默训练任意尺度。推理仍沿用原低可信质量提示，不能把降级结果当可靠功率。
- 目前仍是离线15分钟批量推理；cap由输入母线估计，不额外声称已实现严格在线因果能力。

## 4. 模式B训练机验证命令

先将当前修改同步到训练机（本会话尚未提交/推送）。原始数据放data/trains/<完整用户ID>/，保留既有CUDA/torch环境。

### 4.1 自动测试

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHONNOUSERSITE = "1"
python -X utf8 -m pytest -q tests/test_group_oof.py tests/test_pooled.py tests/test_pooled_bus_fallback.py tests/test_pooled_joint_calibration.py tests/test_pooled_policy.py tests/test_pooled_robust_policy.py tests/test_pooled_state_objective.py tests/test_pooled_target_component_count.py
```

当前环境：71 passed、2 skipped。深度分支因缺torch跳过；训练机必须运行torch烟雾测试，不以跳过当通过。已通过的测试包括真实小数据Ridge内层重训、外层标签扰动不变性、同现场整组留出、拒绝拆分同现场、独立功率校准不改变状态、独立功率模型加载和LOO/推理一致性。

### 4.2 默认预检

```powershell
python -X utf8 scripts/run_v1_group_oof.py
```

默认现场未确认会失败。这是安全门禁，不是模型报错。请核实现场关系后更新JSON，或在确认事实后显式执行：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --confirm-sites
```

本环境缺11户原始CSV，预检已按预期失败，未启动真实训练。目录预检后，完整CSV/质量校验仍由V1加载器执行。

### 4.3 先做CPU/Ridge基础设施烟雾（可选）

确认现场后：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites --ridge-smoke
```

它只验证数据、分组、OOF和报告通路，不测试Transformer/状态头，不作为最终算法性能比较。

### 4.4 同现场划分的基线与候选

先跑10个外层现场折的旧策略基线（无内层重训）：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites --baseline
```

再跑真实内层现场OOF候选：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites
```

两条命令分别执行，不用&&串联；基线验收不通过不应阻止候选运行。数据不在默认位置时追加--data-root D:/nilm_data。

默认映射下候选共100个fit sets：10个外层折，每折9次内层现场重训+1次最终训练；每个fit set训练Ridge和Transformer，所以共100次Transformer和100次Ridge拟合。基线10个fit sets。实际训练数据量、早停轮数不同，不能把fit次数直接当耗时倍数；预留显著增加的GPU时长与磁盘空间。单次内层预测会缓存，阈值网格不重复训练。

### 4.5 输出与退出码

输出在outputs/v1_group_oof/<时间戳>_loo/（基线有_baseline后缀）。日志training.log中可查看进度。

- 0：状态和功率两套独立验收均通过。
- 1：预检/现场确认失败。
- 2：训练/报告失败，或状态/功率任一验收不通过。

核心run_pooled.py返回OK仍表示执行成功，不代表发布通过；以新入口的run_summary.json为总门禁。

loo_state_acceptance.json继续是仅F1门槛；separate_acceptance.json进一步同时检查外层FPR/recall护栏，并独立报告功率是否通过。因此F1报告passed=true而状态护栏/功率报告false可以正常发生，不是矛盾。不要把两套结果合并成一个含糊的“测试通过”。

## 5. 需要回传的内容

正常结束自动生成相邻ZIP。请上传同现场基线和OOF候选两个完整包，失败也上传：

- run_summary.json、environment.json、site_map.json；
- runtime_base.yaml、time_filters.json、training.log；
- 根louo_*.csv/json、loo_state_acceptance.json、separate_acceptance.json（基线是baseline_separate_acceptance.json）；
- 外层及内层meta/version/_DONE、metrics_*.csv；
- 每个外层的inner_oof/frozen_policy.json；
- upload_manifest.json校验清单。

默认排除模型权重、原始数据和逐点oof_predictions.csv。OOF缓存含训练用户标签，保留本机用于排障，不默认上传。包里仍有用户ID与时间配置，分享前请确认权限。

中断可补打包，用实际运行目录替换：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --package outputs/v1_group_oof/实际时间戳_loo
```

回传后重点看：709/753的FP、FPR和FN是否改善；717/778是否因抑制误报而新增漏报；734/721的校准功率MAE/SAE/R²；712/828整组留出后的分数；各折是否确有inner refits且无外层用户进入训练清单。

## 6. 冻结后统一模型（不能提前发布）

独立组测试与业务门槛确认后才执行：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage final --confirm-sites
```

这会在全部11户内做10个现场OOF refits选策略，再拟合全部开发池，生成统一候选模型包。仍保留原内部日期训练/验证划分，并非无条件用所有点梯度训练。final阶段没有新的独立测试集，所以返回训练成功不表示已获泛化验收。

后续用固定--universal-dir加载该bundle，对真正未参与开发的现场执行零样本推理。不要把LOO根目录或inner_oof中的模型误当最终统一包。

## 7. 尚待现场/实验完成的事项

- 物理确认712/828及其他现场关系，需要用户提供资产/接线资料或现场核实；不能由编号自动证明。
- 真实11户GPU训练与改善幅度验证；目前只做了小型合成数据和防泄漏测试。
- OOF小样本策略仍可能不稳定，必要时预先固定更小候选集、多种子复验；禁止根据外层结果为单户回选。
- 历史11户已经用于诊断，最终发布还需要未触碰现场。没有承诺所有状态/功率指标必然达标。

### 本环境补充检查记录

全仓pytest：338 passed、2 skipped、25 failed；失败项均因当前虚拟环境缺torch或xgboost（含off_day_weight端到端测试依赖torch）。没有把全仓测试记为通过，也未为此修改无关模型/测试。compileall与git diff --check通过。新baseline报告分支已核对caps元数据和功率融合CSV字段，但尚未执行完整数据端到端实验；训练机需同时验证该入口。

## 8. 工程加速版：续跑、内层轻量导出与计时

本轮不改变10个外层现场、每折9次内层现场重训的定义，不减少epoch、不改变网络和验收门槛。

### 新任务（建议Windows短路径）

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites --output-root D:/no
```

现在新入口默认启用折检查点，固定训练子目录为运行目录下artifacts/folds，以便续跑定位。内层默认只执行同样的数据准备、Scaler拟合、模型训练及原有早停，再导出留出现场raw_power/probability；不再执行模型训练后的旧阈值校准、融合策略搜索、三分区诊断、日报/功率分箱报告或保存内层模型权重。外层完整报告与最终部署模型保持不变。OOF仍由实际未见现场的模型生成。

默认上传包因此不再包含内层全部旧metrics文件，这是有意精简，不是漏折。内层仍保存meta、version、_DONE、逐点OOF预测（本机）、checkpoint与timing；包中默认只带前述可上传摘要和timing，不带checkpoint或逐点标签。

若要做轻量/完整等价对照，使用独立新任务：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites --output-root D:/no --full-inner
```

### 中断后续跑

用实际新版本运行目录替换下方示例；保持原来的stage、baseline/ridge-smoke/full-inner选项、现场映射、数据根目录等参数：

```powershell
python -X utf8 scripts/run_v1_group_oof.py --stage loo --confirm-sites --resume D:/no/实际时间戳_loo
```

- 完整外层检查点有效：直接复用其汇总结果，不重训该外层及其内层。
- 外层未完成：复用已完成且校验有效的内层折，重算不完整/损坏的折，再重训外层模型。
- **不是epoch级恢复**：某次模型拟合中断后该折会重训，不恢复优化器和中途权重。
- checkpoint最后以原子替换方式写入；校验配置、训练/测试名单、预处理输入内容（特征/标签/时间戳/元数据）、V1代码与主要依赖版本，以及已保存产物SHA256。代码/数据变化将使相应检查点失效并重算；入口配置变化则要求新建任务。
- 不反序列化检查点中的模型PKL；复用汇总使用JSON。缓存会占额外磁盘，JSON包含本机指标与用户信息，不默认打包。
- 旧版本已完成/中断任务没有检查点，不能凭_DONE/CSV存在就安全跳过，也不支持直接用--resume迁移旧目录。
- 不要同时对同一个目录执行多个训练/续跑进程。中断后先确认旧训练进程已退出，防止并发写入。

### 分阶段耗时

每个折目录以及inner_oof目录新增timing.jsonl，续跑追加写入，默认纳入上传包：

- inner_oof：本折内层重训/读取和策略选择总耗时（含子折，不可与子折时间简单相加）。
- fold_preparation：分割、数据拼接、Scaler与训练前准备。
- model_fit：每个模型训练及其内部验证/早停耗时。
- oof_prediction：轻量内层留出预测。
- diagnostics_and_predictions：完整路径模型后处理、校准、预测与诊断。
- policy_search：OOF预测汇总后的状态/功率候选搜索。
- output_write：主要报告落盘。
- fold_total：本次完整折调用总耗时，complete标记成功/失败。
- cache_hit：本次读取复用耗时，而不是原训练耗时。

这些是嵌套、不同粒度事件，不是可直接全部相加的互斥计时；根training.log与run_summary.seconds仍用于本次进程墙钟耗时。缓存指纹计算与产物完整性校验也有开销。尚未独立计时CSV原始加载和GPU内核，不据此宣称获得精确GPU profiler数据。

本环境新增测试后结果：74 passed、3 skipped（torch相关）。Ridge完整/轻量逐点输出一致；缓存命中、产物损坏后重算并复用内层、配置/数据/名单变更使缓存失效已验证。Transformer逐点等价测试已添加，但因缺torch未运行；真实11户GPU加速比例仍待训练机实验，不承诺具体倍率。
