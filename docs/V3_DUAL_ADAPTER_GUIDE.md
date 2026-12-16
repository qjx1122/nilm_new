# V3对比版本：冻结共享底座＋双任务独立适配器（模式B）

## 1. 基准与实现

基准V1为cf793104e63f68eaec47ba70e778043def6eed46。V1运行代码/配置不修改；configs/v3_v1_baseline_manifest.json保存基准文件hash供本地检测。V3从该版本私有复制，后续不随V1动态导入。

V3 Transformer分三阶段，每个真实内层/外层训练折都独立执行：

1. 沿用基准联合MSE+BCE预训练；适配器关闭且初始化不消耗预训练随机数序列。
2. 恢复预训练最佳checkpoint，冻结proj/pos/Encoder与另一个任务分支，训练state_adapter+state_head，按单独BCE验证早停。
3. 保持底座与状态任务固定，训练power_adapter+power head，按单独MSE验证早停。没有验证标签时固定轮数，不读取外层目标。

两个适配器均为残差bottleneck MLP、末层零初始化。冻结底座始终eval（关闭dropout），两个任务使用不同优化器，各自保存最佳任务权重。训练账本记录底座hash及另一任务参数不变断言，保存于每折transformer_adapter_training.json（含轻量内层），完整模型另存models/transformer_adapter_training.json及模型pickle中。推理分别读取两个适配后的头。

这属于共享冻结底座＋独立Adapter，不是两套Encoder全量微调；也不是仅改损失权重。Ridge仍为独立对照候选。OOF可分别选择状态/功率模型，故若最后功率仍选择Ridge，不能说最终功率已受Adapter改善，须同时查看各模型和selected两组指标。

V3会重新微调状态分支，因此不承诺状态逐点等于V1；状态不退化是验收要求，不是结构保证。所有损失/阈值/模型选择仍只在训练池内部；V3状态可选择state_head或power路径，需看实际bundle meta。

## 2. 隔离边界

- V3仅导入nilm.v3_runtime，含独立IO、特征、Scaler、模型、注册表、OOF、评分、缓存及日志；不导入V1或V2实现。numpy/pandas/torch等第三方依赖不属于业务链路共享。
- 独立CLI：scripts/run_v3_group_oof.py与scripts/run_v3_pooled.py。独立配置base_v3_group_oof/time_filters_v3_group11/v3_11_site_groups。
- 独立物理数据副本data_v3，manifest检查每文件覆盖和hash；禁止软链接式共享。输入保持相同字节是为了公平比较，不代表复用数据处理对象。
- 独立outputs_v3或用户指定的空根，ownership marker拒绝不明非空目录；禁止写V1默认outputs/data。不要指定自定义V1目录作为V3输出。
- 缓存fingerprint只读取V3源码；没有V1缓存命中路径。
- 模型类命名空间独立；V3推理拒绝非V3 meta，V3 unpickler拒绝V1/V2模型类。V1包不因该改造而新增保护，故不得主动用V1脚本加载V3产物。pickle只允许加载可信本地产物，不是安全沙箱。
- 环境必须本地创建独立conda/venv；本次不在沙盒安装依赖，不运行模型或pytest。共享GPU硬件不等于进程隔离，两个版本应顺序运行，记录驱动/torch/依赖版本。

## 3. 本地环境和原始数据准备

仓库根目录PowerShell执行，先保存本地配置再拉取：

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
# test_gpu是V1已有环境。克隆得到独立安装目录，不修改原环境。
conda create -n nilm_v3 --clone test_gpu
# 仅首次创建；环境已存在时跳过上行，不覆盖。
conda activate nilm_v3
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
python -c "import numpy,pandas,sklearn,torch,yaml,pytest; print(torch.__version__)"
# 缺依赖时按requirements-v3.txt补齐；torch/CUDA使用与V1匹配的版本，不盲目升级。
python scripts/prepare_v3_data.py --source data --out data_v3
if ($LASTEXITCODE -ne 0) { throw 'Snapshot failed' }
```

snapshot目标必须不存在，脚本真实复制trains/infers文件并校验hash，不训练或读标签选参。复制需要额外磁盘。若中断，保留/人工确认失败副本后改新目录重做，不能伪造manifest。不要将原始数据/产物加入Git。

## 4. 先测试，再做check/LOO

```powershell
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py
if ($LASTEXITCODE -ne 0) { throw 'V3 tests failed; stop' }
# V1回归应切回test_gpu单独执行，不能用V3测试替代V1回归。
python scripts/run_v3_group_oof.py --stage check --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'V3 source/site checks failed' }
# 模式B：以下用户本地训练，可能耗时较长。物理分组必须先核实。
python scripts/run_v3_group_oof.py --stage loo --data-root data_v3 --output-root D:/v3b --confirm-sites
$ExitCode=$LASTEXITCODE
if ($ExitCode -ne 0) { Write-Host 'Retain full log/results; inspect completion and acceptance separately' }
```

D:/v3b必须为新的空/未创建输出根或已有V3 ownership根，不是V1运行路径。Windows采用短输出根避免深目录长文件名故障。可先--ridge-smoke检查基础设施，但它不执行Adapter，不能当方案B通过。

## 5. 必须做无Adapter消融，避免把复制链路差异当收益

```powershell
python scripts/run_v3_group_oof.py --stage loo --no-adapters --data-root data_v3 --output-root D:/v3a --confirm-sites
```

--no-adapters只关闭任务适配，不改变内层OOF协议；--baseline是旧的无inner-refit策略，不等于本次消融，不可替代。B3/适配版与B0/无适配版使用不同输出根及缓存。V1仍用原scripts/run_v1_group_oof.py、原data和单独输出，不能从V3加载其模型。

三组比较：V1基准、V3无Adapter、V3双Adapter。先检查两版本原始文件hash、用户集合、窗口、倍率/质量/特征/模型/seed一致；数据字段含义、物理范围仍需现场确认。V3无Adapter对V1用于验证独立复制的数值等价性，不预先承诺GPU重训逐位一致。若基础对照差异显著，先排查协议而非宣称Adapter收益。

输出模型meta的provenance.model_version应为V3，environment.json源码仅V3实现；每个实际Transformer训练包应含adapter训练账本（启用时）。内层轻量结果缓存可能不保留全部临时模型；必要时--full-inner另跑独立实验保留诊断，不混用两次配置恢复。

## 6. final和单户推理

只有流程确定后再训练final，不把全池拟合当外层泛化成绩：

```powershell
python scripts/run_v3_group_oof.py --stage final --data-root data_v3 --output-root D:/v3f --confirm-sites
# 用日志中实际V3 bundle目录替换，不猜artifacts/folds层级：
$Bundle='D:/v3f/实际运行/artifacts/universal/CAC_P/train/实际时间戳'
$RuntimeBase='D:/v3f/实际运行/runtime_base.yaml'
python scripts/run_v3_pooled.py --stage infer --base-config $RuntimeBase `
  --time-filter-config configs/time_filters_v3_group11.json --data-root data_v3 `
  --output-root D:/v3i --user-key '替换为真实用户' --universal-dir $Bundle
```

新用户必须先在V3独立配置声明正确语义/倍率/窗口并重做数据snapshot；配置不能直接指向V1运行内的可变文件。模型包固定，标签只用于评分，不用于推理选择。

## 7. 验收与回收

- 测试：AST/import隔离、V1源hash、数据hash/输出ownership、Adapter初始化等价、底座/另一任务不变、模型保存/加载、外版本模型拒绝。
- 结果：每户状态F1/Recall/FPR及混淆矩阵，功率MAE/RMSE/relative_MAE/SAE/R²、总量偏差、每日覆盖；不得只看宏均值。
- 既定正式状态门槛逐户F1>.90、Recall>=.85、FPR<=.10；功率逐户relative_MAE<=.10、SAE<=.30、R²>=0。与V1逐户对照不退化，不允许删除困难户、改窗口或换口径。
- 新版本OOF有独立训练账本，不将全池预训练底座放进它见过用户的留出折。现有已分析现场只能作开发回归；最终收益仍需独立新现场/冻结协议验收。
- 回传pytest全文、两环境pip freeze、数据manifest、两版runtime配置/site/time快照、environment.json、run_summary/acceptance/每户指标及adapter训练账本。日志用Tee-Object捕获原生程序输出，Transcript可能只有命令。

本交付仅代码与静态检查，不表示pytest通过、训练完成或功率收益成立。任务微调分别使用BCE/MSE，尚未加入多尺度幅值旁通、DRO或专用能量偏差损失；这些应在本架构对照证明必要后另做受控实验。

## Windows 基准哈希误报排查

V1基准清单取自LF文本；Windows Git可能检出为CRLF。测试仅将CRLF归一为LF后校验，不忽略空格、编码/BOM、代码或配置变更，不重新生成清单掩盖差异。
若旧版在 `nilm/pooled_runtime/__init__.py` 报期望 `7336c106…`、实际 `9f446bf5…`，这是已确认的CRLF差异。拉取修复后在独立 `nilm_v3` 环境重新执行本指南第4节。仍有不匹配则停止并检查本地真实差异。
输出不能用 `outputs/v3b`（属于V1受保护根）；使用 `D:/v3b` 等新的短路径。不要修改或删除数据manifest来绕过检查。

## 10. 功率优先优化（模式B，本轮新增）

### 10.1 版本与边界

本轮是V3私有功率优化，不修改V1/V2、输入数据、时间过滤、现场分组、目标定义或load_iden_data87的单开关/带符号语义。
默认CLI仍为`--power-profile legacy`，便于明确区分新实验；但所有启用Adapter的fit现在均有epoch0安全回退，**legacy不表示历史权重逐位重现**。历史包不覆盖，不用历史输出缓存冒充新实验。

新profile冻结的是**同折预训练完成时**的参考状态函数，不是已发布的旧V3B/V1固定模型。因此只对“同折同配置、关闭Adapter对照”检验状态不变；不能据代码断言历史线上F1不下降。状态冻结profile不再微调状态Adapter；功率Adapter/功率头仍可训练。
参考头只复制两个小线性头，Encoder仍共享并冻结，没有复制第二套Encoder。reference头随模型state_dict保存/加载。

|profile|状态参考|功率早停|功率选模|功率训练损失|
|---|---|---|---|---|
|epoch0|冻结预训练参考|原点级MSE，含epoch0|原宏rMAE|原加权MSE|
|safe|冻结预训练参考|逐户约束→最差风险→宏误差|同类约束优先|原加权MSE|
|robust|同上|同safe|同safe|cap域Huber + .01参考锚定|
|energy|同上|同safe|同safe|robust + .02连续窗口能量损失|

约束为原rMAE<=.10、SAE<=.30、R²>=0，不放宽；用户等权，不静默改为现场等权。SAE使用验证真实标签仅用于选策，推理不读取目标标签校准。
所有fit先评估epoch0。无验证时跳过Adapter训练；全部后续轮次不改善则恢复epoch0。账本记录epoch0_rank/best_rank/best_epoch/fallback_to_epoch0/reason；state_decision_frozen表示主动不微调状态，不是训练失败。

energy窗口为同用户、同日、无15分钟缺口的完整16点窗口（4小时），尾部不足窗口不补齐，不跨天/跨户/跨缺口；**不是完整自然日电量约束**。分母下限为每点0.01 cap，对近零能量窗防爆；窗口按用户等权。没有完整窗口则明确报错，改用robust，不静默关闭能量项。该权重是待验证初始值，不是由外层测试标签调得的最优值。
条件幅值网络、专家路由、Encoder解冻暂不加入；先做可归因的安全/损失实验。

### 10.2 本地测试与预检

已有data_v3快照不要重新复制。使用独立nilm_v3环境，保留原test_gpu不动：

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong conda environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py
if ($LASTEXITCODE -ne 0) { throw 'V3 tests failed; stop' }
python scripts/run_v3_group_oof.py --stage check --power-profile safe --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'V3 checks failed; stop' }
```

测试仅是功能/隔离验收，不证明真实泛化收益；新增嵌套Transformer小CPU测试可能比旧测试耗时。V1回归另切test_gpu运行，不能由V3测试替代。

### 10.3 分步实验，不建议直接跑全矩阵

先跑新safe关闭Adapter锚点，再跑safe启用；短输出根必须是新空目录/已有V3归属目录，不用V1 outputs根。
LOO返回码0表示全部验收通过，2可能表示计算完成但KPI未过；需要检查run_summary.json的process_exit_code和acceptance，不能将2一律当进程崩溃，也不能忽略真实非零process_exit_code。

```powershell
# 1. 同协议参考锚点，物理分组经确认后才加confirm-sites
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --no-adapters --data-root data_v3 --output-root D:/v3p0 --confirm-sites --include-oof
$Code=$LASTEXITCODE
Write-Host "Reference exit code: $Code; inspect run_summary.json"
# 确认过程完成和数据完整后，分别执行下一条，不盲目串联所有训练。

# 2. 安全功率微调
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --data-root data_v3 --output-root D:/v3p1 --confirm-sites --include-oof
$Code=$LASTEXITCODE
Write-Host "Safe exit code: $Code; inspect run_summary.json"

# 3. 粘贴各自实际生成的带时间戳运行目录，不是上一级输出根
$ReferenceRun = Read-Host 'Full reference run directory'
$SafeRun = Read-Host 'Full safe run directory'
python scripts/compare_v3_power_runs.py --reference "$ReferenceRun" --candidate "$SafeRun"
if ($LASTEXITCODE -ne 0) { throw 'State/reference equivalence failed; stop and retain both runs' }
```

请粘贴包含runtime_base.yaml/run_summary.json的实际运行目录。比较工具检查同折划分/cap/特征、内层逐点state_raw_power/probability、状态策略、外层逐点参考功率和pred_state，并检查混淆矩阵。任何不同先定位，不通过放宽tolerance或删除困难户绕过。
对“旧A/V1四个内层差异”不能宣称已定位根因；新测试/缓存用于复查，历史结果仍保留。

需要分解回退与选模收益时，另做epoch0消融；safe流程正确后再做robust，最后energy：

```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile epoch0 --data-root data_v3 --output-root D:/v3pe0 --confirm-sites --include-oof
python scripts/run_v3_group_oof.py --stage loo --power-profile robust --data-root data_v3 --output-root D:/v3pr --confirm-sites --include-oof
python scripts/run_v3_group_oof.py --stage loo --power-profile energy --data-root data_v3 --output-root D:/v3pn --confirm-sites --include-oof
```

以上每条是**分别执行的实验**，每条都需单独检查进程状态/验收与状态保持，不能无检查连续晋级。不同profile/代码版本不用旧resume目录；resume现在会拒绝运行源码hash变化。旧run保持原样。

### 10.4 final及未达标拦截

只有本地测试和OOF结果审查后才选定profile做final；不能由外层测试逐户选择profile/阈值后仍称盲测。例如候选safe：

```powershell
python scripts/run_v3_group_oof.py --stage final --power-profile safe --data-root data_v3 --output-root D:/v3pf --confirm-sites --include-oof
```

检查final meta.json里group_oof_policy.power_release_status：
- eligible_inner_only：仅内层功率约束合格，不代表外层/独立盲测已通过；
- not_qualified：全部候选中选出的相对最好者仍未满足全部内层功率门槛。

新约束选模包为not_qualified时，普通推理默认拒绝。确需研究回放可在原固定包推理命令中显式增加`--allow-unqualified-power`，只用于回放，不是生产放行，不改变任何阈值。旧legacy包仍沿原路径；不能以研究开关绕过正式验收。

### 10.5 产物回收与预期

- 回收每个run的ZIP、run_summary.json、environment.json、runtime_base.yaml、time_filters/site_map、完整training.log。
- 新OOF字段：raw_power为优化功率，state_raw_power为只读参考功率；内层状态选策只读后者，功率选策只读前者。
- 新state_reference_predictions.csv保留外层逐点参考/优化功率和状态。--include-oof将原本默认不打包的逐点内层缓存加入ZIP，可能很大并包含标签，请按数据权限保存传递。模型权重仍不打进ZIP；完整固定模型另外保存models目录及meta。
- 对照固定Transformer、固定Ridge和实际选模的rMAE/SAE/R²；报告每户、最差户、on/off/功率段偏差、epoch0回退比例。不能只汇报宏均值。
- 预期是“可能回退、不强制声称收益”。状态一致、loss下降、进程完成都不代表功率达标。既有PC-Home外层已用于诊断，最终改善结论仍需新独立数据。

## 11. 分阶段功率研发：D0 → D1 → D2 → Q（模式B）

### 11.1 范围与数据权限

完整专题见REPORT_TEST.md“暂不启用内层嵌套”和“分阶段研发实现”两节。

新增`--development d0|d1|d2`，只能配`--stage loo`及非legacy的power-profile：

|阶段|行为|每候选TF fit数|
|---|---|---:|
|D0|明确指定一个开发留组；其余活跃组训练，训练池内部仍按原整日规则验证|1|
|D1|明确指定多个、但非全部开发留组，逐组单层训练|所选组数|
|D2|所有活跃组单层LOO|活跃组数|
|Q|不传development，恢复原safe/robust/energy完整嵌套|G×G；10组时100|

**D0是单次跨组开发实验，额外报告训练池内日期验证，不是纯训练集拟合。** 开发留组标签仅用于该折评分，不用于该折fit/早停。D1/D2为交叉开发评估：某折开发组可以在其它折用于训练；若要全程不参与研发，使用`--reserved-groups`。保留组从所有研发fit、预处理和输入hash中排除（可以扫描目录/文件名作合法性检查，不读其CSV内容）。活跃组至少3组。所有分组在看结果前确定，不按已知难户逐户硬编码。

D0/D1/D2均：
- 不运行build_oof和阈值/校准网格搜索，不走legacy自动融合/统一选模；固定identity功率（gain1/offset0/nonnegative），Ridge/Transformer并列评分，无测试标签择优。
- 保留原预训练早停、Adapter epoch0/约束早停和同折预训练reference。无Adapter时当然不执行Adapter训练。profile仅改变已有损失/适配配置，数据/特征/倍率不变。
- 输出train、validation_model/calibration/policy、development分别统计。验证集参与过早停或校准分区角色，不能当独立测试；模型验证为空明确失败。
- 状态只给固定reference_power≥on_thr的诊断及概率，无后处理/状态选策；不是原线上部署F1，不承诺跨划分历史F1不变。off/on应核对同折reference功率、概率、pred_state、身份hash和日期划分。
- 明确research_only，不生成pkl部署权重、不产生separate_acceptance或eligible_inner_only。退出0仅表示研发执行完成，run_summary.passed保持false。普通推理即使传研究override也拒绝此类产物。

### 11.2 更新、检查与本地测试

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_power_development.py
if ($LASTEXITCODE -ne 0) { throw 'V3 tests failed; stop' }
python scripts/run_v3_group_oof.py --stage check --power-profile safe --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'V3 check failed; stop' }
# 查看group ID；不要把user key误当group ID。
python -c "import json; s=json.load(open('configs/v3_11_site_groups.json',encoding='utf-8')); print('\n'.join(sorted(set(s['site_groups'].values()))))"
$G0 = Read-Host '输入预先指定的D0开发group ID'
# 可先验证计划，不创建run、不训练。
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --development d0 --dev-groups $G0 --no-adapters --data-root data_v3 --output-root outputs_v3/dev0_off --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Development plan invalid' }
```

本轮代理未运行pytest/训练/推理；用户先测试、计划检查再训练。下面均可能耗时，分段执行，不一次粘贴全部启动。

### 11.3 D0配对

```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --development d0 --dev-groups $G0 --no-adapters --data-root data_v3 --output-root outputs_v3/dev0_off --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'D0 off execution failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --development d0 --dev-groups $G0 --data-root data_v3 --output-root outputs_v3/dev0_on --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'D0 on execution failed' }
```

off/on仍各自预训练（未实现共享快照加速），相同预训练配置/种子/输入用于身份对照。重点看development_metrics_by_user.csv和transformer_adapter_training.json：相对epoch0/无适配的验证改善、是否仅训练集改善、SAE方向、最差户；不只看平均值。要在多个loss间比较，复制命令将profile换robust/energy及独立output-root，保持相同开发组。energy仍要求完整连续窗，无窗失败，不偷偷退化为其它目标。

若要保留一组完全不参与研发，每条D0/D1/D2命令都加同一`--reserved-groups <预先确定ID>`（实际替换，勿原样输入），不能与dev-groups重叠。D0任务并不自动预留其它组；不加此参数则除该折开发组外均用于训练。

### 11.4 D1/D2与完整Q

```powershell
$G1 = Read-Host '输入另一个预先指定的开发group ID（不同于G0）'
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --development d1 --dev-groups $G0 $G1 --data-root data_v3 --output-root outputs_v3/dev1_on --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'D1 execution failed' }
# 候选基本冻结后，再做全部活跃组单层开发LOO。
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --development d2 --data-root data_v3 --output-root outputs_v3/dev2_on --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'D2 execution failed' }
```

每阶段仍需对应no-adapters对照；若D0没有改善先诊断，不必机械执行到D2。重复使用开发组不会形成独立盲测。开发汇总按用户-折等权，训练/验证用户在多折会重复，不能当新增独立户数。

定稿后恢复Q：**去掉development/dev-groups/reserved-groups**，选择正式完整配置/原现场分组，新的输出根；不把原研究目录resume成正式目录。

```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile safe --no-adapters --data-root data_v3 --output-root outputs_v3/qualified_off --confirm-sites --include-oof
# 完成并检查退出码、run_summary及逐户验收，再独立运行启用Adapter版（去no-adapters、新输出根）。
# Q退出2可表示任务执行完成但验收未通过，不等于崩溃；保留全部结果。
```

Q之后final命令沿用第10节，final仍不是独立验收。本机/另一台机器的已见数据不因重新运行恢复为盲测，最终需独立时间/现场。

### 11.5 产物、比较、回收与断点

run根有runtime_base.yaml、input_manifest.json（活跃CSV SHA256/组角色）、environment.json、site_map.json和training.log。artifacts/folds下有：
- development_manifest.json / meta.json：每折训练/开发用户、research_only、identity配置；
- development_metrics_by_user.csv / development_summary.json：逐户与分split宏指标；
- dev_hold_*/development_predictions.csv：逐点truth/raw_power/reference_power/probability/pred_state与分区；
- 每折meta日期划分、caps、training_models、transformer_fit_identity.json及Adapter账本。

ZIP默认含汇总/身份/manifest，逐点需include-oof，永不打包模型权重。**compare_v3_power_runs.py针对嵌套OOF，不适用于本研发格式**；此处使用下面的专用脚本，失败应停止扩展实验：

```powershell
$Off = Read-Host '输入D0 off具体时间戳run目录'
$On = Read-Host '输入D0 on具体时间戳run目录'
python scripts/compare_v3_development.py "$Off" "$On"
if ($LASTEXITCODE -ne 0) { throw 'Development paired identity/reference comparison failed' }
```

断点恢复沿用相同全部参数加--resume具体run，不能改stage/profile/组/源码/数据（新版本修改源码后旧run不应resume）。研究模式输入内容hash改变会拒绝。当前仅完整fold级恢复，不是epoch级。回收两组ZIP、比较结果、pytest汇总；仅据真实记录下结论。

研发监督配置约束：当前pooled调用链通过`user_balanced=true`构造Transformer真实状态标签；研发要求同时启用`state_head_enabled=true`。四个正式功率profile已包含这两项，自定义配置不得省略；研发入口会提前拒绝。测试夹具同样必须配置，不能通过关闭Adapter真实标签保护绕过。

## 12. P0目标尺度与同step能量：新增显式profile（模式B）

上述优化分析第1–9点已完整保留在REPORT_TEST.md“D0之后功率达标优化路线”专题，本节给新增代码的真实执行方法。旧safe/robust/energy不改名、不覆盖；新增：

|profile|适配点目标|anchor系数|energy系数|能量更新|
|---|---|---:|---:|---|
|cap_mse|cap域MSE|0|0|关闭|
|norm_huber|Huber_delta(cap_error)/delta，delta=.05|0|0|关闭|
|joint_energy|同norm_huber|0|.02|与point/anchor同一次backward与Adam.step|

三个配置均`power_objective_audit=true`、冻结reference状态、原约束早停。数据/特征/窗口/预训练超参/lr/epoch上限不变；只在功率适配阶段应用新目标。预训练仍原联合目标，不把P0宣称为重写预训练。旧robust为未归一化Huber+.01anchor，旧energy保留独立能量step；不能与新目标混称相同实验。

### 12.1 数学口径与能量采样
- 模型输出和target在z域；先用各折预训练记录的mean/std还原到cap域，再算cap_mse或normalized Huber。normalized Huber外侧误差梯度幅度为1（再乘用户权重/链式std），内侧为e/delta；并非与MSE所有区间梯度相等。
- anchor为固定epoch0预测的cap域weighted MSE。新profile默认0以分离损失形状/能量影响；实现保留非零系数能力。账本即使系数0也报告其raw偏移/梯度，weighted值为0，不用错误幅值作强制真值。
- joint_energy：每个点minibatch独立均匀有放回采样`max(1,batch_size//window_length)`个完整窗；按窗口所属用户做全局逆频率权重，期望用户等权。每次只做一次总loss.backward/optimizer.step，不添加独立energy更新；一个epoch不保证每个窗都被采到。
- 能量窗来自原训练样本上下文，同用户/同日/15min连续、非重叠完整16点窗，不跨缺口。正值预测用clamp_min(0)；残差除以max(abs(sum真值),floor×16)，floor=.01cap/点，SmoothL1后按用户窗口权重平均。不是完整自然日电量约束，不保证部署SAE必然达标。
- train无完整窗明确失败，不默默禁用energy。模型验证无完整窗则`energy_available=false,total=null`，不能当能量loss为0；约束排名仍按全部逐点验证。原验证排名/epoch0回退不改，无验证不执行优化。

### 12.2 账本：完整目标与梯度，不是minibatch范数平均

仍输出transformer_adapter_training.json，新增schema=`v3_power_objective/1`。power任务包含：
- epoch0_train_objective / epoch0_validation_objective；
- history[].train_objective / validation_objective；
- selected_train_objective / selected_validation_objective（恢复最佳权重后重新审计）；
- raw/weighted point、anchor、energy、total、完整窗数与audit_seconds；
- 训练全数据各raw/weighted项梯度L2及总目标梯度L2；先按全数据均值权重累加各参数梯度，再求范数，**总范数不是各项范数相加**；
- train/validation每户cap域rMAE/SAE/R²/带符号偏差、truth/cap分档误差和负输出占比；分档只作训练后诊断，不作部署路由；
- online_raw/train_loss是更新途中采样平均；train_objective是在epoch末固定权重上全量重算，两者不能混用；
- objective.optimizer_steps及每epoch steps/optimization_seconds，校验没有额外energy step。

训练样本权重沿用原训练权重；验证objective显式按用户等权，仅用于审计，权重选择仍用原逐户约束rank。梯度审计是训练集诊断；不对验证目标做梯度训练。梯度以CPU float64累加，兼容CPU/CUDA/MPS，但会引入拷贝和额外前向/求导开销。每epoch全量审计比旧safe慢，先D0，不先100-fit。旧profile不开启这笔审计成本。

### 12.3 本地验证与D0消融

沿用第11节nilm_v3环境变量。先测试，**代理未代跑**：

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_power_development.py tests/test_v3_audited_power.py
if ($LASTEXITCODE -ne 0) { throw 'V3 P0 tests failed; stop' }
python scripts/run_v3_group_oof.py --stage check --power-profile cap_mse --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'P0 source/site checks failed' }
# 保持此前已经预先确定的同一D0组，不按新结果更换组/挑种子。
$G0 = Read-Host '输入一个原D0开发group ID'
python scripts/run_v3_group_oof.py --stage loo --power-profile cap_mse --development d0 --dev-groups $G0 --data-root data_v3 --output-root outputs_v3/p0_cap --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'P0 plan invalid' }
```

逐条执行，每次检查账本后决定下一项，不并发争抢GPU：

```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile cap_mse --development d0 --dev-groups $G0 --no-adapters --data-root data_v3 --output-root outputs_v3/p0_off --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'P0 off execution failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile cap_mse --development d0 --dev-groups $G0 --data-root data_v3 --output-root outputs_v3/p0_cap --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'P0 cap execution failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile norm_huber --development d0 --dev-groups $G0 --data-root data_v3 --output-root outputs_v3/p0_huber --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'P0 Huber execution failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile joint_energy --development d0 --dev-groups $G0 --data-root data_v3 --output-root outputs_v3/p0_joint --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'P0 joint energy execution failed' }
```

不要将已有旧源码D0的包直接当新版本配对参照；新off不进行适配，因此没有新增Adapter目标账本，on的epoch0审计给出对应基线目标。用compare_v3_development.py将新off分别与cap/huber/joint的具体时间戳run目录比较，核对输入、预训练身份和reference；跨profile预训练应保持相同，但以实际hash为准，不假定同seed足够。新的研究数据继续research_only、不导出权重。

预期：新账本字段齐全且有限；epoch0 anchor接近0；系数为0的weighted项为0；joint每epoch步数=ceil(N_train/batch_size)，无多一轮energy step。若最佳epoch0，selected训练/验证目标应回到epoch0（允许浮点误差）；所有reference参数/概率/决策保持。**不预设功率收益，验证未改善必须回退。**

回收off/cap/huber/joint ZIP、配对比较输出、五份pytest汇总。优先看validation_model rank/失败户/能量偏差与高段，不根据870开发指标挑中间epoch。候选有效后才D1/D2/Q，方法同第11节；最终逐户门槛不变。本次修改源码，旧run不要强行resume，使用新输出根。

## 13. D1下一步：P0四方案同组配对（safe D1之后）

目的：核验P0各目标在原870/709两组上的行为；不是新增盲测、不预设收益，不启动D2/Q。使用现有默认超参数/seed，不按这两户标签改系数。四方案各两折，共8次预训练；未实现共享预训练缓存。逐项串行执行，审计增加耗时，不能按旧safe耗时保证完成时间。输入数据/配置与源码在四轮间保持不变；不用旧run resume。

### 13.1 环境、测试与四份计划（PowerShell，仓库根目录）
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed; do not reset local work' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_power_development.py tests/test_v3_audited_power.py
if ($LASTEXITCODE -ne 0) { throw 'V3 tests failed; stop' }

# 固定原safe D1两组；这是group ID，不是用户编号。
$Groups = @('4200008003791', '4200904707304')
$Profiles = @('cap_mse', 'cap_mse', 'norm_huber', 'joint_energy')
$Names = @('off', 'cap', 'huber', 'joint')
# 新批次根目录，避免误取旧产物；后续各段在同一PowerShell窗口执行。
$Batch = Join-Path 'outputs_v3' ('p0_d1_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $Batch -ErrorAction Stop | Out-Null
Set-Content -Path (Join-Path $Batch 'protocol.txt') -Value 'D1 groups=4200008003791,4200904707304; off/cap/huber/joint; default hyperparameters; research only'
git rev-parse HEAD | Set-Content -Path (Join-Path $Batch 'git_commit.txt')
for ($i=0; $i -lt 4; $i++) {
    python scripts/run_v3_group_oof.py --stage check --power-profile $Profiles[$i] --data-root data_v3 --confirm-sites
    if ($LASTEXITCODE -ne 0) { throw "Check failed: $($Names[$i])" }
    $Extra = @()
    if ($i -eq 0) { $Extra = @('--no-adapters') }
    python scripts/run_v3_group_oof.py --stage loo --power-profile $Profiles[$i] --development d1 --dev-groups $Groups --data-root data_v3 --output-root (Join-Path $Batch $Names[$i]) --confirm-sites --plan-only @Extra
    if ($LASTEXITCODE -ne 0) { throw "Plan failed: $($Names[$i])" }
}
Write-Host "Batch directory: $Batch"
```

先确认四个plan均为相同两折，单折训练10户/9组、开发1户；712与828同组。这里与原实录一致，不额外增加reserved-groups；若要改变保留协议，必须四方案统一重定计划，不在中途变更。

### 13.2 串行训练与配对检查
以下循环逐轮运行，off成功后才运行候选；任一训练或比较失败立即停。不要同时在另一终端改源码、输入或启动同GPU训练。
```powershell
$Runs = @{}
for ($i=0; $i -lt 4; $i++) {
    $Root = Join-Path $Batch $Names[$i]
    $Extra = @()
    if ($i -eq 0) { $Extra = @('--no-adapters') }
    python scripts/run_v3_group_oof.py --stage loo --power-profile $Profiles[$i] --development d1 --dev-groups $Groups --data-root data_v3 --output-root $Root --confirm-sites --include-oof @Extra
    if ($LASTEXITCODE -ne 0) { throw "Execution failed: $($Names[$i]); stop and return logs" }
    # 此批次每个root只有一个新run，避免按时间猜目录。
    $Candidates = @(Get-ChildItem -Path $Root -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'artifacts/folds/development_manifest.json') })
    if ($Candidates.Count -ne 1) { throw "Expected one completed run under $Root" }
    $Runs[$Names[$i]] = $Candidates[0].FullName
    if ($i -gt 0) {
        python scripts/compare_v3_development.py $Runs['off'] $Runs[$Names[$i]] 2>&1 | Tee-Object -FilePath (Join-Path $Batch ("compare_" + $Names[$i] + '.log'))
        if ($LASTEXITCODE -ne 0) { throw "Reference pairing failed: $($Names[$i]); do not interpret gains" }
    }
}
Write-Host "Completed research batch: $Batch"
Get-ChildItem -Path $Batch -Recurse -Filter '*.zip' | Select-Object FullName,Length
```

预期：每方案manifest均mode=d1、相同两组；off无适配账本，cap/huber/joint保留epoch0/历轮/selected审计；joint同step无额外energy更新；三个compare均reference_comparison_passed=true。运行成功不等于passed=true；research_only仍不放行部署。若回退epoch0，也应原样回收，不挑别的epoch或改组重跑。

### 13.3 回收与判读
回收四个新run生成的ZIP（三个候选不可漏）、compare_cap/huber/joint.log和pytest汇总。可将四ZIP分别放到`output_tmp/PC-Company/v3_development/p0_d1_off`、`p0_d1_cap`、`p0_d1_huber`、`p0_d1_joint`目录，每目录仅该批一个ZIP。不要覆盖既有p0_* D0或dev1_on包。

下一轮按fold分别核验reference/输入身份、验证rank与逐户约束、开发功率/方向/分段、目标与梯度/步数。只读D0脚本analyze_v3_p0_results.py及safe D1脚本analyze_v3_d1_results.py目前都有固定输入约定，**不要直接拿它们读取这批四方案D1并当完整配对分析**；回收后用fold-aware四方案审计。逐户功率门槛rMAE≤.10、SAE≤.30、R²≥0不变；状态reference不等部署F1，不能按开发户选模型/阈值。代理本轮只核对CLI/文档，未执行pytest/训练/推理。

### 13.4 配对identity mismatch时：保全产物、只读定位，不先重训
若训练已输出ZIP，随后compare报`Pretraining identity mismatch`，表示该折预训练身份不一致，不是训练子进程失败。停止后续候选，不能忽略比较或放宽hash容差。更新后的比较器会打印具体差异字段（off/on值），仍严格失败；仅为诊断增强，没有修改模型或随机性策略。

以下针对用户已回报的两个run，**不执行训练**：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$Off = 'outputs_v3/p0_d1_20261215_104957/off/20261215_105236_loo_cap_mse_no_adapters_dev_d1'
$Cap = 'outputs_v3/p0_d1_20261215_104957/cap/20261215_105508_loo_cap_mse_dev_d1'
# 预期仍exit 1，但会给出差异字段；保留完整输出，不继续训练循环。
python scripts/compare_v3_development.py $Off $Cap
$PairExit = $LASTEXITCODE
Write-Host "Pair comparison exit code: $PairExit"
```
回收上面完整差异输出和这两个run的ZIP（无需重训/改倍率）。若train_x/train_y/val_x/val_y/sample_weights或y_mean/y_std不同，先查输入/预处理/样本顺序；若它们相同而backbone/head hash不同，再查预训练随机性/设备算子/跨折状态，不能仅凭GPU型号认定根因。此前折通过不等于后续折通过；当前比较器首个失败即停止，不推断其它未核验项。

用户贴出的循环还漏了`$Root = Join-Path $Batch $Names[$i]`；实际日志off/cap目录不同，说明粘贴内容与实际执行或变量设置可能不完整。今后重启实验时应使用13.2完整循环，不依赖旧窗口遗留$Root；但这处文本缺行不能单独解释当前身份差异。诊断后若需要改训练实现，off和候选必须新批次同源重跑，不能与旧off拼接。

## 14. D1共享冻结预训练快照（显式启用，模式B）

### 14.1 实现边界
解决独立预训练导致off/on底座不一致，**不宣称已经修复功率泛化**。仅新development LOO支持；默认不启用，不影响V1/V2/旧V3配置。off用write每折预训练一次，三个候选用read只加载共享预训练参数，之后照常执行各自的适配、验证选模和epoch0回退。两组总预训练由8次降为2次（不保证总耗时按同比例降低）。

key包含V3 runtime源码、PyTorch/NumPy版本、设备、预训练相关params、特征顺序、实际train/validation输入/连续段边界/标签/权重/标准化统计与共享初始化hash；只排除适配阶段power_*/adapter_*、adapters_enabled、freeze_state_decision及快照控制参数。只使用训练池和validation_model数据，不接触开发标签。当前排除项只适用于既有预训练实现；未来若预训练开始使用这些参数，必须同步修订key协议。

read缺文件/数据改变/key改变/状态摘要错误/shape或dtype错误一律报错，**不会偷偷重新预训练**。write拒绝覆盖同key文件；目录必须新建、串行运行，不跨版本resume。快照仅存shared backbone/power/state head的CPU张量，不含Adapter/reference/优化器/模型对象；以weights_only=True加载，随后捕获各自固定reference。快照只信任本机生成文件，不从未知来源下载使用。

快照放outputs_v3内，不入Git、不进入ZIP。ZIP新增transformer_pretraining_snapshot.json回执（key/mode/state_hash/pretraining_skipped），仍research_only不导出部署权重。回执的write/read不同是预期；原transformer_fit_identity.json及reference比较必须完全通过，不降低门槛。

### 14.2 本地测试（仓库根目录PowerShell）
代理仅AST/命名空间/V1 hash/diff静态检查，以下pytest与模型执行由用户本地完成：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_power_development.py tests/test_v3_audited_power.py tests/test_v3_pretraining_snapshot.py
if ($LASTEXITCODE -ne 0) { throw 'V3 snapshot tests failed; stop and return full log' }
```
新增测试覆盖共享底座读取后身份/预测一致、read禁止预训练Adam更新（隔离适配）、改变输入时缺key拒绝、禁止覆盖、错误key/损坏状态拒绝及非法CLI。测试通过不等于真实GPU两折已经通过。

### 14.3 新批次四方案D1（不要接旧off，以下在同一窗口执行）
```powershell
$Groups = @('4200008003791', '4200904707304')
$Profiles = @('cap_mse', 'cap_mse', 'norm_huber', 'joint_energy')
$Names = @('off', 'cap', 'huber', 'joint')
$Batch = Join-Path 'outputs_v3' ('p0_d1_shared_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $Batch -ErrorAction Stop | Out-Null
$Snapshot = Join-Path $Batch 'frozen_pretraining'
$Runs = @{}
# 先完成所有check与plan，计划应各两折、单折训练10户/9组。
for ($i=0; $i -lt 4; $i++) {
    $Mode = 'read'
    $Extra = @()
    if ($i -eq 0) { $Mode = 'write'; $Extra = @('--no-adapters') }
    python scripts/run_v3_group_oof.py --stage check --power-profile $Profiles[$i] --data-root data_v3 --confirm-sites
    if ($LASTEXITCODE -ne 0) { throw "Check failed: $($Names[$i])" }
    python scripts/run_v3_group_oof.py --stage loo --power-profile $Profiles[$i] --development d1 --dev-groups $Groups --data-root data_v3 --output-root (Join-Path $Batch $Names[$i]) --pretraining-snapshot-root $Snapshot --pretraining-snapshot-mode $Mode --confirm-sites --plan-only @Extra
    if ($LASTEXITCODE -ne 0) { throw "Plan failed: $($Names[$i])" }
}
# 四轮间不要改源码/输入/参数，勿并发。
for ($i=0; $i -lt 4; $i++) {
    $Root = Join-Path $Batch $Names[$i]
    $Mode = 'read'
    $Extra = @()
    if ($i -eq 0) { $Mode = 'write'; $Extra = @('--no-adapters') }
    python scripts/run_v3_group_oof.py --stage loo --power-profile $Profiles[$i] --development d1 --dev-groups $Groups --data-root data_v3 --output-root $Root --pretraining-snapshot-root $Snapshot --pretraining-snapshot-mode $Mode --confirm-sites --include-oof @Extra
    if ($LASTEXITCODE -ne 0) { throw "Execution failed: $($Names[$i]); preserve files and return log" }
    $Candidates = @(Get-ChildItem -Path $Root -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'artifacts/folds/development_manifest.json') })
    if ($Candidates.Count -ne 1) { throw "Expected one run under $Root" }
    $Runs[$Names[$i]] = $Candidates[0].FullName
    if ($i -gt 0) {
        python scripts/compare_v3_development.py $Runs['off'] $Runs[$Names[$i]] 2>&1 | Tee-Object -FilePath (Join-Path $Batch ("compare_" + $Names[$i] + '.log'))
        if ($LASTEXITCODE -ne 0) { throw "Reference pairing failed: $($Names[$i]); stop" }
    }
}
# 只有整个循环无异常完成才能称配对完成；报错后不要手动执行此行代替验收。
Write-Host "Shared-snapshot paired batch complete: $Batch"
Get-ChildItem -Path $Batch -Recurse -Filter '*.zip' | Select-Object FullName,Length
```

预期：每折off回执mode=write、skipped=false；候选mode=read、skipped=true；同折key/state_hash相同；原身份/reference三个compare都通过2折147468行。read运行变快不代表功率改进；验证无改善仍允许回退。若缺快照/不一致，保全原批次及日志，不改key、不绕过检查，也不拿旧off拼接。

回收六文件测试汇总、四ZIP和三个compare日志；放`output_tmp/PC-Company/v3_development/p0_d1_shared/{off,cap,huber,joint}`，不覆盖旧p0_d1，**不要上传frozen_pretraining权重目录**。完整ZIP中的回执足以初步核验复用身份。随后只读：
```powershell
python scripts/analyze_v3_p0_d1_results.py --root output_tmp/PC-Company/v3_development/p0_d1_shared --out reports/PC_Company_P0_D1_shared
```
该脚本会记录而非掩盖配对失败，exit0仅表示分析完成，必须检查三个reference_comparison_passed。只在配对合格后解释功率适配净收益；仍不根据开发709/870选阈值/seed/epoch，不自动扩大D2/Q或部署。

## 15. 训练池留组选择 + 有界条件残差（研究功能，模式B）

### 15.1 新功能及边界
新增`conditional_residual` profile及`--training-selection-groups`。目标是纠正“已见户日期验证改善≠跨组泛化改善”的选策风险，并研究部署可见条件幅值残差；**未声称已达标**，默认旧流程/V1/V2不变，不提供正式推理/部署权重。

每个外层开发折执行：
1. 仅在外层训练池中按预先声明组留出，每个内部组分别重训off、同底座residual；该内部组全时段不参与预训练、适配或适配epoch选择。内部fit只收到fit+内部held的pre子集，外层开发用户数据不传给这些refit。
2. 每对共享预训练快照，检查identity/固定reference/上下文；以内部held各用户功率约束rank汇总比较off与residual，仅严格改善选residual，平局保留off。
3. 将选择写入training_group_selection.json，**在外层fit前冻结选择**。随后全外层训练池预训练off；若已选residual则加载同底座再适配，最后只导出所选方案外层结果。外层底座off和内部候选证据都保留在ZIP，不按外层指标改选。

**两级职责不同**：残差epoch仍由fit用户的validation_model日期选/epoch0回退；候选off/residual由未见内部组选择。不是每epoch都做内部留组重训，不是完整Q或正式验收；少数内部组也不能代表全部未知组。

条件残差公式：`p_z = frozen_head(h) + 0.1*tanh(MLP([h, x_last, p_base_z])) / y_std`。输入仅冻结Encoder表征、标准化当前输入特征和底座预测；无用户ID、无真实目标/开关标签/未来窗作为推理条件。最终线性层零初始化；cap域预测变化绝对值≤0.1cap（输出非负截断不扩大差值）。不预设只能向上或向下修正。

仅训练小残差MLP，冻结Encoder、原功率head、原power_adapter、state与reference；cap-normalized Huber delta=.05、anchor=.1、energy=0，限制=.1cap，其他预训练/适配默认设置不改。这是一个预注册新候选组合，不能从结果区分结构与anchor各自贡献，后续若研究anchor应再单变量对照。残差不取代状态路径，不允许依据开发标签调幅度或阈值。

### 15.2 本地测试与检查
PowerShell仓库根目录：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_power_development.py tests/test_v3_audited_power.py tests/test_v3_pretraining_snapshot.py tests/test_v3_training_group_selection.py
if ($LASTEXITCODE -ne 0) { throw 'V3 selection/residual tests failed; stop and return full log' }
python scripts/run_v3_group_oof.py --stage check --power-profile conditional_residual --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'Source/data/site check failed' }
```
新测试覆盖同组不拆分、外层组拒绝进入selection、平局off、约束优先、改变外层truth不改变模拟选择、外层fit之前决策已落盘、零初始化/残差上界/状态不变、残差优化冻结其它参数、非法CLI。模式B代理仅静态检查，没有代跑pytest或真实训练，不给虚构通过数量。

### 15.3 先D0验证实现（新目录，不接旧快照）
以下按组ID字典序预先取两个非709/870组，仅为固定小规模研发协议，不按性能挑组；沿用已确认配置分组，不重新解释编号物理含义。两组声明后不要根据结果更换。变量和命令在同一窗口运行。
```powershell
$G0 = '4200904707304'
$DevGroups = @('4200008003791','4200904707304')
$Site = Get-Content configs/v3_11_site_groups.json -Raw -Encoding UTF8 | ConvertFrom-Json
$AllGroups = @($Site.site_groups.PSObject.Properties.Value | Sort-Object -Unique)
$Selection = @($AllGroups | Where-Object { $_ -notin $DevGroups } | Select-Object -First 2)
if ($Selection.Count -ne 2) { throw 'Need two predefined internal selection groups' }
Write-Host "Internal selection groups: $Selection"
$Root = Join-Path 'outputs_v3' ('selected_residual_d0_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --data-root data_v3 --output-root $Root --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Selection plan invalid' }
```
预期最大fit sets=6：两个内部组×两候选+外层off+可能外层residual。实际5或6次fit、3次Transformer预训练；候选内部每轮保留审计，耗时大于原单折D0，不能按旧off估算。确认计划无外层/selection组交叉后：
```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --data-root data_v3 --output-root $Root --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'Selected D0 failed; stop, preserve output and return log' }
$Zips = @(Get-ChildItem -Path $Root -Filter '*.zip' -File)
if ($Zips.Count -ne 1) { throw 'Expected exactly one new selected D0 ZIP' }
python scripts/analyze_v3_selected_development.py $Zips[0].FullName --out reports/PC_Company_selected_D0
if ($LASTEXITCODE -ne 0) { throw 'Selection evidence audit failed' }
```
新复核脚本只读ZIP，校验SHA、训练/selection/外层角色、内部off/residual配对、held指标复算、按预注册rank重算选择、外层逐户指标。分析exit0不等功率达标；完整selected ZIP应有selection_scope=training_pool_groups_only、所选方案、内层证据与最终outer_fit/off参照。不要再用四profile分析脚本把内部fold误认为外层fold。

先回收D0一个ZIP、pytest与只读分析日志；保留原p0_d1_shared，不上传.pt缓存。建议目录`output_tmp/PC-Company/v3_development/selected_residual_d0`。若选off，这是验证协议拒绝残差候选的有效结果，不应换组/seed迫使其选residual。外层开发709仍是已见研发诊断，不能称盲测。

### 15.4 D1进入条件与命令
先核验D0实现/角色/配对证据，再决定是否扩两个开发组；不因709成绩好坏自动继续或改内部组。若批准扩组，沿用上述Selection变量，新root：
```powershell
$RootD1 = Join-Path 'outputs_v3' ('selected_residual_d1_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d1 --dev-groups $DevGroups --training-selection-groups $Selection --data-root data_v3 --output-root $RootD1 --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'D1 selection plan invalid' }
# 确认后单独执行，最多12次fit，6次预训练：
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d1 --dev-groups $DevGroups --training-selection-groups $Selection --data-root data_v3 --output-root $RootD1 --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'Selected D1 failed; stop' }
```
selection组必须属于每个外层训练池，CLI会拒绝与任何外层开发组重合、重复或未知组；此显式选择模式不支持d2（所有组轮流外层时无法存在共同固定selection组），不支持resume/正式LOO/final或外部snapshot flags。缓存由流程内部创建，新源码不要强行复用旧key。仍research_only、无部署权重，rMAE≤.10/SAE≤.30/R²≥0和独立状态验收门槛不变。

### 15.5 Windows快照写入FileNotFoundError（深层输出路径）
用户实录在off预训练epoch24结束后，publish打开`...selection/frozen_pretraining/<64位key>.pt`报Errno2。该完整文件路径超过传统Windows MAX_PATH；publish原本已创建父目录，因此不能简单解释成“忘建目录”。长路径兼容为主要嫌疑，不能仅凭日志排除权限、磁盘或外部删目录。

已修快照读写：Windows使用extended drive/UNC路径，torch.load通过Python文件句柄读取；write训练循环前先建目录并以同长度probe文件检验可写，失败提前停止，快照仍独占创建、不覆盖/不降级。此修复不统一转换全部CSV/ZIP路径，**本次重试同时使用短输出根**，不必改注册表。模型、seed、倍率、清洗、选组及门槛不改。

保留失败run，不resume（新源码改变snapshot key）。在仓库根目录新PowerShell窗口：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_snapshot_paths.py tests/test_v3_pretraining_snapshot.py tests/test_v3_training_group_selection.py
if ($LASTEXITCODE -ne 0) { throw 'Path/snapshot/selection tests failed; stop' }
# 新路径测试包含Windows实际>260字符文件写读；应在本机Windows执行该用例。
$G0 = '4200904707304'
$DevGroups = @('4200008003791','4200904707304')
$Site = Get-Content configs/v3_11_site_groups.json -Raw -Encoding UTF8 | ConvertFrom-Json
$AllGroups = @($Site.site_groups.PSObject.Properties.Value | Sort-Object -Unique)
$Selection = @($AllGroups | Where-Object { $_ -notin $DevGroups } | Select-Object -First 2)
if ($Selection.Count -ne 2) { throw 'Need two original internal groups' }
# 只改变输出位置，输入数据仍为当前仓库data_v3；目录需本机可写。
$Root = 'D:\nv3sr\' + (Get-Date -Format 'yyMMdd_HHmmss')
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --data-root data_v3 --output-root $Root --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --data-root data_v3 --output-root $Root --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'D0 failed; preserve output and return full training.log' }
$Zips = @(Get-ChildItem -Path $Root -Filter '*.zip' -File)
if ($Zips.Count -ne 1) { throw 'Expected one ZIP' }
python scripts/analyze_v3_selected_development.py $Zips[0].FullName --out reports/PC_Company_selected_D0
if ($LASTEXITCODE -ne 0) { throw 'Read-only evidence audit failed' }
```
回收pytest汇总、新ZIP/只读审计日志；若仍报路径错，回收完整异常及实际输出路径，不继续D1。缺列补0/无flash attention警告不是该堆栈的致命异常，不在本修复中擅自更改配置。代理未pytest/模型执行，仅静态核查。

## 16. 固定epoch候选由训练池留组选择（显式新协议，先D0）

### 16.1 为什么改变、改变了什么
selected D0的两个内部残差均先被fit日期验证回退为epoch0，留组选择只比较了零残差。新增`--selection-epochs 1 3`预注册模式：内部每个组比较off、epoch_1、epoch_3；所有候选共享对应off底座，分别从相同初始化/同seed优化到指定步数预算。不是从旧模型/外层成绩中挑checkpoint，不上传权重，不把内部held标签用于梯度、预训练或输入条件。

**新模式有意改变epoch选择职责，必须显式启用**：日期validation_model保留完整逐户目标/约束审计，但对fixed候选只诊断、不提前终止或回退；内部held组约束排名负责在off和固定非零候选之间选择。若没有候选严格胜过off仍选off；相同rank先off，再较短epoch。冻结选择后，外层全训练池重训底座，按所选固定预算适配，外层709/870只做诊断，不能用于改选或追加epoch。

不加`--selection-epochs`仍执行第15节原日期rank回退；safe/cap/Huber/joint默认行为不变。新模式没有保留“每个fit日期验证必不退化”的保证，而是将该职责改为训练池未见组选择+off候选保护；两者不能混称。状态/reference/Encoder/head冻结、±.1cap边界、原逐户门槛、研究不放行全部保持。不要将fixed模式自行改成部署路径。

每个内部候选固定训练e轮，独立从共享快照开始，不续接另一个候选，账本记录fixed_epoch/epoch_selection及全部日期验证轨迹。内部2组、epochs=[1,3]时：最多8次fit（2×3+2）、3次预训练；若最终off则7次fit。方案选择包括epoch本身，多个held标签反复试配方仍会过拟合，当前两个开发组也不是盲测。

### 16.2 本地验证测试
仓库根目录PowerShell，代理未代跑pytest/模型：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_snapshot_paths.py tests/test_v3_pretraining_snapshot.py tests/test_v3_training_group_selection.py tests/test_v3_checkpoint_selection.py tests/test_v3_audited_power.py tests/test_v3_power_development.py tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py
if ($LASTEXITCODE -ne 0) { throw 'V3 fixed-budget tests failed; stop and return full log' }
```
新增用例覆盖epoch集合合法性、off/较短epoch平局优先、日期排名人为变差时fixed仍完成声明预算而旧模式回退、内部候选齐全、外层truth扰动不改变所选epoch、最终refit预算一致及非法CLI前置拒绝。源码/fixture变化须先测试，不能据静态检查认定Windows已通过。

### 16.3 固定原组的小D0计划与运行（短根、新批次）
```powershell
$G0 = '4200904707304'
$DevGroups = @('4200008003791','4200904707304')
$Site = Get-Content configs/v3_11_site_groups.json -Raw -Encoding UTF8 | ConvertFrom-Json
$AllGroups = @($Site.site_groups.PSObject.Properties.Value | Sort-Object -Unique)
$Selection = @($AllGroups | Where-Object { $_ -notin $DevGroups } | Select-Object -First 2)
if ($Selection.Count -ne 2) { throw 'Need the two original internal groups' }
$Epochs = @(1,3)
$Root = 'D:\nv3ck\' + (Get-Date -Format 'yyMMdd_HHmmss')
Write-Host "Fixed selection groups=$Selection epochs=$Epochs"
python scripts/run_v3_group_oof.py --stage check --power-profile conditional_residual --data-root data_v3 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'Check failed' }
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --selection-epochs $Epochs --data-root data_v3 --output-root $Root --confirm-sites --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
```
核对内部组仍818/778、最大fit8、外层709没有进入内部fit或held；确认后：
```powershell
python scripts/run_v3_group_oof.py --stage loo --power-profile conditional_residual --development d0 --dev-groups $G0 --training-selection-groups $Selection --selection-epochs $Epochs --data-root data_v3 --output-root $Root --confirm-sites --include-oof
if ($LASTEXITCODE -ne 0) { throw 'Fixed-epoch D0 failed; preserve log and stop' }
$Zips = @(Get-ChildItem -Path $Root -Filter '*.zip' -File)
if ($Zips.Count -ne 1) { throw 'Expected one ZIP' }
python scripts/analyze_v3_selected_development.py $Zips[0].FullName --out reports/PC_Company_selected_checkpoint_D0
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint selection audit failed' }
```

预期：manifest/decision均声明selection_epochs=[1,3]，schema v2，内部四个非零候选均确实selected_epoch=e/history长度=e、scope=power_residual_only；配对、snapshot、边界和freeze检查通过。日期rank不一定改善且不是选中规则；若off胜出，不追加epoch/换seed迫使残差胜出。外层若选epoch_3，最终训练预算必须也是3，不能用外层日期/开发成绩再挑一次。

回收pytest完整汇总、一个新ZIP、只读分析日志，放`output_tmp/PC-Company/v3_development/selected_checkpoint_d0/`，不覆盖selected_residual_d0、不上传.pt。新增分析输出validation_users.csv与validation_failure_summary.csv记录epoch0/历轮/selected逐户退化及稳定失败频次；它们是日期验证诊断，不用于事后改外层模型。旧包也可用更新后的分析脚本重算诊断。审计exit0不等功率合格；不自动扩D1/Q/部署。

## 17. 条件表征单因素研发：latent_only（显式启用，非部署）

### 17.1 预注册假设与边界
上一批fixed候选真实完成预算但off严格胜出，无限幅饱和证据。接受该拒绝，不加epoch、不改seed/损失/限幅。新假设：原条件中的末时刻原始特征与base预测捷径可能带来跨组不稳定；**只屏蔽这两路，保留冻结Encoder最后时刻表征**，观察训练池held多组是否能严格胜off。该假设尚未被实录证实，不保证提高功率指标。

新增`--residual-condition latent_only`，原`full`为默认：
- full=`[detach(h),detach(x_last),detach(base)]`；latent_only=`[detach(h),zeros_like(x_last),zeros_like(base)]`。
- 使用零mask而非缩小MLP，维度、参数量、初始化RNG保持一致，只改变条件可用信息。Encoder/head/state/reference冻结，零初始化输出、±.1cap、Huber/.1anchor/energy0、epoch=[1,3]保持。
- CLI显式条件只允许新fixed-budget训练池选择development LOO；禁止final/正式LOO/resume/no-adapters。runtime配置、manifest、decision及候选ledger记录条件，分析器检查一致性，旧包缺字段视为full。
- 本轮不再只覆盖818/778：预声明将原两个开发组（709/870对应组）之外**全部8个训练池组**用于内部held，包含712/828的同组整体留出。外层仍只有原709组；870仍在训练池但不作为内部held，此约定避免按已见外层成绩选组。并未把870从训练中排除，不称其为保留盲测。
- 选择仍按逐户约束rank（不是按组平均，也不剔除失败户）。多组覆盖是评估协议扩展，不能把新旧批次差异直接归因为条件mask因果收益。当前只检验新候选是否胜过**本批共享底座off**；若需full与latent因果比较，须另行预注册同组/同底座配对实验，不拿历史两个held组包直接对比。
- 8组、3候选：最多26 fit / 9次预训练，off胜出25 fit；不是完整嵌套Q。不自动运行D1/D2/Q或部署，开发标签只诊断，off拒绝仍为有效结果。

### 17.2 本地测试（先全部通过）
在仓库根目录PowerShell执行；代理未代跑pytest/训练/推理：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_residual_condition.py tests/test_v3_snapshot_paths.py tests/test_v3_pretraining_snapshot.py tests/test_v3_training_group_selection.py tests/test_v3_checkpoint_selection.py tests/test_v3_audited_power.py tests/test_v3_power_development.py tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py
if ($LASTEXITCODE -ne 0) { throw 'V3 tests failed; stop and return complete log' }
```
检查没有Torch skip，回收完整通过/失败/skip汇总；新测试覆盖mask输入、同参数量/零初始化、冻结参数梯度与reference、边界、非法条件、CLI前置拒绝；fixed/default预算回退测试覆盖full/latent_only两种。通过只代表实现回归，不代表功率达标。

### 17.3 新短根D0计划（先核对，不续旧run）
```powershell
$G0 = '4200904707304'
$DevGroups = @('4200008003791','4200904707304')
$Site = Get-Content configs/v3_11_site_groups.json -Raw -Encoding UTF8 | ConvertFrom-Json
$AllGroups = @($Site.site_groups.PSObject.Properties.Value | Sort-Object -Unique)
$Selection = @($AllGroups | Where-Object { $_ -notin $DevGroups })
if ($Selection.Count -ne 8) { throw 'Unexpected site map; do not silently change protocol' }
$Epochs = @(1,3)
$Root = 'D:\nv3lc\' + (Get-Date -Format 'yyMMdd_HHmmss')
$PlanArgs = @('--stage','loo','--power-profile','conditional_residual','--development','d0','--dev-groups',$G0,'--training-selection-groups') + $Selection + @('--selection-epochs') + $Epochs + @('--residual-condition','latent_only','--data-root','data_v3','--output-root',$Root,'--confirm-sites')
Write-Host "Predeclared condition=latent_only held=$Selection epochs=$Epochs root=$Root"
python scripts/run_v3_group_oof.py @PlanArgs --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
```
核对：latent_only、8个内部held组、最大26 fit，709不进入任何内部fit/held，712/828不拆组。确认本机预算可承受后**再单独运行**：
```powershell
python scripts/run_v3_group_oof.py @PlanArgs --include-oof
if ($LASTEXITCODE -ne 0) { throw 'Run failed; preserve output/log and stop' }
$Zips = @(Get-ChildItem -Path $Root -Filter '*.zip' -File)
if ($Zips.Count -ne 1) { throw 'Expected one new ZIP' }
python scripts/analyze_v3_selected_development.py $Zips[0].FullName --out reports/PC_Company_selected_latent_D0
if ($LASTEXITCODE -ne 0) { throw 'Read-only evidence audit failed' }
```

先回收pytest汇总和plan日志；若运行，回收一个ZIP、审计日志到`output_tmp/PC-Company/v3_development/selected_latent_d0/`，不上传.pt、不覆盖历史包。审核SHA/角色/预算/条件声明/共享底座/reference/边界/冻结、全部held逐户结果及rank、外层结果。日期指标只是诊断，选中非零也不保证所有日期不退化。审计exit0不等功率或部署通过；逐户rMAE≤.10/SAE≤.30/R²≥0与独立部署F1严格>.90不变。

### 17.4 新条件测试state/reference严格比较失败
若33e7a9a测试显示1 failed / 132 passed，且失败为新测试`torch.equal(state, reference[1])`：旧夹具在计算reference后才冻结Encoder/head，两次前向梯度条件不同，可能触发Transformer不同计算路径。现已改为先冻结再计算两者，并加入冻结参数hash断言；保留严格相等，不改模型/门禁。

更新后先执行：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
# 沿用17.2的nilm_v3及环境变量
python -m pytest -q tests/test_v3_residual_condition.py
if ($LASTEXITCODE -ne 0) { throw 'Condition test failed; stop and return full log' }
```
再重跑17.2完整十文件；全部通过且无核心Torch skip后，才继续17.3。代理未代跑复测，不把132 passed视为全部通过；若失败仍在同处，回收完整堆栈及Torch版本后诊断，不直接改容差。

## 18. 独立功率Encoder：保护状态的表示层改造（研究入口，先测试）

### 18.1 根因与本次范围
此前81/81训练户-折功率通过，但内部未见组4/9，多个失败户以开机幅值错为主；底座按同户日期MSE+BCE早停，后续仅冻结底座调小MLP不能消除底座域依赖。目标是允许功率表示独立学习，而不是继续加epoch/松限幅。

本次新增显式profile `independent_encoder`，旧配置/default/state决策不改：
- 原`proj/pos/enc/head/state_head/reference_*`整体冻结；**深拷贝**独立`power_tower`（proj/pos/enc/head），仅功率tower获得梯度。不是复制Python引用，也不是解冻原Encoder。
- 在off预训练或snapshot读取**完成后**，将原底座参数同步到tower；初始化不消耗额外RNG，防止改变原状态预训练序列。tower不参与原预训练/状态BCE。
- 输出为`base + .1*tanh((tower-base)*y_std/.1)/y_std`（z域），即cap域±.1有界修正。新容量来自可训练Encoder，不是放宽信任域。初始tower与base一致；训练后可学习独立功率时序表示。Huber、anchor.1、energy0、预算[1,3]保持，不同时改目标/特征/种子。
- 本次**没有**把data87塞入共享特征矩阵：改变状态输入维度/Scaler/预训练会违反本轮状态保护目的。该输入缺口仍待后续设计功率专属side-input后独立验证，不能称本次已经解决。
- 没有改动原24h补窗/日期切分；其上下文偏移已诊断但不与新Encoder叠加改动。完整根因证据在REPORT_TEST相邻两节。

### 18.2 状态不破坏的四层证据
1. 结构：原Encoder/head/state/reference冻结，功率tower与原参数不共享storage；state概率和reference power仍走原路径；不改阈值/路由/后处理。
2. 训练：原参数hash前后完全相同；全训练点+fit日期验证点reference power/logit输出SHA前后完全相同（不是少量probe）；失配直接报错。
3. 配对：每内部组off写共享底座，candidate强制读；全部train/validation/held导出中的reference_power、probability要求**逐值严格相同**，pred_state及其余context也必须相同，不以容差容忍新profile状态漂移。outer若选非零，也与outer off作相同核验。
4. 入口/发布：只允许fixed-budget训练池选择development，CLI和底层fold均阻止绕过进入正式/final路径；研究产物没有部署资格。完整部署状态效果仍须原部署路径独立验收，reference相同不是部署F1已达标的替代证明。

保护范围是**同一共享底座、同一输入/Scaler下新功率训练不改变状态**。新批次重新预训练的off可能因运行随机性不同于历史“状态良好包”，不能声称跨批状态分数逐字不变；当前旧状态配置和默认入口保持，原包不被覆盖，未将新包替换线上状态。

### 18.3 新profile更严格的功率选择门禁
仍只在外层训练池held组选择，外层真值仅诊断。新profile除了原约束rank，还要求：
- off已通过的held户全部保留通过；
- 至少救回1个原失败户（失败户数严格减少）；
- held逐户宏rMAE与宏SAE均不增加。

符合条件的预算中再按原rank选，平局优先短预算；无候选符合则选off。旧profile选择规则不变。该门禁防止把“仅最坏比略好、仍无新增合格户”宣称大幅提升；它不保证所有连续指标逐户不变，也不意味着外层或部署已合格。若off本已全通过，本研究profile不因微小排名变化替换off。

### 18.4 本地回归（模式B，代理未pytest/模型执行）
仓库根PowerShell：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
conda activate nilm_v3
if ($env:CONDA_DEFAULT_ENV -ne 'nilm_v3') { throw 'Wrong environment' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONNOUSERSITE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q tests/test_v3_independent_power_encoder.py tests/test_v3_residual_condition.py tests/test_v3_snapshot_paths.py tests/test_v3_pretraining_snapshot.py tests/test_v3_training_group_selection.py tests/test_v3_checkpoint_selection.py tests/test_v3_audited_power.py tests/test_v3_power_development.py tests/test_v3_adapters_isolation.py tests/test_v3_group_oof.py tests/test_v3_power_optimization.py
if ($LASTEXITCODE -ne 0) { throw 'Isolated power/state regression failed; stop and return complete log' }
```
新测试覆盖：共享底座RNG/hash不变、深拷贝无别名、预训练后同步初始化、梯度确实到power Encoder且不进原Encoder、完整snapshot write/read+fixed fit集成、全点state/reference相同、冻结hash/输出SHA、实际Encoder更新、限幅、序列化回载、strict配对拒绝微小状态漂移、正式入口拒绝、选择救回/保留门禁。外层truth扰动不改选择与同预算refit回归扩为新旧两架构。确认核心Torch未skip；静态AST不代替这些运行测试。

### 18.5 新短根、同8内部组D0计划（不接旧run/缓存）
```powershell
$G0 = '4200904707304'
$DevGroups = @('4200008003791','4200904707304')
$Site = Get-Content configs/v3_11_site_groups.json -Raw -Encoding UTF8 | ConvertFrom-Json
$AllGroups = @($Site.site_groups.PSObject.Properties.Value | Sort-Object -Unique)
$Selection = @($AllGroups | Where-Object { $_ -notin $DevGroups })
if ($Selection.Count -ne 8) { throw 'Unexpected site map; stop' }
$Epochs = @(1,3)
$Root = 'D:\nv3pe\' + (Get-Date -Format 'yyMMdd_HHmmss')
$PlanArgs = @('--stage','loo','--power-profile','independent_encoder','--development','d0','--dev-groups',$G0,'--training-selection-groups') + $Selection + @('--selection-epochs') + $Epochs + @('--data-root','data_v3','--output-root',$Root,'--confirm-sites')
python scripts/run_v3_group_oof.py @PlanArgs --plan-only
if ($LASTEXITCODE -ne 0) { throw 'Independent power plan failed' }
```
核对Independent power Encoder=True、8内部held组、最大26fit、9次预训练。off胜出25fit。仍是同外层D0，不是扩D1/Q；新增Encoder反向与全量梯度审计更贵，不承诺沿用旧947秒耗时，先确认机器预算。不得追加epoch/换seed/删失败组追结果。

确认测试/计划通过后单独执行：
```powershell
python scripts/run_v3_group_oof.py @PlanArgs --include-oof
if ($LASTEXITCODE -ne 0) { throw 'Independent power D0 failed; preserve log and stop' }
$Zips = @(Get-ChildItem -Path $Root -Filter '*.zip' -File)
if ($Zips.Count -ne 1) { throw 'Expected one new ZIP' }
python scripts/analyze_v3_selected_development.py $Zips[0].FullName --out reports/PC_Company_selected_power_encoder_D0
if ($LASTEXITCODE -ne 0) { throw 'Power/state evidence audit failed' }
```
回收：pytest完整汇总、plan日志；若执行，再回收1个ZIP及审计日志到`output_tmp/PC-Company/v3_development/selected_power_encoder_d0/`，不上传.pt，不覆盖旧包。期望manifest/decision/objective均声明independent_power_encoder=true，ledger scope=power_tower_only、state_output_guard前后SHA相同，配对state/reference全相同；实际功率是否提升以held逐户及外层独立报告为准。off拒绝是有效结论。

**“大幅提升”是目标，不是未训练代码能保证的结果。** 获选至少意味着训练池held门禁有实质新增通过户，仍须逐户rMAE≤.10/SAE≤.30/R²≥0与独立部署F1严格>.90验收；不把rank胜出或审计exit0当发布许可。

### 18.6 CLI负例测试require/requires断言修复
若2cee9e1显示1 failed / 145 passed，唯一失败为`test_independent_profile_rejects_missing_or_formal_context`且日志已包含`selection epochs require --training-selection-groups`：CLI已正确拒绝，错误在测试笼统要求`requires`。现仅修测试，按四种负例分别核对准确消息和argparse退出码2，生产模型/状态保护/门禁不变。

沿用18.4环境变量，先执行：
```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
if ($LASTEXITCODE -ne 0) { throw 'Git update failed' }
python -m pytest -q tests/test_v3_independent_power_encoder.py
if ($LASTEXITCODE -ne 0) { throw 'Independent power regression failed; stop and return full log' }
```
再重跑18.4完整11文件；确认全部通过且无核心Torch skip后再18.5。代理未执行pytest，不把145 passed当全套通过或功率提升实证。

## 19. G0/G1：先验固定的直接功率基础方向（模式 B）

实现：`scripts/run_v3_power_foundation.py`。这是独立 benchmark，不注册为状态模型，不生成可部署 B1 bundle。B2、调参、data87增量全部不启用；输入沿用原 fold 实际特征和训练行。固定 HistGBDT 的参数见 `models/direct_power.py`，逐户训练总权重相等、预测非负；原正式最终功率为主参照、原正式 Ridge 为强参照，额外 alpha=1 Ridge 仅诊断。

**先决条件与成本**：`$Ref` 必须是原正式 group-OOF run，含 `runtime_base.yaml/time_filters.json/site_map.json`，不能使用 development/selected_latent/独立 Encoder 研究 ZIP。若只有研究产物，请停止，不要改标志伪装正式基线。当前 G0 路径是从冻结 recipe **显式重建**完整正式折，不冒称复用了历史已验收模型。8组9户 screen 排除709/870，共8个外层+56个内层=64套原配置模型训练（每套包含原所有模型；不是64个单模型）；G1另加8次B1+8次Ridge。先审预算再批准 prepare。不改变历史状态资产；本轮只保证新建正式折 trace/资产的只读配对，不等同完整生产数据部署回放。

PowerShell（仓库根目录、原项目依赖环境；每步非0即停止）：

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
python -m pytest tests/test_v3_power_foundation.py -q 2>&1 | Tee-Object foundation_tests.log
if ($LASTEXITCODE -ne 0) { throw 'foundation tests failed' }
python -m pytest tests/test_v3_group_oof.py tests/test_v3_power_optimization.py tests/test_v3_independent_power_encoder.py -q 2>&1 | Tee-Object foundation_regression.log
if ($LASTEXITCODE -ne 0) { throw 'regression failed' }

$Ref = '替换为原正式group_oof运行目录'
$Data = 'data_v3'
$Root = 'outputs_v3/pf01' # 必须全新短路径；后续不要移动/更新代码或环境
$Held = @('4200008006073','4200903422131','4206605257290','4206626113953','4206666832809','4206668913762','4206814826241','4206880368269')
python scripts/run_v3_power_foundation.py --stage plan --root $Root --reference-run $Ref --data-root $Data --held-groups $Held --exclude-groups 4200904707304 4200008003791 --confirm-sites
if ($LASTEXITCODE -ne 0) { throw 'plan failed' }
Get-Content -Encoding UTF8 "$Root/protocol.json" # 检查输入SHA、8组9户、原配置与64套预算
# 仅在明确接受上述重建成本后执行：
python scripts/run_utf8_logged.py --log foundation_prepare.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage prepare --root $Root --allow-reference-refits
if ($LASTEXITCODE -ne 0) { throw 'G0 failed; do not run G1' }
python scripts/run_utf8_logged.py --log foundation_run.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage run --root $Root
if ($LASTEXITCODE -ne 0) { throw 'G1 execution failed' }
python scripts/run_utf8_logged.py --log foundation_audit.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage audit --root $Root
if ($LASTEXITCODE -ne 0) { throw 'evidence audit failed' }
Get-Content -Encoding UTF8 "$Root/foundation_report.json"
```

`--confirm-sites` 是对既有已确认映射的显式沿用，不要求重新核对倍率。plan冻结代码/环境/原始CSV/配置；代码或环境变化须新root。run拒绝覆盖已存在results，不可重复挑种子。audit不训练、不加载模型，输出报告/ZIP（因此不是字面文件系统只读）；可对ZIP解压目录用同版本脚本离线audit，不需要原模型/特征/raw CSV。SHA是内部一致性证据，不是外部数字签名。

验收请区分：进程exit0仅代表执行/审计成功；`foundation_passed=true`才代表预注册基础门槛全部通过（双宏误差各降≥20%、新增≥2通过户且保留原通过户、≥6/8组双误差不增、最差R²不降、不劣正式Ridge）。状态trace逐点按冻结策略验证并绑定原meta/模型SHA，B1只输出功率旁路；单测另覆盖原推理入口前后相等，但真实screen未执行standalone部署回放，报告固定 `deployment_qualified=false`。即使基础门槛通过，也不能声称逐户部署F1>.90或功率已全部达标；不过则停止精调。

回传：`foundation_evidence.zip` 与上述5份日志。ZIP含配置、逐点原状态/功率/标签trace、结果及SHA，不含模型权重/特征矩阵/原始CSV；仍含敏感测量数据，请按项目渠道传递。不要把references/大数据入Git。


### 19.1 Windows PowerShell 日志乱码修复（不改变已冻结实验）

仅设 `PYTHONUTF8/PYTHONIOENCODING` 不能控制 Windows PowerShell 对 native 管道输出的解码。UTF-8 被按本地代码页解码常显示“鎵弿/瀛楁”；Tee-Object 之后再存 UTF-8 不能修复已经错解的字符。新增 `scripts/run_utf8_logged.py`：直接捕获子进程 stdout/stderr 字节并按 UTF-8 解码，同时写控制台与 UTF-8 文件，保留退出码，重复调用追加而非覆盖日志。**调用时不要再加 PowerShell 管道、Tee-Object 或输出重定向**。仅适用于本项目 UTF-8 Python 命令，不承诺其它编码的外部程序。

包装器不属于 foundation 的冻结源码集合；本次不改原 runner/V3 源码，不需要仅因日志修复而重建 plan。已有 pf01 不要删除、不要重跑 plan、不要手改 protocol/hash。先等正在执行的进程结束（或主动停止后确认退出），不得对同一root并发 prepare。若 prepare 已成功，直接 run；若中断，prepare 可尝试复用通过原缓存校验的完成折，但不能保证零重训；若 results 已存在，先 audit，不要删结果重跑。若确有其它源码/环境变更触发冻结校验，停止调查，不绕过门禁。

```powershell
# 不经过 PowerShell 文本管道；不执行任何训练的编码自检：
python scripts/run_utf8_logged.py --log utf8_probe.log -- python -c "import sys;print('中文日志：扫描、对齐');print('警告：测试输出',file=sys.stderr)"
if ($LASTEXITCODE -ne 0) { throw 'UTF-8 probe failed' }
Get-Content -Encoding UTF8 utf8_probe.log
python -m pytest tests/test_utf8_logged_runner.py -q
if ($LASTEXITCODE -ne 0) { throw 'UTF-8 wrapper tests failed' }

# 已有 pf01，只执行当前所需阶段（不要整段无条件重复训练）：
$Root = 'outputs_v3/pf01'
python scripts/run_utf8_logged.py --log foundation_prepare.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage prepare --root $Root --allow-reference-refits
if ($LASTEXITCODE -ne 0) { throw 'G0 failed; do not run G1' }
# G0 已完成者从这里开始：
python scripts/run_utf8_logged.py --log foundation_run.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage run --root $Root
if ($LASTEXITCODE -ne 0) { throw 'G1 failed' }
python scripts/run_utf8_logged.py --log foundation_audit.utf8.log -- python -u scripts/run_v3_power_foundation.py --stage audit --root $Root
if ($LASTEXITCODE -ne 0) { throw 'audit failed' }
```

旧乱码日志保留原样作证据，不保证可逆恢复。回传新增 `.utf8.log`；若文件正常但终端显示异常，检查终端字体/宿主，不要重新训练。日志中的 MISSING_COLUMN_ZERO_FILLED 是实际缺列警告，不是编码故障；本修复不屏蔽告警，也不变更字段映射/倍率/时间窗。从现有片段只能确认 plan 成功且 prepare 开始预处理，不能断定 G0/G1 通过。

### 19.2 自检通过但正式训练仍乱码 / NativeCommandError

用户本地回收：UTF-8 probe 中文正常、包装器2项测试通过；随后正式命令又使用了 `python scripts/run_v3_power_foundation.py ... 2>&1 | Tee-Object ...`。包装器不是安装后自动生效的补丁，每个正式阶段必须显式通过包装器调用。不要复制旧会话中的管道命令，不必重跑plan。

`torch ... UserWarning: Torch was not compiled with flash attention` 表示当前PyTorch构建缺少该可选注意力加速实现；该警告本身不是CUDA不可用或训练失败的证据，不需要为此重装torch/改模型。Windows PowerShell可能把native stderr记录显示成红色 `NativeCommandError/RemoteException`，其显示不能替代子进程退出码。现有片段没有Python traceback或最终退出码，不能确认G0完成或失败。若进程仍在训练，允许其继续，不要启动另一份prepare；若已退出/主动中止，确认旧进程结束后按§19.1单阶段续跑。原native管道若已返回，可立即读取 `$LASTEXITCODE`，但运行其它native命令后该值会改变，不再代表先前训练。

使用包装器时，stderr警告合并成普通UTF-8输出且原文保留，最终日志写入 `=== exit code: N ===`；0表示该阶段执行成功，非0需回传日志末尾与完整traceback。若日志还在增长但没有退出码标记，不要仅因这条警告重启训练。终端中回显命令出现 `\x0a`/GUID 与Python日志乱码不同，可能来自终端粘贴/集成；可在独立PowerShell窗口逐行执行，不影响已保存实验协议。

## 20. G0/G1未通过后的机制诊断（不重训、不选新模型）

`diagnose_v3_foundation_transfer.py`新增只读分析：先调用既有证据审计，随后输出各held户对应原选定状态策略的inner-OOF宏/最差F1、约束是否满足、held F1/召回/FPR；提供原策略完整参数但不搜索阈值、不产生新策略。inner与held是不同用户，inner分数参与过选择，不是无偏泛化分数，差值不是同户因果证据。

可选`--reference-root outputs_v3/pf01`读取原有`references/hold_*/foundation_inputs.npz`，先逐文件按证据包清单SHA验证，再输出：
- `amplitude_coverage.csv`：每个held户与每个训练户的cap归一化目标5%/95%区间比较，区分all/true_on；各训练户单独列出，避免样本多的户掩盖小户。true_on使用原meta阈值，只作事后描述，不可进入模型选择。
- `feature_coverage.csv`：每维held样本落在训练5%/95%区间外的比例；仅为边际覆盖，不证明联合分布覆盖或导致误差的因果关系。

只有便携ZIP时不传reference-root：状态诊断仍可做，但报告明确训练幅值/特征覆盖不可用。显式传入错误目录/哈希不符则失败，不能静默降级。不读取任何pickle/模型权重，不重建G0/B1；原B1训练预测未保存，工具明确其缺失，不能判定B1欠拟合/过拟合。本次不实施B2或新基础候选，也不修改B1已失败结论。

PowerShell，仓库根目录，原nilm_v3环境（numpy/pandas/pytest已安装）：

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
python scripts/run_utf8_logged.py --log transfer_tests.utf8.log -- python -m pytest tests/test_v3_foundation_transfer.py tests/test_v3_power_foundation.py tests/test_utf8_logged_runner.py -q
if ($LASTEXITCODE -ne 0) { throw 'diagnostic tests failed' }

$Zip = 'output_tmp/PC-Company/v3_foundation/foundation_evidence.zip'
$Out = 'outputs_v3/pf_diag01' # 新目录，不能放在pf01内；不要重跑plan/prepare/run
python scripts/run_utf8_logged.py --log transfer_diagnostic.utf8.log -- python scripts/diagnose_v3_foundation_transfer.py --zip $Zip --reference-root outputs_v3/pf01 --out $Out
if ($LASTEXITCODE -ne 0) { throw 'transfer diagnostic failed; preserve log' }
Get-Content -Encoding UTF8 "$Out/diagnostic_summary.json"
Import-Csv "$Out/state_transfer.csv" | Format-Table user_key,inner_constraints_satisfied,inner_macro_f1,inner_min_f1,held_f1,held_recall
```

若本机只保留ZIP，改用新目录并省略`--reference-root`，不是把缺失路径传进去。输出目录已存在时拒绝覆盖；失败可能留下部分诊断文件，请保留后用新目录复核。回传`$Out/transfer_diagnostic.zip`和`transfer_tests.utf8.log / transfer_diagnostic.utf8.log`。ZIP仅含诊断表/审计小表及SHA，不含原始CSV、特征数组或权重，仍含用户标识/敏感统计。预期additional_fits=0、b2_enabled=false、deployment_qualified=false；完整本地诊断还应private_coverage_status=complete。这些是诊断完成标志，不是模型提升或部署验收通过。

## 21. 当前绝对验收标准v2：F1≥85%、SAE≤30%

本节按用户最新要求覆盖前文**绝对验收**数值：状态逐户F1≥.85（含等号），功率逐户SAE≤.30；Recall/FPR/rMAE/R²继续作为诊断指标，不再否决本次验收。保留全用户覆盖、每户唯一test结果、有限合法值要求，不能用宏平均替代逐户通过。

新标准载体`configs/v3_acceptance.json`，统一新口径报告入口`scripts/reassess_v3_acceptance.py`。这是报告层政策更新，不回写历史冻结训练配置、不按held重新选择模型。旧`separate_acceptance.json`、旧LOO报告及G0/G1协议内的passed字段仍代表历史标准，**不是新标准验收结果**；今后对已有结果按本节入口输出`acceptance.json`。inner选模型护栏和G0/G1“明显提升”门槛属于不同目的，未随本次绝对标准自动放宽，不能将事后改标称作预注册基础试验通过。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
python scripts/run_utf8_logged.py --log acceptance_v2_tests.utf8.log -- python -m pytest tests/test_v3_acceptance_v2.py -q
if ($LASTEXITCODE -ne 0) { throw 'acceptance tests failed' }
python scripts/run_utf8_logged.py --log acceptance_v2.utf8.log -- python scripts/reassess_v3_acceptance.py --foundation output_tmp/PC-Company/v3_foundation/foundation_evidence.zip --loo output_tmp/PC-Company/v3_group_oof/v3a/20261214_120900_loo.zip output_tmp/PC-Company/v3_group_oof/v3b/20261211_192504_loo.zip --out outputs_v3/acceptance_v2_01
if ($LASTEXITCODE -ne 0) { throw 'reassessment failed' }
Import-Csv outputs_v3/acceptance_v2_01/summary.csv | Format-Table
```

不重训/不推理，输出目录必须全新；exit0表示重评执行完成，不代表全部模型通过。G0/G1与历史A/B为不同训练运行/人群，不可逐行混拼来声称存在一个全通过包。B1只有功率，foundation ZIP未提供Ridge独立状态trace；最终v3f是全量训练包，不含外层LOO，不能用训练/验证代替未见组验收。研究reference F1不能冒充正式状态输出。

## 22. 诊断补证＋C1/C2固定原版最小闭环（模式B，本地执行）

实现：`scripts/run_v3_power_minloop.py`与`power_minloop_core.py`，独立实验schema `v3_power_minloop/1`。未修改nilm/v3_runtime或旧runner，不覆盖pf01，不创建新状态模型，不重跑G0。它是离线benchmark与模型产物持久化，**还不是生产功率sidecar接入**；原状态资产/逐点trace保持不等于已做真实独立部署回放。

### 22.1 阶段、预算与硬门禁
- plan零fit：读取原pf01与foundation ZIP，校验协议字节、所有正式fold及角色、原recipe/raw CSV哈希、原环境/冻结源码（允许仅CRLF差异），冻结新代码/环境/预算。不拿研究reference代替正式基线。
- prepare零fit：用原runtime_base/time_filters重建预处理，按原meta.split_days_by_user和原scaler恢复训练/同户val/held行；X_train、X_held、y_train、held truth与已有NPZ/trace须数值相符，用户与held timestamp顺序须一致。只读取预处理数据、不读取模型权重。单独保存特征/时间索引及物理适用性计数，原特征不改。
- diagnose最多8次原参数B1：逐fold复现原ZIP的B1 held预测（rtol=1e-9、atol=1e-8），失败即停止，**不能拟合C1/C2**。保存本地B1模型、训练/同户val/held逐点预测、逐户全量与true_on/true_off指标。不自动断言欠拟合/过拟合。不同fold使用原train行，不吸收val/held训练。
- run最多128次功率fit：每候选8外层×(7个inner物理组+1次outer fit)=64，两个128。inner只用当前外层train日切分的训练用户、跨物理组留一；不重分配同户val日，不引入outer held特征/标签拟合。固定参数与seed，无搜索。按inner逐户等权宏SAE选择C1/C2（平局C1），先锁定选择再预测outer。两候选outer结果仅描述，不允许据其按户拼赢家。
- audit零fit：核验128条fit角色ledger、inner评分与已锁定选择、逐点覆盖和原state/meta SHA，并重算原冻结状态策略、最终功率指标。新绝对标准F1≥.85/SAE≤.30；报告同时列出C1/C2/inner-selected和新实验A/B晋级路径，不改旧G0/G1协议。始终research_only/deployment_qualified=false，原状态未达标户照实保留。

C1固定完整96点日块训练目标份额、固定HistGBDT100轮/31叶/.1/minleaf20/seed42；输入固定bus归一化q10/q50/q90/均值/std、PF均值/std、工作日与末端日内sin/cos。推理使用连续历史最多96点、缺口重置，保留前缀预测，输出份额×当前非负bus。PF按原预处理pfa/pfb/pfc均值定义（保留原缺列填零语义），不新增PF处理。窗口运算不读未来点/标签，但**cap继承原离线bus分位数约定**，不能声称整条链路已经是严格实时流式。块训练与前缀推理错配作为风险保留。

C2固定Ridge(alpha=1)、等户总权重、train-only StandardScaler，拟合background/cap，预测max(0,bus-max(bg_hat,0))并上界bus。特征固定pbus、ua/ub/uc、pfa/pfb/pfc、p_lag_1、roll_mean_p_1h/6h/24h，均为原归一化bus特征。不使用真实状态特征或held标签做背景校正。

### 22.2 物理适用性不是默认成立

C1/C2均要求资产上确认**所有目标为对应总线下非负子负荷**；这与倍率已确认是不同事项，不要求重复核对倍率。`--confirm-contained-target`只能在此关系确已确认时用于plan。没有该确认可省略开关完成诊断补证，但run拒绝启动C1/C2；不能为了跑通而盲目确认或手改协议。

prepare输出`physical_applicability.json`，按train/val/test记录target>bus、负target、负bus（数值容差1e-6×cap）。存在任何违反时，两候选全部停止，不删困难户、不按held标签切换候选、不静默裁剪标签；这是预声明假设的适用性检查，不是选模调参。C1每个inner训练户还须至少有一天完整正bus训练块，否则停止。若物理假设不成立，保留诊断结论，另讨论C4，不自动新增候选。

### 22.3 PowerShell命令

先运行测试，再创建全新短目录；每阶段非0立即停止。不得对同root并发。下例假定物理包含关系已确认；未确认则去掉plan的`--confirm-contained-target`并只运行到diagnose。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
python scripts/run_utf8_logged.py --log minloop_tests.utf8.log -- python -m pytest tests/test_v3_power_minloop.py tests/test_v3_power_foundation.py tests/test_v3_acceptance_v2.py tests/test_utf8_logged_runner.py -q
if ($LASTEXITCODE -ne 0) { throw 'minloop tests failed' }

$Root = 'outputs_v3/pm01'
$Ref = 'outputs_v3/pf01'
$Zip = 'output_tmp/PC-Company/v3_foundation/foundation_evidence.zip'
python scripts/run_utf8_logged.py --log minloop_plan.utf8.log -- python scripts/run_v3_power_minloop.py --stage plan --root $Root --reference-root $Ref --foundation $Zip --data-root data_v3 --confirm-contained-target
if ($LASTEXITCODE -ne 0) { throw 'plan failed' }
Get-Content -Encoding UTF8 "$Root/protocol.json" # 审阅8次B1+128次功率fit、0次state fit预算

python scripts/run_utf8_logged.py --log minloop_prepare.utf8.log -- python scripts/run_v3_power_minloop.py --stage prepare --root $Root
if ($LASTEXITCODE -ne 0) { throw 'preprocessing reproduction failed' }
Get-Content -Encoding UTF8 "$Root/prepared/physical_applicability.json"

python scripts/run_utf8_logged.py --log minloop_diagnose.utf8.log -- python scripts/run_v3_power_minloop.py --stage diagnose --root $Root --allow-diagnostic-refits
if ($LASTEXITCODE -ne 0) { throw 'B1 reproduction failed; no candidate fits' }
Get-Content -Encoding UTF8 "$Root/diagnostic/report.json"

# 仅在复现成功、接受128次fit成本且物理检查无违反后执行：
python scripts/run_utf8_logged.py --log minloop_run.utf8.log -- python scripts/run_v3_power_minloop.py --stage run --root $Root --allow-candidate-fits
if ($LASTEXITCODE -ne 0) { throw 'candidate screen failed; preserve all evidence' }
python scripts/run_utf8_logged.py --log minloop_audit.utf8.log -- python scripts/run_v3_power_minloop.py --stage audit --root $Root
if ($LASTEXITCODE -ne 0) { throw 'audit failed' }
Get-Content -Encoding UTF8 "$Root/report.json"
Import-Csv "$Root/metrics.csv" | Format-Table model,user_key,sae,passed
```

运行后禁止更新代码/环境；变更会触发冻结校验，不提供绕过。最小版拒绝覆盖已存在prepared/diagnostic/results，**暂不提供中断后自动续训**；失败可能留部分产物，须先保留日志核查，不删除后重复挑结果。需要重试时另建协议目录并明确重试原因及可能重复fit成本；不承诺只重训未完成折。

### 22.4 输出与回收
- 本地保留prepared特征NPZ、原时间行、B1和候选joblib及训练预测；全部留在outputs_v3，不入Git。
- 回传`minloop_evidence.zip`及6份`minloop_*.utf8.log`（含tests），ZIP含诊断指标、物理检查、outer逐点结果/原状态trace、inner评分/选择/ledger与哈希，不含模型、特征数组、训练逐点预测。
- CLI audit是**本机严格审计**，要求原pf01/raw及本地model文件哈希存在；上传ZIP用于离线证据审阅，不承诺能直接解压后运行同CLI audit。清单内的本地model哈希不是已在远端独立核验权重的声明。
- `selected_power_foundation_passed`表示新协议的功率方向门槛（全户SAE达标，或明显收益路径），不是联合部署验收。C1/C2单项outer分数不得代替inner-selected选择；所有现有用户仍是已查看开发screen，不是新盲测。
- 本轮尚未执行pytest/训练/推理，不宣称新模型提升。没有新增生产推理入口或状态bundle变更，真正sidecar上线前仍需完整原部署入口逐点回放测试。

### 22.5 C1/C2 physical prerequisite停机的只读定位

`physical prerequisite failed on 4200008006073/train`表示**外层held组为818时，其训练集合**存在违反，不是断言818自身有错；实际违反类型/用户要读prepared数据。门禁位于candidate fit之前，本次run未启动128次候选拟合。不要删除失败用户、放宽数值容差、裁剪目标或改protocol/SHA来继续训练；不据此重新归咎已确认倍率。

新增外置`scripts/diagnose_minloop_physics.py`，不在minloop冻结source集合内，无ML依赖、无fit、不读权重，不需要重plan或重跑B1。验证原protocol/prepared SHA，以原1e-6×cap容差逐点重算三类违反，核对prepare保存计数，输出每个outer/split/用户的比例、偏差幅度和最多10个违反示例。同一用户/时间可能重复出现在多个outer训练集，不能简单相加当独立观测数。示例按超bus幅度排序，是定位样本而非完整违反清单。报告不能仅由计数认定倍率错误/真实物理不包含/采样对齐故障，需先看幅度及时间形态。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
# $Root保持实际pm实验目录，不是pf01。此次无需更新旧协议或重跑已有步骤。
Get-Content -Encoding UTF8 "$Root/prepared/physical_applicability.json"
python scripts/run_utf8_logged.py --log minloop_physics_tests.utf8.log -- python -m pytest tests/test_minloop_physics_audit.py -q
if ($LASTEXITCODE -ne 0) { throw 'physical diagnostic tests failed' }
$Out = 'outputs_v3/pm_physics01' # 全新、在$Root外的目录
python scripts/run_utf8_logged.py --log minloop_physics.utf8.log -- python scripts/diagnose_minloop_physics.py --root $Root --out $Out
if ($LASTEXITCODE -ne 0) { throw 'physical diagnostic failed' }
Get-Content -Encoding UTF8 "$Out/report.json"
Import-Csv "$Out/by_user.csv" | Where-Object { [int]$_.target_exceeds_bus -gt 0 -or [int]$_.negative_target -gt 0 -or [int]$_.negative_bus -gt 0 } | Format-Table outer_held_group,split,user_key,rows,target_exceeds_bus,negative_target,negative_bus,max_excess_over_cap
```

请回传`by_user.csv / examples.csv / report.json`、两份physics日志及已有`diagnostic/report.json`。当前C1/C2仍停止，先定位其假设与现有数据定义是否兼容。若真实子负荷包含关系不成立，C1/C2按不适用结项，另预注册无该上界假设的方案；若需修改采样/输入定义，则属于新实验，不能混用旧预测或手动修旧协议。当前工具不会自动作此选择。

### 22.6 零fit量测语义核查（不重跑B1）

外置 `scripts/audit_minloop_measurement.py` 验证旧protocol、prepared、raw、配置及冻结源码SHA，按每组test去重覆盖全部用户。重新执行原预处理（不fit、不读权重），核对原评分点bus/truth；重现实际bus聚合和分路原清洗结果。固定每个违反点的 `[t−30min,t+45min)` 邻域，无时间偏移扫描、参数选择、倍率修改或额外标签插值。原Cleaner既有插补仅为重现协议，与清洗前导出明确分层；bus“raw”是loader映射/字段倍率后值，不冒充CSV字面原值。原CSV由来源路径及SHA定位。

`daily_energy.csv` 分三种coverage：native清洗聚合后/时间质量过滤前、原质量时间过滤后/特征warmup前、原评分点。每层分别报告所有日期（包括内部整日缺失、残日、非有限值）；完整日必须严格96个有限15min网格点。不得混合三层重复累加。表中sum×0.25仅在区间均值语义成立时才是物理电量；采样间隔不能证明瞬时值或区间均值，需计量/导出定义证据。没有证据不修改旧状态对齐。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
$Root = 'outputs_v3/pm01'
$Out = 'outputs_v3/pm_measurement01' # 必须全新，且在原实验、raw和reference外
python scripts/run_utf8_logged.py --log minloop_measurement_tests.utf8.log -- python -m pytest tests/test_minloop_measurement_audit.py tests/test_minloop_physics_audit.py -q
if ($LASTEXITCODE -ne 0) { throw 'measurement audit tests failed' }
python scripts/run_utf8_logged.py --log minloop_measurement.utf8.log -- python scripts/audit_minloop_measurement.py --root $Root --out $Out
if ($LASTEXITCODE -ne 0) { throw 'measurement audit failed; preserve partial output and log' }
Get-Content -Encoding UTF8 "$Out/report.json"
Import-Csv "$Out/daily_energy.csv" | Group-Object coverage,complete | Select-Object Name,Count
```

预期：additional_fits=0、users=9、unique_violation_rows=6、两项reproduced=true；实际数字以日志为准，不满足须停查，不能当成功。运行需要原训练环境和本机raw/reference，默认读旧protocol路径；仅搬迁目录可用`--data-root/--reference-root`指定，仍强制原文件SHA，无绕过选项。输出ZIP含邻域计量值，按既有私有数据方式传递，勿公开上传原始数据。回传 `$Out/measurement_evidence.zip` 和两份UTF8日志，不传权重/NPZ。C1/C2仍停止，本工具不自动批准后续训练。

## 23. 原状态冻结、六类功率基础方案筛选（新独立协议）

详细全链路归因、六方案差异/风险、冻结边界见`exp/README.md`。目录`exp/baseline`及`candidate_01`～`candidate_06`只存独立配置；公共代码复用，原runtime/V1/V2/pm01/pf01均不改。不是解除旧C1/C2门禁，而是新screen不再采用不兼容的均值bus硬上界。用户接受的三点保留全部评分，既不删点也不从三点拟合容差。

**重要：代码实现不代表指标已提高。** 先dry-run审阅，后明确授权运行基础版；在模式B下以下pytest/训练由用户本机执行，本轮只静态检查。原环境需包含numpy/pandas/scikit-learn/pyyaml/torch，与原pm01环境冻结一致。不安装新模型库。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
$Root = 'outputs_v3/pm01'
$Out = 'outputs_v3/power_screen01' # 全新输出，不在原实验/raw/reference/exp下
python scripts/run_utf8_logged.py --log power_screen_tests.utf8.log -- python -m pytest tests/test_v3_power_screen.py -q
if ($LASTEXITCODE -ne 0) { throw 'power screen tests failed' }
python scripts/run_utf8_logged.py --log power_screen_dryrun.utf8.log -- python scripts/run_v3_power_screen.py --root $Root --out $Out --dry-run
if ($LASTEXITCODE -ne 0) { throw 'dry-run failed: preserve evidence, do not train' }
Get-Content -Encoding UTF8 "$Out/plan.json"
# 查看distributions.json与roles.json；确认原状态资产和已知未达标户，不能把8/9写成11/11。
```

预期dry-run `additional_fits=0`，8组情况下`planned_estimator_fits=448`（384次候选fit调用，hurdle各含2个估计器），6个候选，原state_baseline完整披露。dry-run只检验/记录数据及分布，不加载估计器、不训练、不重跑B1、不重prepare。全非有限值、缺角色/用户、跨物理组泄漏、负target、无完整train日/无两种train状态均提前失败；超均值bus不再是新协议阻断项。分布漂移只报告，不据held调配置或删样本。

审阅后才执行（不是仅为dry-run的一部分）：

```powershell
python scripts/run_utf8_logged.py --log power_screen_run.utf8.log -- python scripts/run_v3_power_screen.py --root $Root --out $Out --allow-fits
if ($LASTEXITCODE -ne 0) { throw 'screen failed; preserve partial results, no selective retries' }
Get-Content -Encoding UTF8 "$Out/results/report.json"
```

新plan绑定配置/新代码/旧protocol/prepared SHA，运行前后核验原raw/reference/冻结源码；禁止修改后继续复用plan。失败无自动续训，勿删中间结果后反复挑种子。新runner不读取旧diagnostic模型，不重复已有8次B1重现；candidate_02是统一输入下新对照，与原B1完整特征非同一实验。

回传：`$Out/screen_evidence.zip`和三份`power_screen_*.utf8.log`。若先仅执行dry-run，回传`plan.json/distributions.json/roles.json`和两份日志即可；不要传私有NPZ/权重。ZIP包括完整逐点功率/原状态trace，仅按既有私有回收方式传递。先看`clear_foundation_improvement`，必须显著收益门槛全部满足才讨论精调；绝对SAE全通过不自动证明相对基线大幅提升。候选outer结果为诊断，不能据此选全局赢家；选型只用inner，平局按ID，所有fold choice先锁后outer预测。

本runner不生成生产部署模型，只生成研究功率输出。`state_trace_bytes_preserved=true`只说明原trace/meta字节保持且源资产未变；`standalone_state_replay_verified=false`、`deployment_qualified=false`仍保留。真实部署必须另做原服务同输入逐点回放，尤其原状态依赖功率阈值/融合时，绝不能把新功率接回旧状态路由。

### 23.1 六方案失败后的零训练表征审查

新增外置`scripts/audit_v3_power_representation.py`，**不改screen/minloop冻结脚本或exp候选配置**，不使旧plan失效。不重跑六模型、B1或prepare；要求本机原pm01、已完成power_screen01及原reference输入仍在。先验证旧protocol/environment/raw/reference/prepared SHA及screen结果清单，再读取原`foundation_inputs.npz`，按原meta scaler做逆变换（不是重新fit）。

检查：原train用户顺序、y_train与truth/cap、held keys、矩阵形状、原scaler往返，以及train/held全部11列与screen prepared特征值一致。区分物理bus与已cap归一的pbus；不二次除cap。列出原完整特征及被省略列、所属类别、训练方差/常量标记、训练范围、held越界比例；Pearson关联**仅用train标签**，同时提供逐训练用户表以提示池化域差异。held真值只用于原输入一致性校验，不计算held特征关联或按其选特征。跨outer重复训练用户统计不能当独立观测叠加。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
$Root = 'outputs_v3/pm01'
$Screen = 'outputs_v3/power_screen01'
$Out = 'outputs_v3/power_representation01' # 全新，必须在原实验/数据/screen之外
python scripts/run_utf8_logged.py --log power_representation_tests.utf8.log -- python -m pytest tests/test_v3_power_representation.py -q
if ($LASTEXITCODE -ne 0) { throw 'representation tests failed' }
python scripts/run_utf8_logged.py --log power_representation.utf8.log -- python scripts/audit_v3_power_representation.py --root $Root --screen $Screen --out $Out
if ($LASTEXITCODE -ne 0) { throw 'representation audit failed; preserve log and output' }
Get-Content -Encoding UTF8 "$Out/report.json"
```

预期4项测试通过；审查report中`additional_fits=0`、`folds=8`、`reduced_feature_count=11`、`all_reduced_columns_reproduced=true`、`original_state_assets_unchanged=true`。完整特征数量及省略清单以实际meta为准，不预填。若不一致须停查归一/输入链路，不能通过放宽容差或直接归因“丢特征”继续训练。

回传`$Out/representation_evidence.zip`及两份`power_representation*.utf8.log`。ZIP只含统计表、参考摘要与清单，不含原特征矩阵/权重。train_user_features仍涉及业务统计，应按私有回收方式传递。

本轮没有新增配对训练命令：待审查回传后才冻结下一次单因素基础对照。预期方向是保持一个固定学习器/参数/分组/采样不变，仅对比完整原表征与11维表征；不按本轮held/相关性排名选特征、不一次加多种loss/data87/模型。方差或相关性只能说明变化/线性关联，不证明因果或可泛化增益；常量列也不能仅由该报告擅自从原状态输入删除。原状态资产继续只读，未来新scaler必须在相应inner训练角色内fit，不直接复用outer缩放当inner训练数据。

## 24. 完整64维：相对幅值＋累计偏差＋训练户DRO新基础方案

新代码`scripts/v3_relative_energy.py`、`scripts/run_v3_full64_energy.py`，独立配置`exp/full64_energy/experiment.json`。模型从完整原64维出发，不再缩减特征；新增机制/公式/风险见exp/README.md。原状态及全部冻结脚本、旧六候选配置不改，已接受三点保留评分。复用已有完整64维B1预测作为对照，不再拟合B1。原正式功率而非较差的11维结果仍是主要收益基线。

模式B：本轮仅静态验证；以下测试/dry-run/训练由用户本机执行。固定primary无候选选型、无网格/种子/阈值搜索，不使用held选择超参；预计8次新功率模型fit、最多800次深度3树fit，0次状态fit。训练内固定回溯是目标优化步骤，不是验证集调参。旧screen不重跑，原representation审查也不重跑。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
$Root = 'outputs_v3/pm01'
$Representation = 'outputs_v3/power_representation01'
$Out = 'outputs_v3/full64_energy01' # 全新目录
python scripts/run_utf8_logged.py --log full64_energy_tests.utf8.log -- python -m pytest tests/test_v3_full64_energy.py -q
if ($LASTEXITCODE -ne 0) { throw 'full64 energy tests failed' }
python scripts/run_utf8_logged.py --log full64_energy_dryrun.utf8.log -- python scripts/run_v3_full64_energy.py --root $Root --representation $Representation --out $Out --dry-run
if ($LASTEXITCODE -ne 0) { throw 'full64 energy dry-run failed; do not train' }
Get-Content -Encoding UTF8 "$Out/plan.json"
```

预期5项测试通过；dry-run为0fit、planned_model_fit_calls=8、reused_control_folds=8、planned_primary_tree_fit_cap=800、state_fits=0，64个原特征名，8组完整train日覆盖。先审阅plan，若仅先回传请提供plan及测试/dry-run两日志。没有新增依赖，使用原冻结环境。

审阅后执行，不修改配置/脚本或重建旧数据：

```powershell
python scripts/run_utf8_logged.py --log full64_energy_run.utf8.log -- python scripts/run_v3_full64_energy.py --root $Root --representation $Representation --out $Out --allow-fits
if ($LASTEXITCODE -ne 0) { throw 'full64 energy experiment failed; preserve partial output' }
Get-Content -Encoding UTF8 "$Out/results/report.json"
```

运行先核验原B1全部8折的复用预测/键/标签/cap，再启动primary；真实fit仅primary8次。ledger中8条control fit_calls=0、8条primary fit_calls=1；tree_fit_calls记录实际尝试次数，tree_stages为接受次数（若回溯失败，两者可能差1）。原完整矩阵与scaler保持，输入对齐与representation audit摘要绑定；所有用户保留，无held校准或输出bus上界。配置/代码/输入SHA发生变化则拒绝复用新plan，无自动续训/覆盖结果。

回收`$Out/full64_energy_evidence.zip`及三份`full64_energy_*.utf8.log`。先核对逐点指标、原状态字节、训练/held差异、目标下降与group权重，再看clear_foundation_improvement。失败则停止，不根据held分数调DRO/能量权重。原状态若仍8/9必须如实保留；研究trace不变不等于真实生产入口回放，deployment_qualified=false始终保留。该程序不生成替换生产状态/功率部署包。

### 24.1 修复旧B1归档契约读取错误（full64_energy01预拟合失败）

旧foundation归档`results/hold_<g>.csv`实际仅有`user_key,timestamp,b1_power,ridge_control_power`；`truth/cap`位于配套`results/hold_<g>.state.csv`。原runner误读前者，旧合成测试也错误地给预测表加上truth/cap，导致测试未暴露真实契约问题。这是实现错误，不是用户数据缺字段。

修复后统一`read_control`从预测表取b1_power、状态表取truth/cap，两者分别核对prepared held键/唯一性，再检查标签/cap与预测有限非负。dry-run与真实run复用同一校验，缺状态文件/列、错序/重复键、标签不符等均在训练前失败。新回归测试严格使用历史四列预测表；当前测试总数为**6项**（取代§24初版5项预期）。

本次traceback发生于全量control复用检查循环，primary训练循环尚未开始：**0次新primary fit、0次B1 refit**。保留`outputs_v3/full64_energy01`及原`full64_energy_run.utf8.log`，不删除、不覆盖、不手改旧plan/SHA。修复仅归档读取与前置校验，loss/参数/采样/状态/验收门槛不变；新runner源码指纹变化，应使用全新`full64_energy02`重新dry-run，不复用01计划。无需重跑pm01、旧screen、representation或B1。

```powershell
git pull --ff-only origin arena/01a0896c-nilm-new
$Root = 'outputs_v3/pm01'
$Representation = 'outputs_v3/power_representation01'
$Out = 'outputs_v3/full64_energy02' # 全新；01及失败日志保留
python scripts/run_utf8_logged.py --log full64_energy02_tests.utf8.log -- python -m pytest tests/test_v3_full64_energy.py -q
if ($LASTEXITCODE -ne 0) { throw 'archive-contract regression tests failed' }
python scripts/run_utf8_logged.py --log full64_energy02_dryrun.utf8.log -- python scripts/run_v3_full64_energy.py --root $Root --representation $Representation --out $Out --dry-run
if ($LASTEXITCODE -ne 0) { throw 'dry-run archive validation failed; do not train' }
Get-Content -Encoding UTF8 "$Out/plan.json"
```

新dry-run预期0fit且8折control归档契约均已校验。确认后按新计划运行：

```powershell
python scripts/run_utf8_logged.py --log full64_energy02_run.utf8.log -- python scripts/run_v3_full64_energy.py --root $Root --representation $Representation --out $Out --allow-fits
if ($LASTEXITCODE -ne 0) { throw 'experiment failed; preserve evidence' }
```

预算仍8次primary模型fit、最多800树fit、0状态fit、0B1 refit。回收02的plan和测试/dry-run日志；若训练完成，再回收02的full64_energy_evidence.zip及运行日志。01失败日志也保留作为重试原因证据。模式B本轮未pytest/训练；静态检查及真实上传归档的标准库契约核验不能替代本机回归测试。
