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
