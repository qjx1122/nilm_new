# 训练和测试产物的版本记录

新运行会在产物目录写入 `version.json`，用于区分执行代码和模型来源。版本名称约定：

- `single_user`：单用户模型链路（`nilm/pipeline/user_task.py`）；
- `V1`：旧版泛化 pooled 链路（`nilm/pooled_runtime`）；
- `V2`：新版独立多模型链路（`universal_load_model`，不是已删除的 `general_nilm_v2`）。

单用户和 V1 的训练、推理任务目录包含 `version.json`，成功运行的 `meta.json` 也包含相同的 `provenance`。V1 留一测试在汇总目录及每折目录均保存 `version.json`，每折 `meta.json` 也包含该记录。V2 的 train、loo、infer 根目录，以及每个留一折目录有 `version.json`；`run_manifest.json` 和模型的 `model_meta.json` 含 `provenance`。这些文件和指标、预测等输出位于同一运行或折目录，不改变现有指标格式。

字段：

- `model_version`：`single_user`、`V1` 或 `V2`；`package_version` 是对应源码包的 `__version__`，**不是 Git 提交号，也不代表某个算法权重版本**。
- `stage`：`train`、`loo` 或 `infer`；`models` 是配置训练/评估的算法名，成功推理时为所用算法名。具体模型选择和配置仍以各自的 `meta.json`、`model_meta.json` 等为准。
- `git.commit`：运行开始时源码所在仓库的完整 HEAD 提交号；`git.branch` 为分支名，detached HEAD 时为 null。以代码位置而非调用命令时的工作目录查找仓库。
- `git.dirty`：运行开始时 Git 工作区是否有已跟踪修改、暂存修改或未忽略的未跟踪文件；可能因为已有产物或文档变更而为 true，不意味着这些文件影响模型。忽略文件不被检查。`true` 时提交号**不能完整描述实际代码或配置**；运行期间的后续修改也不会记录。
- `git.status` 为 `ok`、`partial` 或 `unavailable`；Git 缺失、源码无 `.git`、没有提交或无法读取时，相关字段为 null，`git.reason` 给出原因，不阻断训练或推理。分发源码包、复制文件夹而不带 `.git` 时尤其需要注意。
- 推理的 `training_provenance`（V2 为 `training_provenance_by_model`）来自模型训练时保存的元数据，区别于当前推理进程的 Git 信息。旧模型未保存来源时为 null，不能把当前 Git 版本当成旧模型的训练版本。V2 模型与算法名称的对应关系也保存在 `model_meta.json`。

这些记录不包含 Git diff、被忽略文件、原始数据、依赖锁定或模型权重哈希，因此不是完整的可复现实验快照。历史产物不会被修改或补写；断点续跑跳过既有任务时沿用原产物。执行完成仍应检查各链路原有的完成标记和状态，不能把 `version.json` 的存在当作成功标志。

Windows PowerShell 示例（将路径换成实际运行目录）：

```powershell
Get-Content "outputs\实际运行目录\version.json" -Raw | ConvertFrom-Json | Format-List
```
