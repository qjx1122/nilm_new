# Pooled runtime code isolation

## 泛化模型版本命名

- **V1（旧版）**：本 pooled 泛化通用负荷辨识链路，运行时实现位于 `nilm/pooled_runtime`；现有入口包括 `nilm.pipeline.pooled_task` 和 `scripts/run_pooled.py`。
- **V2（新版）**：独立多模型链路，位于 `universal_load_model`，详见 [UNIVERSAL_LOAD_MODEL.md](UNIVERSAL_LOAD_MODEL.md)。这里的 V2 不是此前已删除的 `general_nilm_v2`。

版本命名用于区分链路，不改变现有代码路径，也不代表模型或产物可互换。 训练、留一测试与推理输出的版本记录见 [RUN_PROVENANCE.md](RUN_PROVENANCE.md)。

The pooled/generalization pipeline has a private implementation namespace at
`nilm.pooled_runtime`. Its data I/O, contracts, preprocessing, feature building,
normalization, models, evaluation, threshold/postprocessing and user-config
resolver are copied implementations; internal imports stay inside that
namespace. `nilm.pipeline.pooled_task` imports these private modules, and
`scripts/run_pooled.py` uses the private discovery, config and logging modules.

The single-user pipeline continues to use `nilm.common`, `nilm.data_io`,
`nilm.preprocess`, `nilm.models`, `nilm.pipeline.auto_thresholds`, and the other
original modules. It does not import `nilm.pooled_runtime`. Thus changes to the
single-user implementation do not silently alter pooled behavior, and pooled
implementation changes do not alter single-user behavior.

This is **source-code/runtime implementation isolation**, not end-to-end
operational isolation. Both modes may still read the same raw data, user JSON,
base configuration files, Python dependencies, and output root. The pooled
entrypoint also retains the existing `nilm.pipeline.pooled_task` public API.
Changes intended for both pipelines must now be ported to both implementations
and tested in both suites; divergence is an intentional trade-off of isolation.

`tests/test_pooled.py::test_pooled_runtime_has_private_module_namespace` guards
against accidental pooled imports resolving to single-user modules.
