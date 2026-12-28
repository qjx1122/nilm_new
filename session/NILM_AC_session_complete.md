# session/NILM_AC_session_complete.md — 会话纪要（只追加，每 session 一条）

## [2026-09-10] 会话纪要（Session 2：数据定义库）
- 目标：新增 NILM 数据定义库 md 文档（模板版，后续用户根据实际项目数据情况修改）
- 本会话角色：资深电力算法专家（默认角色）
- 完成项：
  - 创建 `NILM_DATA_DICT.md` v0.1：9 节模板（标注约定 / 数据源清单 / 粒度与口径 / 字段字典 / 文件组织与命名 / 数据质量规则 / 预处理与特征约定含 NILM_DUAL_SCALER 登记项 / 设备标签库 / 数据集划分与 KPI 口径），全部条目 🔶待确认 + 示例值
  - 登记 BOOTSTRAP.md 台账并升级协议 v2.3（新增台账行 + 修订记录）
  - STATUS.md 任务立项与收尾更新
- 关键决策：
  - 文件命名 `NILM_DATA_DICT.md` 并入台账治理（避免游离于协议外的文件爆炸）
  - 初版全部取值标 🔶待确认——项目尚无真实数据，具体数值无数据支撑，不得作为实验/汇报依据
  - 修改纪律：不删字段行、只翻状态（✅/🔶/❌）、变更记入文内 §9 变更记录
- 未决问题：
  - NILM_DUAL_SCALER 双标定的确切定义（文档按命名给出两种推测，待项目确认）
  - 时间戳语义（周期起始 vs 结束）、功率单位 kW 口径、质量阈值、设备清单——均待用户按实际数据修订
  - `README.md` 仍为 UTF-16 占位，待建项目骨架时重写
- 相关文件/分支：`NILM_DATA_DICT.md`、`BOOTSTRAP.md`、`STATUS.md`、`session/NILM_AC_session_complete.md`｜分支 `arena/01a0896c-nilm-new`（commit 32e3a8e 起）

## [2026-09-10] 会话纪要（Session 3：依据开发指南重构数据定义库）
- 目标：拉取最新代码；根据《工商业负荷辨识算法开发指南》（V2.1）内容重新修改 NILM 数据定义库
- 本会话角色：资深电力算法专家（默认角色）
- 完成项：
  - 拉取远端更新（afb2328→aa62f69，新增 docs/工商业负荷辨识算法开发指南.pdf V2.1，8 页，全文已提取解读）
  - `NILM_DATA_DICT.md` v0.1→v0.2 整体重构（commit a5ceee2）：工商业总线→分路监督辨识契约版，15 节；契约条目标 ✅ 附指南条款号，待核对项标 🔶 并汇总为 §14 OQ-01~10；§15 含 v0.1→v0.2 废弃对照表
- 关键决策：
  - 重构而非修补：指南确立的场景/接口（总线 5min 288 点→分路 15min 96 点 W、user_key 复合键、RE_BUS/RE_BR、run_batch_users.py JSON 配置）与 v0.1 户用假设全面冲突；v0.1 全为 🔶 从未作为事实，故不保留废弃行尸体，以废弃对照表保追溯
  - 上位约束登记：指南及其引用的《数据输入输出及配置要求.md》为最高优先级；后者仓库缺失 → OQ-01，需用户提供
  - 踩坑固化：并行 edit_file 同一文件互相覆盖（last-writer-wins），导致 Session 2 收尾「当前目标/已完成」更新丢失；处置=整文件 write_file 或串行编辑，本轮已修复
- 未决问题：
  - OQ-01《数据输入输出及配置要求.md》缺文件；OQ-02 日级指标 23 vs 25 字段（附件缺）；OQ-03 总线 CSV 实际字段待 schema；OQ-04 时区/时间戳语义；OQ-05 being_time 拼写张力；OQ-06 target_col 回退链；OQ-07 质量阈值定标；OQ-08 PF 符号/Ptotal；OQ-09 气象数据源；OQ-10 NILM_DUAL_SCALER
- 相关文件/分支：`NILM_DATA_DICT.md`、`STATUS.md`、`session/NILM_AC_session_complete.md`、`docs/工商业负荷辨识算法开发指南.pdf`｜分支 `arena/01a0896c-nilm-new`（commit a5ceee2 起）

## [2026-09-10] 会话纪要（Session 4：019ffeb6 分支代码与数据评审）
- 目标：拉取新版本，根据代码和数据检查代码是否存在问题
- 本会话角色：资深电力算法专家（默认角色，兼工程实现工程师探查/验证方式）
- 完成项：
  - 厘清仓库分支拓扑：main 为孤立基点；019ffa35(30 提交) ⊂ 019ffeb6(87 提交)；本 session 分支远端无新提交；本地工作区曾遭快照回退（b93f2a2+陈旧文件），已核实后 reset --hard 对齐远端 576fc90
  - 独立评审 019ffeb6：静态走读 22 模块 + pandas 全量数据审计 5 户 + 全新 venv 复跑测试 180/180 通过 + 800 户端到端冒烟 train+infer OK
  - 发现并实证：🔴W-1 滑窗跨间断（800 户 50.5% 窗口污染、最大 4.99 天、tests 零覆盖）；🟡W-2 SAE 分母 0（应修未修三现）；🟡W-3 配置整节替换致 _default 失效（778 实例）；🟢W-4~7；📊D-1~6（P/(U·I·PF)≈1.065、284x 三列缺失/低覆盖率、PF 封顶等）
  - 专题报告落盘 REPORT_TEST.md；数据侧疑点回填 NILM_DATA_DICT.md（OQ-11/12，v0.2.1）
- 关键决策：
  - 跨分支只评审不合入（无共同历史+用户未要求合并）
  - 评审工作区放 /tmp worktree（79.8MB 树，护快照配额，可重建）
  - W-1 定高危的依据=实证污染率+违反指南§10+影响深度模型指标口径
  - REPORT.md 暂不创建（候选稳定结论两条待用户确认）
- 未决问题：W-1/W-2 修复与重训复核；W-3 合并语义拍板；OQ-01/02 附件缺文件；OQ-11 倍率口径待采集方核对
- 相关文件/分支：REPORT_TEST.md、NILM_DATA_DICT.md、STATUS.md、session/NILM_AC_session_complete.md｜评审对象 origin/arena/019ffeb6-nilm-new｜本分支 commit 见 git log

## [2026-09-10] 会话纪要（Session 5：W-1 修复复核 + 快照回退重建 + ROLE v1.3 执行分级）
- 目标：修复 W-1（分段构窗+单测）后重训深度模型复核指标；执行推送；分析并落盘 ROLE.md 执行环境分级
- 本会话角色：资深电力算法专家 + 工程实现工程师（交付验证优先）
- 完成项：
  - W-1 修复与对照实验（首次完成于本 session 前段）：segment_bounds 原语+分段构窗+接口扩展+13 项守卫测试（193/193）；5 户真实数据前后对照——跨间断窗 1045/1109→0（2842 曾跨 231 天）、2842 幅值四段全线改善（test MAE -15.6%/SAE -30.5%/R² 0.765→0.808、infer 不降）、800 train/val/test MAE·R² 改善+infer F1 0.467→0.750、分类 F1 行为修正（precision 升/recall 回落）如实归因；基线模型前后一致（回归锚）
  - **快照回退灾后重建**（第 2 次回退，恰逢 GitHub token 失效）：未推送 5 commit+`/tmp` 实验现场灭失；按远端 34670d5+会话上下文重建（C1 基线 stat 80/8626 对账一致、C2 重打后 193/193 复验、C4 报告补实录灭失注记），推送 7a2c02f 并 ls-remote 核验
  - ROLE.md v1.3：新增全角色「执行环境分级与协作模式」（A 沙盒自执行默认 / B 用户本地执行）+ 三个技术角色挂接条款；决策依据=本 session 沙盒瓶颈实证与调参教练既有模式
- 关键决策：双模式分级而非一刀切（≤15min 轻量留沙盒）；未推送=随时不存在→推送失败必须下回合优先重试；重要结论当场写 REPORT_TEST.md（/tmp 日志不可依赖）
- 未决问题：W-1 修复是否回推 019ffeb6 上游；800 recall 回落业务拍板；W-2/W-3 未修；778/789 生产口径复核（模式 B 候选）；OQ-01/02/11 外部依赖
- 相关文件/分支：nilm/{common/schema,preprocess/dataset,models/*,pipeline/user_task}.py、tests/test_window_continuity.py、REPORT_TEST.md、ROLE.md、STATUS.md｜分支 tip 7a2c02f 后续提交见 git log

## [2026-09-10] 会话纪要（Session 6：指定用户 789 transformer 重训）
- 目标：用户在 5 户重训任务启动后收窄指示——针对 800080270789 进行 transformer 重训
- 本会话角色：资深电力算法专家（默认）｜执行模式：模式 A（ROLE v1.3）
- 完成项：
  - 789 重训完成（生产配置，~6min）：train F1 0.966/val 0.965/test 0.9623/infer 0.9566（P 0.974/R 0.940）；**开机天 28/28 与修复前历史持平**；日级 F1 中位 0.9673、27/28 达标（最差 7-27=0.739 与其历史真实停机审查互证）；窗口连续性 570/570
  - 判读：789 受 W-1 影响可忽略（14 天连续训练窗）；合法口径基线成立；test R² 0.429 属小样本+漂移非缺陷
  - 专题报告落盘 REPORT_TEST.md（第三专题）
- 关键决策：范围收窄留痕；先核查残留进程再等待（中断只杀客户端，训练孤儿进程存活至完成）避免重复训练
- 未决问题：其余 4 户重训待指示；W-1 回推上游待拍板；REPORT.md 落版待确认（候选三条）；W-2/W-3/OQ 待办
- 相关文件/分支：REPORT_TEST.md、STATUS.md、session/NILM_AC_session_complete.md｜分支 tip 见 git log（本回合全量推送）

## [2026-09-10] 会话纪要（Session 7：ROLE v1.4 执行模式手动配置）
- 目标：修改 ROLE.md，增加可手动配置的执行过程模式（模式 A 沙盒自执行 / 模式 B 用户本地执行）
- 本会话角色：资深电力算法专家（默认）
- 完成项：
  - ROLE.md v1.4：「执行环境分级与协作模式」新增手动配置块——用户任务指令中显式指定「模式A/模式B」，优先级「显式指定 > 自动判定 > 默认 A」；显式 B 免判定直接执行包（只基于用户真实回报继续）；显式 A 但触发 B 类条件时列风险+二次确认（禁止静默执行/降级）；模式随立项记 STATUS，默认模式可经指令+决策记录变更；切换纪律同步更新
  - STATUS 任务⑧登记 + 决策记录
- 关键决策：只增显式通道不改自动判定（向后兼容 v1.3）；两条防呆对应本 session 真实教训（2.5h 级沙盒长跑、模式判定违背用户意图）
- 未决问题：其余 4 户重训、W-1 回推上游、REPORT.md 落版（候选三条）仍待用户指示
- 相关文件/分支：ROLE.md、STATUS.md、session/NILM_AC_session_complete.md｜本回合全量推送（tip 见 git log）

## [2026-09-10] 会话纪要（Session 8：2842 模式 B 重训闭环）
- 目标：重训 2842（用户显式指定模式 B，ROLE v1.4）
- 本会话角色：资深电力算法专家（默认）
- 完成项：
  - 执行包 v1（bash 语法）在用户 PowerShell 报错 → v2 修正（PowerShell 原生命令、base_t5.yaml 入库）
  - 用户 RTX 3080 本地执行成功（全程约 30 秒），实录判读：test F1 0.9833/MAE 91.5/R² 0.810/SAE 0.074、infer F1 0.9897/P 0.984/FP 19/MAE 250.9；W-1 修复三重验证（分段日志 12/7/11/2 段、窗口 4666 个 0 跨间断与沙盒完全一致、早停 epoch 47）；对 B1 历史最好 infer F1 0.9913 实质持平，幅值全面改善；日级 SAE 递增确认 7 月幅值漂移（既有数据侧问题）
  - REPORT_TEST.md 2842 专题结果/结论落盘；STATUS 更新
- 关键决策：执行包默认 PowerShell 优先/bash 备选；配置文件入库优于本地创建（BOM 坑）；2842 基线候选入 REPORT.md
- 未决问题：其余 3 户（800/778/2844）模式 B 重训；W-1 回推上游；REPORT.md 落版（候选四条）；7 月幅值漂移治理；W-2/W-3
- 相关文件/分支：REPORT_TEST.md、STATUS.md、configs/base_t5.yaml｜本回合全量推送

## [2026-09-10] 会话纪要（Session 9：2844 质量门禁拦截归因）
- 目标：用户指令「针对2844用户，详细分析被拦截原因」（模式 A）
- 本会话角色：资深电力算法专家（默认）
- 环境事件：第 5 次快照回退（形态变异：.git 重置回基点、工作区文件保留；fetch+reset 无损恢复）；/tmp 第 4 次清空（venv/worktree/数据全灭）
- 完成项：
  - **数据恢复源确认**：远端分支 arena/019ffeb6-nilm-new（6e3d1aa）含全 5 户原始 data/，git archive 提取 2844 四个 CSV（trains/infers 树哈希一致）
  - 按 run_user_train 原始代码路径沙盒复现门禁，**逐位命中 B1 记载 bus 69.63<70**（DATA_QUALITY_FAILED）；branch 53.29 在其后未触达
  - 归因：得分=100×(1−缺失率)，outlier=0（clip+BOUNDS 钝感）；缺失 0.3037 恰超许可 0.0037（≈0.7 天数据量）；根因=bus/branch 活跃窗口错位（branch 活跃 59 天 bus 全缺，其中 2026-04-09~05-17 连片 39 天落在 bus 7056h 断录坑内；剔除后 bus 得分 99.06）
  - 深层短板：目标 p3+p4（skipna=False）NaN 80.5%→有效标签天仅 30/390（全关 6）；双达标≥70 仅 28/149 天；历史 proportional R² −0.076 旁证
  - 修正 D-5：2844 实为 p3 缺失（63.9%）>p4（29.6%）
  - REPORT_TEST.md 新专题落盘；STATUS 任务⑩完成
- 关键决策：2844 处置三选项（A 补数推荐/B 门禁后移需立项/C 强训不推荐）待用户拍板；min_score 10→70（2026-08-18）使 2844 成为 0.37 分擦线牺牲
- 未决问题：2844 断录待采集方确认（新 OQ 候选）；门禁与时间过滤顺序是否调整；800/778 模式 B；W-1 回推；REPORT.md 落版
- 相关文件/分支：REPORT_TEST.md（2844 专题）、STATUS.md｜本回合全量推送

## [2026-09-14] 会话纪要（Session 10：2842/2844 目标分路修正重跑闭环）
- 目标：用户核查修正「2842→p1、2844→p2」（原 p1+p2/p3+p4 有误）→ 两户重跑（任务⑪，模式 B）
- 本会话角色：资深电力算法专家（默认）
- 环境事件：第 6~8 次快照回退；**附件通道两次灭失**（uploads 在读取前被清空）→ 用户实录改走聊天文字粘贴（已入决策记录）
- 完成项：
  - time_filters.json 修正入库（2842→p1 保留 on_thr 50；2844→p2）+ 字典 OQ-13（v0.2.2）+ 旧口径结论降级
  - 沙盒预检（模式 A 遗留，降级为参照）：2844 拦截复现+branch 53.3→92.1；2842 门禁 PASS/构窗正常
  - 执行包 v3 → 用户 GPU 执行 → 实录判读：**2842 p1 基线成立**（infer MAE 46.6/R² 0.943/SAE 0.0039/F1 0.9895；test MAE 119.5/F1 0.8025；cross_gap=0）；**7 月幅值漂移消失→旧漂移归因 p2 分量（修正的指标侧实证）**；2844 拦截如预期
- 关键决策：跨环境互证方法论再验证（构窗段数/无效天清单/开机分析逐位一致）；778/789/800 目标归属列入用户复核项
- 未决问题：REPORT.md 落版（候选 5）；2844 A/B/C；789/778/800 归属复核；800/778 模式 B；W-1 回推
- 相关文件/分支：REPORT_TEST.md（2842/2844 专题）、STATUS.md、configs/time_filters.json、NILM_DATA_DICT.md v0.2.2｜本回合全量推送

## [2026-09-14] 会话纪要（Session 11：质量报告各自达标天数统计，任务⑫）
- 目标：清洗后数据统计增加总线/分路各自达标天数（用户指令，模式 A 沙盒自执行）
- 本会话角色：资深电力算法专家（默认）
- 完成项：qualified_days_counts（validator）+ HTML 三处呈现 + train/infer JSON 挂接 + 5 新用例；全量 193 测试过；2842/2844 真实冒烟（2844 双达标 74/149 与实录互证；新诊断：双达标瓶颈=总线侧，61 天分路达标而总线不达标）
- 关键决策：同文件并行 edit 禁令（本轮三度竞态、user_task.py 曾损坏）；输出扩展不改门禁/双达标口径；README 免更新
- 未决问题：REPORT.md 落版（候选 6 条）；2844 放行 A/B/C；789/778/800 目标归属复核；800/778 模式 B；W-1 回推 019ffeb6
- 相关文件/分支：nilm/data_io/validator.py、nilm/pipeline/user_task.py、tests/test_quality_stats.py、tests/test_batch.py｜commit 85390f0/0922769 起，本回合全量推送

## [2026-09-14] 会话纪要（Session 12：2844 放行 B 实录判读，任务⑬完结）
- 目标：2844 放行路径 B（gate_scope 门禁后移+缩窗）× 模式 B——用户 GPU 实录判读并完结
- 本会话角色：资深电力算法专家（默认）
- 完成项：实录判读落盘 REPORT_TEST（A 过程逐位互证/B train-val-test/C infer/D 日级/E 结论）；STATUS ⑬完结+TODO 重建；D-7 缺陷登记（日级 SAE 除零伪值）
- 关键结论：工程通道验证成功（2844 首次全程 train+infer OK，门禁/无效天与预检逐位互证）；效果=当前数据上限（infer F1 0.852 初步可用、R² −0.261 幅值不达标）——**放行≠达标，A 补数为幅值达标必要路径**；REPORT.md 候选第 7 条
- 环境事件：第 11 次回退（同前形态，纯指针修复，零损失）
- 未决问题：REPORT.md 落版（候选 7）；2844 A 补数/D-7/分类微调；789/778/800 归属复核；800/778 模式 B；W-1 回推
- 相关文件/分支：REPORT_TEST.md（2844 放行 B 专题）、STATUS.md｜本回合全量推送

## [2026-09-14] 会话纪要（Session 13：日级放行机制 day_gate，任务⑭）
- 目标：分析现行质量放行机制并按用户提案改造（逐天质量分→分别统计达标天→双达标天参与训练+可选开机日占比门禁）
- 本会话角色：资深电力算法专家（默认）
- 完成项：现行放行链 4 层盘点（REPORT_TEST 对照表）；day_gate+min_on_day_ratio 实现（默认关、用户级、优先级 day>train_range>full）；2 个 e2e（196 全过）；两户真实预检（2842 近无感 107/112；2844 池 45 vs 29 天）；文档字典 v0.2.5
- 关键决策/教训：合成劣化数据三连坑（重采样稀释/PF fillna(0)/无效天抢先剔除）→ 判定基准=清洗重采样后数据，劣化段须整段连续 ≥18h
- 未决问题：2844 day_gate 试点拍板；day_gate 全局默认拍板；REPORT.md 落版（候选 8）；D-7/A 补数；789/778/800 归属
- 环境事件：第 12 次回退（同前形态，指针修复零损失）
- 相关文件/分支：nilm/pipeline/user_task.py、configs/default.yaml、tests/test_batch.py｜本回合全量推送

## [2026-09-14] 会话纪要（Session 13 续：2844 day_gate 试点全链路验收，任务⑮完结）
- 目标：2844 切换 day_gate 试点（用户三项拍板：试点+min_on_day_ratio 0.2+全局默认）——配置变更、预检复验、执行包、实录判读落盘
- 本会话角色：资深电力算法专家（默认）
- 完成项：v1 拦截三重修复（base_t5 补 day_gate+2844 用户级显式 true+配置守卫测试，197 过）；执行包 v1→v3；v2 train 判读（池 45 天跨版本逐位互证；p2 更新坐实 32/13 vs 旧 14/31）；v3 infer 判读（F1 0.891/P 0.804/R 0.999/SAE 0.090；失效模式定位=全关天虚报，val 异常同源）；⑮ 完结；字典 v0.2.8（OQ-15）
- 关键决策/教训：base-config 单文件加载坑（全局默认键须同步各 base 配置）；发现层 fail-fast=任一 CSV 违约整目录 INVALID（数据更新后必核文件名契约）；resume 基于 _DONE 产物标记（重复触发无害）；SAE/R² 全关天度量退化
- 未决问题：REPORT.md 落版（候选 8）；全关天虚报治理立项；2844 数据更新方式确认；OQ-15 真实性；D-7/A 补数；789/778/800 归属；OQ-14
- 环境事件：第 13 次回退（新形态：工作区文件清空）+第 14 次回退（旧签名），均指针修复零损失
- 相关文件/分支：REPORT_TEST.md（⑮ 专题+复盘+判读）、STATUS.md、NILM_DATA_DICT.md、configs/{default,base_t5,time_filters}、tests/test_config_defaults.py｜本回合全量推送

## [2026-09-15] 会话纪要（Session 14：REPORT.md 落版 + 全关天虚报治理立项与实现，任务⑯）
- 目标：回收用户四项拍板（OQ-15 假期停产/2844 p2 补数确认/REPORT.md 落版/⑯ 立项）；落版稳定结论库；实现全关日加权
- 本会话角色：资深电力算法专家（默认）
- 完成项：REPORT.md v1.0 落版（8 条，原候选 3/4 按 OQ-13 降级）；字典 v0.2.9（OQ-15 关闭+补数事实）；⑯ 实现（seq 模型 _off_day_weights+model_params 用户级逐键合并+CONFIG_RULES 登记）；6 新测试全量 203 过；执行包 v4 交付（2844 offw3 新输出目录）
- 关键决策/教训：治理选型=训练侧日型加权首选（推理侧规则抑制备选有误杀风险）；权重均值归一+早停不加权=对照纯净；模型 pkl 落时间戳子目录（测试 rglob 定位）；pytorch.org 出口阻断→PyPI cu130 轮子 CPU 回退
- 环境事件：第 15 次回退（旧签名+索引重置全 untracked），reset 8d0692e 零损失；venv/torch 重建
- 未决问题：执行包 v4 实录回收判读；789/778/800 归属复核；D-7/A 补数；W-1 回推；OQ-14
- 相关文件/分支：REPORT.md（新建）、REPORT_TEST.md（⑯ 专题）、NILM_DATA_DICT.md、nilm/models/seq_models.py、nilm/{common/contracts,pipeline/user_config,pipeline/user_task}.py、configs/time_filters.json、tests/test_off_day_weight.py｜本回合全量推送

## [2026-09-15] 会话纪要（Session 14 续：⑯ v4 实录判读——治理 v1 证伪与回退）
- 目标：回收执行包 v4 实录（2844 off_day_weight=3.0）并判读
- 本会话角色：资深电力算法专家（默认）
- 完成项：⑯ v4 判读落盘 REPORT_TEST（机制生效确认/单变量对照/池内外分离/机理四条）；证伪结论=fp 258→299、F1 0.891→0.876、全关日虚报 139→168；配置回退（2844 model_params 移除）；REPORT.md v1.1 第 8 条负结果注记；STATUS 转向方案待拍板
- 关键教训：损失加权≠新信息——训练池少数类 3 天（11%）时加权+均值归一伤多数类+早停交互=全线劣化；池内改善/池外恶化=证伪关键证据
- 未决问题：⑯ 转向拍板（decision_thr_w 30W / ⑮ v3 收官 / 停产日历特征）
- 相关文件/分支：REPORT_TEST.md、REPORT.md v1.1、configs/time_filters.json、STATUS.md｜本回合全量推送
## [2026-09-17] 会话纪要（Session 15：0800 整体低指标重分析与治理路径收敛）
- 目标：用户指令“0800 整体低”重分析；池内/池级错位双问；P0优化与800 PAUSED处置；4户最优回填
- 本会话角色：资深电力算法专家（默认）
- 完成项：
  - 重分析四件套：REEVAL/UPDATE/ROOTCAUSE/FINAL（6维重审，量化train R²<0.35/test0.60/infer0.77天花板，治理排序lag75>通道>阈值>重划分）
  - 划分与错位：SPLIT_REBALANCE（40天42.5%非失衡，50/50丢6天ROI低）+ TRAIN_INFER_REDISTRIBUTION（57% vs 22%池级差35pct，B1 34天29%最优）+ INNER_SPLIT诊断（65%/12%/0%极差）
  - B1/B1b验证：B1 38天57.9%开 vs 19天26%（池级差16pct，transformer test0.60→0.93欠拟合缓解但infer未赢）；B1b stratified_by_state 43/37/42%极差<6pct（0.93→0.65可信化但infer 0.676/0.691未赢，不合入）
  - P0与OFF：lag5 75min P0-1 transformer F1 0.691→0.750 R²+0.105显著达标并全局合入；OFF8 删8关 history 0.783赢但transformer 0.678跌（删关异构，不合入）；T5从头四档证关占比主导test（0%→42% -0.27）但lag可覆盖
  - 二次修正：OQ-16 800不在p1/p2/p3（12篇降级PAUSED），B相0为设计（P0-2单相复用废弃），5户最优→4户最优梳理与执行包，回回归/全量包交付
  - 4户最优全量重跑：base_optimal lag5 4模型 4×2 OK，2842 ridge0.869/0.984( t5 -0.165择优救场, audit6✗待修) 2844 0.678/0.887 778 0.985/0.968 789 0.962/0.984，3×✅
  - **协议违背**：本批专题以 `docs/ANALYSIS_* / EXECUTION_* / PLAN_* / CORRECTION_*` 27新建文件落盘，违背BOOTSTRAP.md“专题报告只追加REPORT_TEST.md只追加不新建”台账，本次按“严格回归”回填
- 关键决策：
  - 800 PAUSED前所有p1历史结论按OQ-16降级（同OQ-13）；重划分仅作30s消融，P0 lag5首试+OFF8作反例
  - B相置0为设计，优化唯一主线=池内删关（B1b→OFF8），P0-2反例归档
  - lag5全局合入（零污染已验），B1/B1b/OFF8均不合入生产（判据F1+0.02）
  - 协议回归：27新建文件内容按7专题追加回REPORT_TEST.md（本回填），后续冻结docs新建，离场自检恢复REPORT_TEST单源
- 未决问题：
  - 800 p4待重定后另立项；2842单户lags白名单追0.989；audit多pred_state修复；D-7/W-2/W-3仍待
- 相关文件/分支：`REPORT_TEST.md`（本回填7专题）/`session/NILM_AC_session_complete.md`/`STATUS.md`/`NILM_DATA_DICT v0.2.10`/`REPORT.md#4`｜分支 `arena/01a0896c-nilm-new` a5508a3起

## [2026-09-17] 会话纪要（Session 16：协议回归——专题落盘违规回填）
- 目标：用户质疑“专题都是新建文件落盘违背BOOTSTRAP.md”→ 按“严格回归”整改
- 本会话角色：资深电力算法专家（默认）
- 完成项：
  - 核验BOOTSTRAP.md台账：`REPORT_TEST.md`“只追加按专题分节不新建文件”+核心约束“会话纪要专题报告一律只写入指定文件只追加不新建”+收尾§3“不新建文件所有专题统一沉淀在REPORT_TEST.md”——2026-09-17起27文件（ANALYSIS 12篇+EXECUTION 7篇+PLAN+CORRECTION等）违背属实
  - 回填：27文件内容按7专题（整体低/划分/B1B1b/P0/OFF+T5/5→4户/4户重跑）追加至REPORT_TEST.md（本session前序7节），保留CONFIG_GUIDE/TECH_DESIGN/PDF等非专题文档，删除违背的ANALYSIS/EXECUTION/PLAN等新建文件
  - 更新：`session/NILM_AC_session_complete.md`补Session15+本Session16；`STATUS.md`决策记录新增“协议回归”条；`git rm`违背文件并推送
- 关键决策：
  - 严格回归=冻结docs新建；违背文件删除归档以REPORT_TEST为权威载体；后续专题一律走REPORT_TEST模板（类型/目标/方法/用户执行命令/结果/是否进REPORT/遗留），执行包命令并入“用户执行命令”字段
  - 不修订BOOTSTRAP台账（维持只追加），以自检清单“专题已追加进REPORT_TEST”作门禁
- 未决问题：无（协议恢复）；后续即按此执行
- 相关文件/分支：`REPORT_TEST.md`/`BOOTSTRAP.md`/`session/NILM_AC_session_complete.md`/`STATUS.md`｜分支 `arena/01a0896c-nilm-new`


## [2026-09-10] V3 方案B实现交付（当前任务）
- 基准：远程最新 cf793104e63f68eaec47ba70e778043def6eed46；V1源码/配置64项SHA256保持不变。
- V3私有运行链路：联合预训练后冻结共享Encoder，状态/功率独立Adapter与任务头分别微调；独立数据快照、输出owner、缓存、模型命名空间及环境规程；未修改V2。
- 模式B：未执行训练、推理、pytest。静态AST解析66个Python文件、运行命名空间隔离及V1基准hash检查通过；不据此宣称精度或隔离运行验收通过。
- 用户执行命令、预期与回收：docs/V3_DUAL_ADAPTER_GUIDE.md。下一步本地跑V3测试与check，先比较V1/无Adapter复制等价，再对照启用Adapter；逐户状态不退化和功率收益均待实录。

## [2026-09-10] V3 Windows 基准哈希兼容修复
- 用户实录：21 passed / 1 failed；失败在V1基准哈希检查，尚无本轮训练结果。
- 静态复核：基准__init__.py的LF SHA256为7336c106…，仅替换为CRLF得到9f446bf5…，与实录完全一致。
- 修复：基准检查仅归一CRLF为LF；原64项基准hash不变，新增换行等价/内容修改仍拒绝的测试；不修改V1文件。不影响原始数据快照的逐字节校验。
- 模式B：未运行pytest/训练/推理；仅AST、差异检查与64项LF/模拟CRLF哈希静态验证。用户需切换独立nilm_v3环境重跑指南第4节，输出用D:/v3b，不用outputs/v3b。

## [2026-09-10] PC-Home已有训练产物审计
- 用户要求先拉最新远端并详细对照V1/V3 LOO/final。ff-only到3357b63；原工作区命名stash保全，缺失且不冲突的原未跟踪文件恢复。
- 未训练/推理/pytest；执行纯标准库ZIP/CSV/JSON审计并校验4162项hash。
- 结果：状态9→6户通过，功率仍4户，V3B未证收益；A/V1四个内层hash差异待解释。final V3功率选Ridge，包内无pkl不能部署验证。
- 报告及下一步：REPORT_TEST.md PC-Home专题、STATUS.md当前续接；脚本与配对CSV/审计JSON随交付推送。

## [2026-09-10] V3功率优化方案专项分析
- pull确认远端51ee9df；未动模型、V1/V2或数据，未训练/推理/pytest。
- 读取V3训练/早停/选模代码并审计A/B共44个外层用户模型记录的分段误差；输出每模型指标/功率分段/Adapter早停账本统计。
- 结论：高低估并存，主要有开机幅值失配；六户两候选均不通过。P0是epoch0回退缺失、目标不一致、状态功率决策耦合。
- 详细原因和分阶段方案追加REPORT_TEST，续接见STATUS。分析脚本scripts/analyze_v3_power_diagnostics.py可复核，原始ZIP未改。

## [2026-09-10] V3功率优化首批实现，模式B
- 按用户要求先pull695cb01并保持模式B；只修改V3和相关脚本/配置/测试/指南，未训练/推理/pytest。
- 交付epoch0安全回退、共享Encoder参考状态头隔离、逐户约束选模/早停、稳健与连续能量窗口消融、完整诊断及逐点对照工具。复杂专家/解冻未混入。
- 静态AST/命名空间/V1基准hash/diff检查通过，不代表运行测试通过；实测收益待用户本地执行指南第10节。
- 续接路径：STATUS.md最新节；实现报告REPORT_TEST.md末节；用户运行docs/V3_DUAL_ADAPTER_GUIDE.md。

## [2026-09-10] 修复用户反馈的两处V3测试缺陷
- 为inner-refit smoke补reference参数化；状态对照仅排除并独立核验fold运行标识，保留全部指标比较。
- 模式B只做静态检查，用户原实录为35通过2失败，修复后运行结果待本地复验。runtime/V1/V2未改。
- 本地恢复快照与Git索引不一致导致首次pull阻塞，已命名stash保全后FF同步；恢复无关报告/PDF，stash保留，不纳入本次提交。

## [2026-09-10] PC-Company V3功率评估
- 已拉ae4b41d，只读7个归档完成清单hash/声明隔离/逐户/分段/账本/final分析；未运行训练、推理、pytest。
- B功率通过4/11，宏rMAE .083133劣于A .077158；final选择Ridge，不证明Adapter改善部署功率。10对外层/final内层任务hash一致，最终包无独立test。
- 详细报告追加REPORT_TEST.md，CSV/JSON在reports/PC_Company_V3_power；现有诊断器仅增加可选归档pattern参数，默认PC-Home行为保持。

## [2026-09-10] safe --no-adapters运行耗时分析
- 从26607f0恢复最新，核对嵌套训练/参考预测/设备/窗口/归档/断点调用链，分析旧无Adapter计时。
- 报告给出立即监控/续跑/延后归档措施与P1联合预测、P2配对预训练、P3对称训练集合复用、P4吞吐改进方案；结构性改动未实施，不改变正式OOF协议。
- 新只读计时工具及历史JSON已交付，未运行模型或pytest。当前safe精确瓶颈待用户日志和硬件信息。

## [2026-09-10] 暂停内层嵌套的功率研发协议分析
- pull a4e5b9c后核查训练/早停/OOF/legacy baseline路由，结论可阶段化研发，但不能取消验证或误用旧baseline称safe。
- 给出训练次数、可比性/泄漏边界、研发进入完整OOF门槛与最小power_dev改造建议；本轮只文档，无模型/配置/CLI功能改动，未训练/推理/pytest。

## [2026-09-10] 分阶段功率研发功能落地
- 按用户要求pull e3becb1并实现D0/D1/D2单层研发、角色保留/输入hash、独立功率指标与参考对照、不可部署研究产物，默认完整嵌套Q保持。
- 专题分析/实现报告追加REPORT_TEST.md，指南第11节给完整模式B本地规程。新增测试但未执行；仅静态AST/隔离/hash/diff，不宣称收益。
- 待用户回收四份测试、D0配对ZIP与比较结果，再决定跨现场/完整嵌套；V1/V2及无关PDF/reports保留。

## [2026-09-10] 修复D0测试夹具遗漏user_balanced
- pull确认6effb3d最新，定位状态标签构造条件，补齐联合监督测试配置，新增研发缺失监督配置前置拒绝。
- 未删除标签保护、未改正式训练语义；模式B只做静态检查，用户重跑四份V3测试再继续。

## [2026-09-10] PC-Company D0评估
- pull20176a7后只读两份研发ZIP，逐点重算、配对身份/参考、分段、日积分和账本审计；详细报告追加REPORT_TEST.md。
- 核心：Adapter回退epoch0，off/on逐点完全相同；870 TF能量低估48.78%，Ridge rMAE略超，均未达功率全部约束；参考状态不变但固定诊断不合格。
- 新分析脚本/明细交付；修比较器Ridge概率空字段并补测试代码（未pytest），未运行模型。后续先robust/energy验证再扩大组数。

## [2026-09-10] 进一步功率达标优化方案
- 从0f2e529审查现有loss与能量独立更新，落盘P0尺度/账本、P1幅值损失、P2能量目标、P3条件残差、P4独立功率表征及发布门禁设计。
- 明确只能严守资格放行，不能无证据承诺所有未知现场误差达标；本轮纯文档，未运行模型/pytest或实现所列新目标。

## [2026-09-10] P0与joint energy功能交付
- 已pull ca6956b，落盘1–9点分析并实现新cap域MSE、Huber/delta、epoch0全量目标/分项梯度账本与同step能量优化；旧profile保持。
- 新配置/CLI/测试与指南第12节已补齐，研究隔离/原验证rank/回退不放松。模式B未跑模型或pytest，只做静态核查。
- 后续等待用户本地五文件测试和配对D0实录，不承诺未知现场误差必然合格，不提前解冻共享Encoder。

## [2026-09-10] 用户新D0 off/cap/huber/joint实录分析
- 保全快照后FF拉远端07e6538；四ZIP训练来源f4710c4。新增只读analyze_v3_p0_results.py及8份机器明细，专题追加REPORT_TEST.md，未修改训练代码。
- 实际开发709，不混旧870；79项SHA、配对身份/reference、328行逐户/40行宏汇总重算、目标账本与每轮104步检查通过。cap回退0；Huber选3、joint选5，验证合格6→7/10，开发反而退化且全部失败。
- joint energy全量梯度与point负向，系数小不代表梯度小；不据开发709调参，不升级正式Q/部署。后续固定方案多组诊断需用户确认。模式B未训练/推理/pytest；两PDF、无关报告与stash原样保留。

## [2026-09-10] D1诊断包审计
- FF拉远端f84d5db，分析dev1_on/20261215_102352_loo_safe_dev_d1.zip。注意仅safe profile、870/709两组，不是前轮Huber/joint扩组。
- 标准库只读复核28 SHA/164指标/10宏汇总与组隔离/账本回退，均通过；两折均epoch0，完整预测分别等于历史dev0_on和p0_off。开发两户均失败，未证明泛化提升。
- 新增fold-aware分析脚本及8份机器表，专题追加REPORT_TEST.md，STATUS续接更新；未训练/推理/pytest，V1/V2及无关改动保留。暂不扩大Q/部署，下一步候选同组D1配对需用户决定。

## [2026-09-10] 下一步D1验证命令
- 从远端确认5bd1bfe最新；指南第13节交付固定870/709的P0四方案D1执行命令、测试/计划/退出码/配对比较/回收规程。
- 新批次目录避免覆盖，默认超参数保持；两组为已见诊断，未运行pytest/模型，不扩大D2/Q。等待用户四ZIP和三个比较日志。

## [2026-09-10] D1配对报错诊断交付
- 用户报off/cap成功生成ZIP后709折pretraining identity mismatch；保护正确停止，当前无ZIP不能确定根因。
- 增强比较器精确差异字段输出、补测试（未pytest）；指南13.4给只读重比命令与回收规程。未改训练/门禁，不先重训，待两个ZIP与具体差异。

## [2026-09-10] reset后重新审计P0 D1
- 用户reset ade6193后，本轮pull确认最新，重新执行只读四方案fold-aware审计。110 SHA、656逐户/40宏指标、六候选折步数与目标代数核验通过，新增分析脚本及明细。
- cap/Huber配对通过但无开发收益；joint709预训练身份及reference显著不同，两折最终均epoch0，不可归为energy改善。全部开发0/2功率合格，暂不扩大评估/部署。
- 追加专题/STATUS，本轮未训练/推理/pytest，未改模型/门槛；下一步待用户决定预训练可复现性/共享冻结快照研发。

## [2026-09-10] 共享预训练快照实现
- 从bf42ac4开始实现V3显式研发快照生产/强制读取、内容key/张量完整性及回执；适配前复用同折底座，默认流程和V1/V2不改。
- 新增测试待本地，指南14节给六文件pytest和固定组新D1完整命令；模式B仅静态检查，无训练/推理/pytest。等待四shared ZIP/三个比较日志，不承诺功率收益。

## [2026-09-10] shared D1分析交付
- FF拉3840fa9，标准库只读四ZIP、8回执；118 SHA/656逐户/40宏汇总及三完整配对通过，未加载权重/训练/推理/pytest。
- 共享机制生效，reference差异0；但cap无变化、Huber/joint709退化，四方案0/2开发功率合格。落盘机器表和专题，暂不扩大Q/部署；后续转验证协议/条件幅值研究需再立项。

## [2026-09-10] 下一步方案实现交付
- 从9b48325实现V3研发训练池内部留组选择（off vs bounded residual），选择冻结后才外层评估；显式CLI/配置，旧默认与V1/V2保持。
- 新残差仅部署可见输入、零初始化/±.1cap信赖域、冻结原功率与状态路径；新增角色/扰动/上界/快照测试及只读ZIP分析脚本。
- 指南15节完整模式B命令；仅静态核验，无pytest/训练/推理，等待一个D0包先验收机制，未知泛化收益不作承诺。

## [2026-09-10] Windows超长快照路径修复
- pull到cb50f69，依据用户Errno2堆栈修V3快照Windows drive/UNC路径处理与预训练前写预检；长路径主要嫌疑但不武断排除权限/磁盘。
- 新路径回归测试与指南15.5短根重试命令；仅静态检查未模型/pytest，保留旧run不resume，等Windows实测。

## [2026-09-10] 修复快照Path导入回归
- 用户实测3 failed/20 passed，定位本人上轮误删Path模块导入；已恢复并补无需模型依赖的绑定检查用例。
- 未运行pytest或模型；请用户先复跑原三文件，成功后再短根新D0，不改数据/算法或绕过测试。

## [2026-09-10] 新selected residual D0只读审计
- FF拉649e5dc，64项SHA、两内部组配对/角色/rank、外层指标及残差步数/目标账本通过；源码增强仅分析脚本，无模型/pytest执行。
- 两内部残差均epoch0，平局off；实际5fit/3预训练，外层709仍原off功率失败。保护机制有证据，但非零残差跨组能力未测到，不能称结构或留组验证已改善泛化。
- 明细4文件落reports/PC_Company_selected_D0，专题/STATUS更新；下一步待pytest及诊断方向确认，不强行扩大Q或换seed/开发标签挑epoch。

## [2026-09-10] 固定epoch候选选择实施
- 从7284997新增显式训练池held组选择off/固定epoch候选；日期验证对fixed仅诊断，旧默认回退保持。候选及预算先注册、外层不选epoch、最终refit同预算。
- 重算旧包输出逐户日期验证/失败频次，定位多户持续退化；分析脚本兼容v1/v2。新测试编写未跑，指南16节完整模式B命令。
- 无新训练/推理/pytest；等待新D0和本地测试，不承诺泛化收益，不扩大部署。

## [2026-09-10] 固定epoch D0产物分析
- FF拉fbc9ccb，只读82 SHA、固定预算/内部配对/边界/角色/rank/外层指标核验。四非零候选确实完成1/3轮，818退化，778 epoch3改善但总体off最佳。
- 实际7fit/3预训练，outer仍off无功率收益；跨批778底座不同不影响本批配对结论。候选无cap边界饱和证据，不追加epoch强求胜出。
- 增强分析表并落盘报告，未加载模型/训练/推理/pytest。后续研究假设需重新预注册，不自动升级部署。

## [2026-09-10] 续接：拉最新并实施后续预注册研发
- 用户要求拉最新、按下一步建议修改并给测试命令；git pull --ff-only确认c05526b最新。
- 实施latent_only条件mask单因素候选；冻结Encoder表征保留，raw/base条件置零，不改MLP形状/初始化/目标/±.1cap/固定预算。旧full默认保留，显式CLI研究隔离，条件声明/账本/只读审计一致性门禁新增。
- 文档预注册8内部held组（原两开发组之外全部组），外层仍原709。扩大的是训练池选择覆盖而非外层评估，不声称新旧包差异为mask收益，不扩Q或部署。
- 新增条件测试并扩fixed/default冻结测试，指南17节完整本地十文件pytest及plan/run/audit PowerShell命令。未运行pytest/训练/推理或加载权重，仅AST/diff检查；实现效果和本地测试均待真实实录。
- 回收完整pytest与plan日志优先，运行后selected_latent_d0 ZIP和审计日志，不需要权重缓存。REPORT_TEST/STATUS已追加。

## [2026-09-10] 用户latent测试失败反馈修复
- git pull确认33e7a9a最新；用户十文件pytest为1失败132通过，仅新条件测试state/reference严格比较失败。
- 夹具reference在冻结前、candidate在冻结后，日志grad_fn差异证实执行条件不同；可能为Transformer fast path舍入差异，未实测误差量级。
- 仅修测试冻结顺序并加冻结参数hash保护，严格相等断言保留，不改模型或放宽生产配对。AST/diff完成；模式B未代跑pytest/模型。要求本地单文件→完整十文件后再plan/run。

## [2026-09-10] 续接：拉取并审计selected_latent D0新实录
- 用户指定selected_latent_d0；FF pull231cc14→1650d93，仅新增35,640,775字节ZIP。
- 模式B只读运行analyze_v3_selected_development.py成功，238 SHA/角色/共享底座配对/latent声明/边界/冻结/预算/step/目标/held与outer复算通过；未pytest/训练/推理、未加载权重。第一次额外读取根version.json不存在，改读development_manifest.provenance，未影响主审计。
- 8内部组9户、25fit/9预训练，16候选32epoch/2952step；三方案均4/9功率通过，off严格最佳。最大修正.050594cap无近界；目标下降不等泛化改善。
- 外层709 off仍功率失败(.109112/2.681304/-13.337768)。与旧包outer/留778底座三hash不同，不能称latent带来外层改善；留818底座相同，本批候选/off配对全部通过。
- 额外源码核验69项原始Git LF hash均不同，但全部匹配CRLF转换后的hash，无未解释差异，dirty=true照实披露，不称独立重放。
- 保存九份结果到reports/PC_Company_selected_latent_D0，追加REPORT_TEST/STATUS。下一步接受候选拒绝，不机械扩Q/部署/epoch；若继续先预注册训练池底座跨组诊断。修复后的pytest实录仍缺。

## [2026-09-10] 续接：用户要求重新分析持续功率泛化差原因
- pull确认4a23db2最新。审查V3预训练、归一化、分组/日期划分、残差冻结、特征读取与实际meta，并对新包9份off逐点复算开关工况误差/训练高分位分段/有效历史比例。
- 新只读脚本diagnose_v3_power_generalization.py与四诊断文件，原REPORT_TEST追加系统归因，STATUS更新。未改模型/训练配置或执行pytest/训练/推理/加载权重。
- 主要证据：81/81训练户-折合格而内部held4/9；开机幅值高估/低估主导，cap归一化未统一目标占比，底座日期验证不是跨组表示选择；当前64维输入无data87，现有d_pf不可冒充。尚无输入特征X证据证明不可辨识或日历捷径。
- 历史长度诊断初版误将pandas微秒asi8与纳秒比较，发现后改为timedelta直接比较并重算，未把错误全1结果纳入报告；最终model验证短历史68.44%，train10.94%/development9.29%，只是上下文差异非因果定论。
- 建议先data87原始覆盖/符号聚合链路审计及单因素配对，再独立研究底座目标/跨组选择；不叠加改动、不按709/870成绩挑策略、不自动扩大Q/部署。完整pytest实录仍待回收。

## [2026-09-10] 续接：全链路根因后的独立功率表示改造
- pull确认67e5a33最新。用户授权改造V3功率同时保护原状态，模式B保持。
- 新independent_encoder研究profile，原Encoder/head/state/reference冻结；deepcopy独立power_tower，预训练或snapshot restore完成后同步，初始化不消费RNG，只有塔接功率梯度。cap边界/目标/固定预算不改，非仅小MLP。未改共享特征/输入/data87或补窗，避免状态基座变化与多因素混改。
- 接通CLI、development、held选择、snapshot复用、final refit、导出/账本和只读审计。训练前后全点reference SHA与原hash守卫，inner/outer off严格state配对；功率选择需救回失败户、保留原通过户、宏rMAE/SAE不增。研究入口底层也拒绝无fixed-selection上下文。
- 新独立塔测试与旧checkpoint外层truth扰动/refit测试扩展；指南18节完整11文件pytest与短根D0 plan/run/audit。AST/V1 baseline hash/namespace/diff通过，旧latent ZIP只读复核238 SHA/原结论兼容。未运行pytest/训练/推理/权重加载，不声称新指标已提升。
- 等待完整pytest/plan，再由用户运行selected_power_encoder_d0并回收ZIP。保护同底座状态不等于跨批历史部署模型身份相同；原状态默认/包不替换，研究包不部署，不扩Q。

## [2026-09-10] 续接：独立功率测试require/requires断言修复
- pull确认2cee9e1最新；用户11文件pytest实录1失败145通过，唯一失败因CLI负例实际文案require而测试期待requires。
- 仅修tests/test_v3_independent_power_encoder.py：四个非法上下文绑定准确expected_error，要求返回码2和对应error文本，不修改生产CLI或放宽门禁。
- AST/git diff --check静态核查，模式B未代跑pytest/训练/推理。请先单文件复测，再完整11文件后继续指南18.5；新功率提升仍待训练实录。

## [2026-09-10] 续接：用户强调先选基础方案、原始版必须明显提升
- git pull确认ddcea29最新；复核原推理状态路径/融合/阈值/时间先验与独立功率选择，以及现有树模型依赖/接口。没有新增模型实现或执行pytest/训练/推理。
- REPORT_TEST追加详细新方案：原状态完整只读服务+独立直接功率GBDT；B1最小固定原始配置先benchmark，B2仅作预注册状态辅助备选并要求物理组cross-fit，避免真实状态/in-sample概率泄漏。不假定树一定有效。
- 基线绑定原正式最终功率，raw/off和Ridge辅助；状态保护须包含原部署决策全链路，不能只冻结head/reference或将新功率反馈给原状态阈值。跨组状态参考必须未见held，最终才绑定已验收状态资产。
- 提出执行前固化的明显收益门槛与G0-G4路线，只有原始基础版过门槛才精调；两候选都失败则停，不追加候选/seed/超参追结果。指出状态OOF refit成本可能远超26，不隐瞒成本；首轮B1避免这部分开销。
- 文档明确新模块与CLI均为拟议未实现，避免假命令；现有独立Encoder不视为已选对方向，新实录/修复后测试日志仍缺。STATUS同步，原默认及V1/V2无改动。

## [2026-09-10] 续接：实施固定功率基础G0/G1
- 远端pull确认897f818最新，新增DirectPower/power_foundation/四阶段CLI及测试；V3正式fold opt-in导出，默认/inner关闭，V1/V2不改。
- 固定8组9户screen，排709/870；G0原recipe正式nested重建需显式接受64套原模型成本；G1固定8B1+8Ridge。状态trace与原meta/资产绑定，只读旁路，不称历史好包已复用或完整部署回放已过。
- 指南§19提供PowerShell测试/plan/prepare/run/audit命令及日志ZIP回收；REPORT_TEST记录边界。模式B仅AST/git diff --check，未执行任何pytest/训练/推理/权重加载；收益和运行正确性待用户实录。

## [2026-09-10] 续接：foundation日志乱码
- 先拉远程至034d5e8，检查V3 logger原始文本正常、FileHandler使用UTF-8；用户通过PowerShell native管道+Tee-Object出现典型错解，未据此改变数据配置或认定训练失败。
- 外置run_utf8_logged.py绕过shell文本解码、UTF-8双写与退出码透传；不改冻结source集合，避免仅日志修复迫使pf01重建。补单测及指南§19.1，保留旧日志/原产物，不绕过冻结校验；模式B未执行pytest/训练/推理。

## [2026-09-10] 续接：自检通过、正式命令误用旧管道
- pull确认cb7e74a最新；回收用户UTF-8中文正常与包装器2测试通过。正式prepare未调用包装器，沿用旧Tee-Object造成错解。
- 判读末尾为torch flash-attention UserWarning被PowerShell渲染为NativeCommandError，缺最终退出码，不能宣布训练失败/成功。文档§19.2补单阶段显式包装与勿并发/重plan。仅文档更新，不改冻结source，不执行训练/pytest。

## [2026-09-10] 续接：G0/G1基础实测审计与停止精调
- pull至9b100cb，读取用户v3_foundation六文件；14+42本地测试通过、三阶段exit0，编码已正常。
- 新增analyze_v3_foundation_evidence.py，只读ZIP核验与重算；系统Python缺numpy且受PEP668管理，改用忽略的.venv安装numpy/pandas运行分析，无模型加载、训练、推理或pytest。72清单SHA/70源码仅换行差异/8组9户29203行/指标与状态策略trace一致。
- B1宏rMAE -27.38%、SAE -9.83%，仍4/9且丢721/778，只有3/8组双误差不增，预注册失败；不改门槛不调参不部署。状态不变但721/753未达F1>.90，且无standalone回放。
- 721/778/818主要真开机幅值高估，单硬门控不具充分机理依据；B2须另预注册cross-fit与预算。REPORT_TEST/STATUS更新，审计小表保存在reports/PC_Company_foundation，原output_tmp未更改。

## [2026-09-10] 续接：按建议实施零fit机制诊断
- pull确认5ad77af最新；新增diagnose_v3_foundation_transfer.py和单测，复用既有ZIP审计、提取inner状态策略表现，读取可选原NPZ前验证SHA/角色/行覆盖，输出逐训练户cap幅值及特征边际覆盖、带清单诊断ZIP。
- 不改冻结源码和历史产物，无训练/推理/权重加载/阈值搜索；明确缺B1训练预测、held仅事后描述、inner选择偏差，B2未启动。
- 指南§20提供模式B测试与本地运行/回收命令，REPORT_TEST/STATUS更新。仅静态AST/diff检查，运行效果待用户验证。

## [2026-09-10] 续接：完整零fit诊断证据分析
- pull至42c0009读取v3_transfer三文件；用户26 passed/47.69s、完整诊断exit0。新增标准库analyze_v3_transfer_evidence.py并运行，8SHA/8私有哈希绑定、角色/表格重算一致；生成reports/PC_Company_transfer小表，原产物未改。
- 明确训练数组未上传仅哈希绑定，不能重算训练分位数/特征覆盖原值，B1训练预测仍缺；本轮无模型加载、训练、推理或pytest。
- 识别inner状态护栏仅1/8满足、721阈值漏检与753误报迁移；幅值支持/边际特征偏移不能一因论，734/828高幅支持薄但818低偏移仍功率高估，753语义count3外推。REPORT_TEST/STATUS追加事实与边界。
- 保持B1拒绝/B2不启动；提出后续另批准最多8次固定B1诊断重建且先复现held、补训练/同户验证证据，尚未实现，不给假命令或当已精调。

## [2026-09-10] 续接：按用户新标准重新验收V3
- pull确认144ec0f最新；新标准F1≥.85/SAE≤.30作为报告层当前政策，其它指标仅诊断；新增policy配置、重评CLI及边界单测，不改冻结模型/原训练/inner选模/G0G1协议。
- 实际执行标准库已有产物重评：foundation原状态8/9，功率原4/Ridge2/B1 4；历史A/B Transformer状态11/11、功率3/11及4/11；Ridge状态5/11功率6/11。跨run不混拼，v3f无LOO不冒充验收，研究reference不混入正式状态。
- 输出reports/PC_Company_acceptance_v2，REPORT_TEST/STATUS和指南§21同步。未执行pytest/训练/推理，测试交用户本地；新报告保留历史passed标签且不篡改基础失败结论。

## [2026-09-10] 续接：新验收标准下至少四个功率基础候选设计
- pull确认a89237e最新，复核原run_pooled_infer完整state→power路径与固定B1实现。只读分析/文档，无模型实现或pytest/训练/推理。
- REPORT_TEST详细提出五个不同机制固定基础候选与全链路诊断/sidecar隔离/泄漏防护/两阶段选择/成本/晋级规则，优先状态无关C1/C2，不把B1重复调参当新方向。
- 保持原完整状态scaler/融合/回归判态/阈值/先验/后处理逐点一致，区分历史11户好状态与当前721失败fold，防全量v3f污染held。候选C3/C5完整状态crossfit额外成本粗估392套，现有轻量OOF不能冒充部署等价。
- 候选和新训练CLI均未实施，原始版先满足全户SAE或预注册明显收益才考虑精调；所有建议不作为已获收益/部署通过声明。STATUS同步。

## [2026-09-10] 续接：实施固定B1诊断与C1/C2最小闭环
- pull确认19bb66a最新，复核原拼接/日切分/scaler/目标/cap恢复接口；新增独立scripts模块与五阶段runner，不动原冻结runtime/runner、旧资产或V1/V2。
- plan绑定源/环境/证据/原始CSV与模型资产SHA；prepare严格复现原矩阵和held行；diagnose8固定B1先复现后补train/val/test及分状态指标。C1块份额/C2背景Ridge各64fit，inner组选型且先锁定后outer；物理不适用/缺完整日则停，不用held调参或删户。
- audit验证角色128ledger、原状态字节/策略与新标准/晋级规则，ZIP不传模型/训练特征；模型留本地。无生产sidecar接入/真实部署回放，不宣称已获收益。无自动中断续训的成本限制已披露。
- 新增测试（含fake128fit端到端）与指南§22 PowerShell/预算/物理授权/回收；REPORT_TEST/STATUS追加。仅AST/git diff --check，按模式B未执行pytest/训练/推理或加载权重。

## [2026-09-10] 续接：修复minloop bool_序列化
- pull确认c4f589c最新，用户1 failed40 passed唯一失败为fake嵌套训练末端audit JSON不支持numpy.bool_。
- promote组比较与所有checks显式转Python bool，原规则/阈值不变；补正反numpy输入严格JSON与原生类型测试，加强端到端report检查。不改原runtime/pf01，不放宽测试或JSON契约。
- 模式B只AST/diff静态核查，无pytest/训练/推理。复测命令交付；若已有pm协议需新目录，禁止改SHA绕过冻结。

## [2026-09-10] 续接：物理前置条件停机定位
- pull确认adbe47c最新；run在C1/C2拟合前物理门禁拒绝。解释4200008006073/train为留出818时训练集合，非锁定818自身。
- 新增外置diagnose_minloop_physics.py与测试，标准库读取SHA冻结prepared，重算并核对违反计数、分户比例/幅度/例子，无fit或权重读取。不动minloop被冻结源/协议、原数据/倍率/容差，故已有pm无需重plan/B1。
- 指南§22.5/REPORT_TEST/STATUS追加回收命令，待真实统计后讨论适用性，不盲放宽或换模型；模式B仅AST/diff，未运行pytest/训练/推理。

## [2026-09-10] 续接：pm_physics01回收分析
- pull至b27328b读取六文件；用户3passed/0.28s、physics诊断exit0，B1八折补证报告全复现。运行标准库表格/原foundation交叉核验，保存三份小表reports/PC_Company_pm_physics01，无模型加载/训练/推理/pytest。
- 135角色行、16违反记录、48跨折示例去重6点；仅734五点/828一点target>bus，无负值，最大17.19%cap但积分影响小。分清稀疏量测不一致与严格物理假设，不自动放宽容差或归咎倍率。
- B1训练63/63通过、val56/63、held4/9，支持迁移缺口非训练拟合不够；true_off极大SAE属近零分母不得误判。数据未含原私有矩阵，明确独立核验边界。
- REPORT_TEST/STATUS追加；诊断补证不再重跑，C1/C2原协议仍停，建议零fit核六点邻域与全用户日积分语义后另预注册功率量测兼容定义。未实施新模型或自动C4。

### 2026-09-10 零fit采样/聚合语义核查交付
- pull当前会话分支后新增scripts/audit_minloop_measurement.py与tests/test_minloop_measurement_audit.py；不改冻结source集合。
- 核对SHA及旧评分bus/truth，固定违反点邻域、全部用户完整日/缺失覆盖（三层分开），记录来源/配置/实际聚合。没有lag搜索、状态对齐修改、标签裁剪、倍率或门禁调整。
- 指南§22.6含PowerShell UTF8测试/运行/回收。仅AST/diff静态验证，未pytest/fit/推理。待本机回传再判断，不重跑已完成B1。

### 2026-09-10 回收measurement诊断结果
- git pull至43826e9，读取v3_measurement ZIP及两日志。本机6passed/0.21s、审计exit0/0fit；本会话未执行pytest/模型。
- 标准库复核ZIP7文件SHA、6点三采样均值/原目标通道和；生成reports/PC_Company_measurement01四份汇总，脚本SHA按Windows CRLF一致。
- 原评分281完整日0超额；过滤前51超额完整日全部未保留到canonical。量测语义风险有形态支持但未证实唯一因果，不修改倍率/状态/标签/旧门禁。
- REPORT_TEST/STATUS已追加。下一步不重跑B1/同一核查、不按held搜索时间偏移；需计量定义证据后另定协议，当前C1/C2继续阻断。

### 2026-09-10 应用用户确认的瞬时bus窗口存在性规则
- 已git pull，远程无新增。按用户“15分钟窗有一个bus瞬时采样>目标即可”复核既有六点；固定[t,t+15min)不改时间戳，3通过3未通过。
- 新增instantaneous_window_check.csv并追加REPORT_TEST/STATUS；不推断分路语义、不把新规则混同旧均值上界，不改冻结runtime/状态/倍率/标签/容差，未pytest/训练/推理。

### 2026-09-10 接受用户关于三点差异可忽略的决定
- 从远程pull，已最新。记录用户授权：剩余三个窗口未通过点不再阻断后续新功率方案，无需继续为其反复补证。
- 保留原数据、三点未通过表及完整逐户评分；不声称已证实误差来源，不拟合新容差、不自动豁免其它异常。
- REPORT_TEST/STATUS追加说明：下一步另预注册量测兼容方案，不直接改旧C1/C2协议或状态/时间对齐。本轮仅文档，无pytest/训练/推理。

### 2026-09-10 回答当前V3相对V1有无大幅改善
- pull已最新；复算Company历史正式11户选定state/power路由，新增current_v1_v3_summary.csv，当前F1/SAE验收而非旧pass。
- 结论：状态小幅提高但非大幅；功率宏误差没有整体改善。最新9户B1仅局部点误差提升，不得和11户V1跨范围算收益。Home对照亦未体现稳定普遍收益。
- 追加REPORT_TEST/STATUS，未训练/推理/pytest，不将最新代码/量测接受决定当实测性能。

### 2026-09-10 原V3状态保护的六基础功率方案实施
- 先pull068b14b；新增exp差异配置、两共享脚本和测试。完整链路归因/机制风险/固定参数见exp/README.md，PowerShell dry-run/测试/训练/回收见指南§23。
- 原runtime/状态/数据/倍率/时间对齐/旧协议不改；新screen取消均值包含前提但不删已接受三点。六模型统一输入、inner角色内scaler/kernel、等户权重，先基础筛选后调优；原state元数据/trace字节保持，不冒充生产入口回放。
- 8组预计448估计器fit，dry-run 0fit；当前只静态检查未pytest/训练/推理，不声称已提高。下一步用户本机先tests+dry-run审阅，再明确allow-fits，返回ZIP/UTF8日志。

### 2026-09-10 审阅六基础方案tests/dry-run回传
- pull7aef007，五文件位于output_tmp/PC-Company/v3_power_screen。9passed/6.95s、dry-run0fit/exit0；本会话无pytest/模型执行。
- 标准库核验Windows CRLF下9份脚本/config哈希、6候选配置语义、56 inner角色物理组隔离、135分布角色、29203 scored行及原协议摘要；输出reports/PC_Company_power_screen_preflight三份复核文件。
- 域外推/日期漂移仍存在，非dry-run失败；不改冻结代码或参数以保留当前plan。可按原命令allow-fits做448估计器基础筛选，0状态fit，状态721原失败不隐藏；回传ZIP/日志后再判收益。

### 2026-09-10 回收六功率screen正式结果
- pull4613523，读取screen_evidence.zip/run日志；独立标准库审计87 ZIP项/83SHA、384角色/448估计器账本、全部内层选择与29203逐点指标/门槛。旧状态trace/meta32次比对通过，未破坏原状态。
- selected宏SAE恶化48.49%、通过4→3，六候选整体宏SAE均差于原基线；确认有效负结果而非指标重算错误，不outer改选赢家、不精调/晋级/重复训练。
- 新增reports/PC_Company_power_screen五份复核表，追加REPORT_TEST/STATUS。下一步建议先审共同11维表征与on幅值迁移缺口，再另定新基础实验；本轮仅已有产物算术复核，无pytest/训练/推理。

### 2026-09-10 实施六方案失败后的表征审查与本机验证入口
- git pull最新c544045；新增外置零fit审查脚本/4项测试，未修改旧冻结代码或配置。
- 原输入矩阵逆scaler/11列对照/训练关联与特征目录/原状态字节保护；不导出NPZ、不fit、不按held挑列。指南§23.1含PowerShell命令与回收；三记录追加。
- 本轮仅AST/diff静态检查，未pytest/训练/推理。下一步用户本机审查回传，再另冻结full-vs-reduced单因素训练，不继续六模型调参。

### 2026-09-10 表征审查回传复核
- pull45013c7；读取representation ZIP/两日志，记录一次缺测试文件失败后4项通过，审查0fit/exit0。标准库核验清单/8折schema与原state摘要，512/4032统计（用户去重576）。
- 64特征省略53、50非恒定，11保留列全部重现；train强关联不证明增量信息，pbus也强关联。
- 同时复用已存在64维B1与11维C02，避免再训练重复已知现象；完整B1仍未过原基线基础收益门槛，不能换成缩减差基线宣传改善。四份复核产物与REPORT_TEST/STATUS追加，无冻结源码改动，无pytest/训练/推理。

### 2026-09-10 完整表征幅值/累计偏差新机制实施
- pull最新ba65768；新增固定能量相对风险+DRO树模型/runner/独立experiment.json/5测试。完整64维矩阵不变，训练户均值仅进loss不进推理；联合目标与训练回溯/投影一致。
- 复用完整B1不refit，仅8新模型fit/800树上限，0状态fit，无held选型或校准。主收益门槛+完整B1非恶化，失败停止。旧六方案/状态/对齐/倍率/冻结source不改。
- 指南§24本机UTF8命令与回收，三记录追加。仅静态检查未pytest/训练/推理，下一步用户本机测试/dry-run后再按固定plan训练，不宣称已有收益。

### 2026-09-10 审阅full64_energy测试与dry-run
- pull7862b9f；读取plan/两日志，5passed7.12s、dry-run0fit/exit0。标准库核验5指纹、原64维顺序、63训练角色/8组物理隔离、29203held覆盖、旧摘要与均值范围，生成preflight审计/训练覆盖表。
- 无源码/config修改，旧plan仍可用；下一步用户本机allow-fits一次8模型/800树上限，复用B1不重训，状态不动；无收益/部署提前声明。本轮未pytest/训练/推理，三记录追加。

### 2026-09-10 修复full64_energy旧预测CSV无truth/cap错误
- pull526664f，核对真实ZIP契约：预测四列、标签另存state.csv。修runner read_control及dry-run前置共用校验，真实schema回归测试6项。
- 真实ZIP标准库验证8折29203键/标签cap，保存archive_contract_fix.json；未pytest/模型执行。此次失败0primary fit/0B1 refit，非模型/倍率问题。
- 指南§24.1提供full64_energy02新plan恢复命令，保留01失败证据，禁手改SHA；损失/参数/状态等不变。三记录追加，待本机测试与新dry-run。

### 2026-09-10 full64_energy02正式结果复核
- pull2f12ba6（ZIP来自be1a8db），6passed2.35s与dry-run/run exit0。标准库独立检查42SHA、8新fit/8复用对照账本、29203预测及全部指标/门槛、原state资产32项比对、800优化记录一致。
- 宏SAE改善18.11%、rMAE30.35%、通过4→5，但失去721/最坏恶化/5组非恶化，未过基础门槛；有局部收益不精调晋级。63训练角色均通过但迁移仍失败，815有能量误差抵消，禁止拼接赢家或held校准。
- 新增reports/PC_Company_full64_energy02七份表及三记录，模型/config不改；本轮无pytest/模型执行，既有实验无需重跑。

### 2026-09-10 基于实际V3链路详析优化方向
- pull最新590e653，审查原pooled_task/loader/normalize/features/OOF/seq_models/audited_power/推理及外置DRO。追加REPORT_TEST详细路线与STATUS，不改冻结源码或配置。
- 确认状态与功率部署耦合边界、cap非目标容量、原64维无data87、聚合前信息缺口、DRO无未见户尺度条件、旧rank与新报告验收不同。事实/假设严格区分。
- 推荐先单因素完整64维+功率私有无标签尺度条件，声明在线/批处理上下文；事件信息次之，网络与loss精调后置。当前无新训练/pytest/推理，已有负结果止损不变。

### 2026-09-10 V3训练用户回归指标差专项
- 用户要求先pull再分析具体原因；从b93f2a2快进至远程e7ff25d，工作区原干净。阅读实际V3及已有训练/验证账本，标准库复算63训练角色SAE/rMAE/R²；未运行pytest、训练或推理。
- 重点纠正“训练用户=训练样本”的混淆：当前外置full64_energy拟合指标很好，held差；原正式Transformer无完整fit回放，不能冒称同样结论。分析损失/指标分母、尺度条件、冻结/限幅、早停/选模、窗口信息与幅值/on-off误差；无单因果断言。
- 专题追加REPORT_TEST，更新STATUS；仅文档变更，建议同模型四集合raw/final诊断，未实现新实验，后续不得自动重跑。

### 2026-09-10 单用户模型批量命令确认
- 用户问auto_run六项auto、stage train、save-config、force是否批量。pull22c5c23已最新；实际代码确认只跑默认733或显式单一user-key。底层run_batch_users省略user-key才是批量逐户独立训练，默认base与auto入口不同，必须提示。
- 已记录batch扫描与配置并集、状态表/质量失败、train阶段范围和写回副作用；提供直接batch与串行逐户auto两种使用方式。只做静态分析，无实际训练/推理/pytest，无功能修改。

### 2026-09-10 批量单用户模型训练参数与一次备份实现
- 用户重申批量入口支持六项auto/数值配置和save-config，并首用户前仅备份一次。pull6c7e29b已最新；实现run_batch_users参数化串行复用auto入口，作用域内共享一次原JSON备份；旧无覆盖批量路径及独立单用户行为保留。
- no-resume不当成force授权；新_DONE检测、用户失败隔离与总体非零退出/CSV。新增8实例mock测试，未执行pytest/模型；AST/diff通过。本机验证及执行命令追加TUNING_GUIDE，专题追加REPORT_TEST并更新STATUS。

### 2026-09-10 批量独立用户模型运行结果总表
- 用户要求pull并汇总全部训练/推理状态、指标、数据时间段和六项自动定参值。pull42dbd36已最新；实现共享只读报告模块，接普通batch与参数化最终收口，保留每用户阶段状态及精确产物来源。
- 三表：summary、model_metrics、data_periods；区分原始/链口径、train/val/test/infer、请求auto与resolved值，无标签/失败不造指标，resume标记；链计数聚合不平均日级指标，日期列表保留不连续事实。保持首用户前一次备份，不改模型算法。
- 新增5项fixture测试但按模式B未执行pytest/训练/推理；AST与diff检查，指南本机命令和报告/STATUS已追加。

### 2026-09-10 批量四文件汇总重做
- 用户指定统一summary_YYYYMMDD_hhmmss目录四文件status/metrics/daily_metrics/data_periods，且不要逐用户批量状态文件。pull2540fdf已最新；共享writer改名并新增daily，各指标行附六项实际定参，时间表保留配置和实际覆盖。
- 参数化子任务改为write_reports=False与临时JSON回传，父任务只写一套四CSV；独立用户模型产物保留，历史报告不清理，备份仍首用户前一次。秒级目录冲突原子递增，避免覆盖。
- 六文件AST与diff检查，报告fixture6项及批量CLI回归已调整但未执行pytest/训练/推理；指南现行章节已替换，REPORT_TEST追加、STATUS同步。

### 2026-09-10 配置文件与data扫描用户来源分析
- 用户问指定time_filters-single的auto批量训练究竟按配置还是data选户。pull成功至3bade3d；代码确认train取配置与data/trains并集排序，infer扫描data/infers，all取三者并集；不是按JSON顺序或仅配置白名单。
- 额外data用户会经auto ensure补默认配置并写入所传single路径；缺数据用户保留失败状态。single文件沙盒不存在，未猜测本机用户名单；只分析未修改选择逻辑、未运行模型/pytest。已追加REPORT_TEST、更新STATUS。

### 2026-09-10 配置用户白名单功能
- 用户要求增加只训练配置内全部用户、排除data额外用户。pull76dd12f已最新；新增可选--config-users-only，统一普通/参数化train/infer/all，保留默认行为。配置缺数据计状态，空名单不回退data，与显式user-key结合须属于名单。
- 保持单次备份/四文件汇总；新增7实例mock测试，AST和diff检查，无pytest/模型运行。使用及本机命令追加TUNING_GUIDE，专题报告与STATUS同步。

### 2026-09-10 batch_metrics两种scope解释
- 用户要求pull并详细分析raw_on_thr与decision+runs。pull84f9a52已最新；实际链路确认分类真值阈值不变、预测阈值和游程不同，raw功率已约束，runs非训练次数/pbus_mode。
- 记录整体chain回归空白是汇总实现、daily链回归保持y/p、整体计数聚合非日均、六参数上下文和按模型/split读表；无用户实际指标附件，不虚构具体结果。仅文档追加REPORT_TEST、STATUS及会话，无训练/推理/pytest/功能修改。

### 2026-09-10 指标表参数来源合并与列精简
- 用户中止仅daily版本后改为batch_metrics和batch_daily_metrics共同删除12请求/配置列，合并六source为无路径文件名param_source。重新pull7096b4e已最新，复用中止留下的未提交改动扩展实现。
- 两表共用最终投影，支持Windows/POSIX、同名去重/缺失空白/异名分号，空表头一致；其他列/表/训练算法不变。新增回归但未跑pytest/模型，AST/diff检查。指南/REPORT_TEST/STATUS同步。

### 2026-09-10 source与param_source相对output_dir
- 用户中止前次路径请求后明确相对路径；重新pull7b3b344已最新（前次只读无改动）。实现两表共同相对路径转换，补全overall raw/chain源文件，daily防止旧source覆盖；infer继承meta用../真实相对来源保留。
- 更新fixture及指南，AST/diff检查，无pytest/训练/推理；其他表与历史CSV不动，专题/STATUS追加。

### 2026-09-10 单用户模型输出清理工具
- 用户中止初次请求后明确独立测试/清理脚本，需日期/具体时间、单/多用户、data全用户或配置名单。重新pull ea373b7已最新；实现独立cleanup_single_user_outputs.py及临时目录回归。
- 默认只预览，执行需双确认；匹配实际输出时间戳与碰撞后缀，完整计划与删除前校验，拒绝危险根/链接，空名单无回退，不改训练链路或配置。提示删除训练产物可能破坏后续推理与旧引用。
- 仅AST/diff检查，未运行pytest/训练/推理/实际删除。TUNING_GUIDE、REPORT_TEST、STATUS已更新。

### 2026-09-10 目标分路内部漂移/时序漂移分析
- 用户重复请求详细只读脚本及四种用户范围。pull66ef615已最新；新增target_drift分析模块和analyze_target_drift CLI；复用加载/目标/配置过滤/参考阈值解析，配置真目标不猜测，不依赖总线，不改生产。
- 固定早期参考与相邻窗口效应量/分布、条件on-off、daily与小时/weekday、coverage/gaps；输出多表/summary/manifest SHA。明确auto无bus上下文、样本门禁、非IID/非因果/energy proxy、all分根不混。
- 新增8合成fixture，AST/diff检查；未运行pytest/真实数据分析/训练推理。指南、REPORT_TEST、STATUS同步，等待用户本机模式B回收。

### 2026-09-10 batch_data_periods来源列统一
- pull cfc7347已最新；按用户要求仅时间段表source改为output_dir相对路径，训练/推理预测文件明确，空来源与空表头一致。
- 更新断言/指南/REPORT_TEST/STATUS，AST/diff检查，未运行pytest/训练推理，不改历史CSV。

### 2026-09-10 用户2842/2844时序漂移回传
- 用户指向output_tmp/analyze_data；pull876d920→b42675d新增九文件。读取全部回传，标准库复核日窗指标/缺口/比较门槛与差值，三源码base SHA经CRLF转换匹配。私有配置/原分路不可独立重算分布，未模型运行/pytest。
- 识别231天共同空窗、target与单分路重复计数；2842需区分开启占比与六月幅值变化，2844关闭周相对参考差异不能当不断漂移、六月低覆盖不能判停机。互补日期现象非物理关系证据。
- 生成reports/target_drift_2842_2844审计JSON及period/selected_windows两CSV，专题追加REPORT_TEST、STATUS更新；不重训/调阈值/删日期，后续优先真实逐点及模型split对齐而非猜测单因果。

### 2026-09-10 数据质量门禁先于漂移分析
- 用户要求目标分路质量不合格不分析；pull4d4e4f5已最新。实现强制整段+日级目标/组成门禁，base/user quality合并，明确网格缺失/配置排除，无有效点失败，合格日不足失败；只合格对象定阈值分析，坏日不重带回。
- 质量失败保留status/quality证据不生成该用户阶段漂移行，不改生产/原始/旧报告；正常零日不被当坏数据，负值遵守allow_negative。新增4合成fixture，AST/diff检查，无pytest或真实数据/模型运行。指南和三记录同步。

### 2026-09-10 漂移分析改为有数据且当天得分达标日
- 远程pull162c174已最新，保留中断时本地改动后继续修改。用户明确逐日口径：目标至少1有限有效点且当天目标/组成分路validator日得分>=quality.min_score，才进入阈值与漂移分析。
- 取消整段质量/min_days对好日的否决；整体报告仅诊断。无数据日不进质量和分析分母，低分日明确排除，日内缺失保留，完整零日是有效观测；无合格日DATA_QUALITY_FAILED。
- 参考/周窗保留日历而非压缩时间，无样本窗省略；修正跨空窗previous画像定位，新增reference_window_id。manifest区分无数据日/低分日/合格日，status给数量。指南新节替代旧整段先判说明。
- 更新/新增回归覆盖无数据日、低分日、全零、日分数边界、整段差但有好日、复合分路负值不可被正和掩盖；AST三文件与git diff --check通过，未执行pytest/模型或真实数据分析，旧回传不改写。

### 2026-09-10 漂移分析CSV表头中文化
- pull远程d19b7ad已最新。新增nilm/analysis/drift_csv.py集中中文映射，仅导出时重命名；8种分析CSV包括空表统一中文表头/UTF-8 BOM，不改计算、数值、枚举值、文件名或历史结果。
- 新增csv_headers.json完整英文→中文对照及manifest语言/映射路径/映射源码SHA；README说明target/阶段/状态/窗口/画像编号及比例单位，指南提示下游读取兼容变化。
- 补充表头和值往返、空表、合成分析及质量表字段覆盖、未知字段报错测试；原CLI失败断言适配中文状态列。AST三文件和diff检查通过，未执行pytest/真实数据分析/模型运行。

### 2026-09-10 全时段目标功率档位区间统计
- pull远程0e26b44已最新；在前次中断的未提交每日区间代码上继续实现本次全时段需求。
- 新增power_bins.csv主表及daily_power_bins.csv明细，仅使用有数据且日得分达标日期的target，按用户/stage分别汇总。固定边界支持--power-bin-edges，自动补无穷尾部，左含右不含，无插值/裁负值/物理档位推断。
- 全段占比按有效点数加权，日明细累加点数/观测时长/估算电量并加权功率均值，记录出现天数、实际纳入天数/总有效缺失点、区间最值、开启点；空区间保留。中文表头/空表schema、README及manifest参数追溯同步，不改生产模型或历史回传。
- 新增回归测试覆盖每日到全段守恒、不同每日点数权重、边界/尾区间、负数/无穷/NaN、空区间及非法参数；原表头覆盖测试自动包含新表。AST四文件与diff通过，未执行pytest/训练/推理/真实数据分析。

### 2026-09-10 全时段目标开机功率区间
- pull远程4cd58e7已最新。按用户要求将power_bins/daily_power_bins改为仅有限且target>=实际开启阈值的开机样本，首界=阈值，仅保留更高配置边界，末界正无穷，左含右不含。
- 区间占比改以全段/当日开机点为分母，区间功率/时长/电量只计算开机样本；新增每日/全段开关点总数、开机天数及NO_ON_SAMPLES状态。全关合格日保留背景但不贡献开机样本，无开机时占比留空而非除零，空区间均值留空。
- 更新中文表头/空表schema/README/指南；全功率旧口径被新节替代，不回写旧结果，不改质量筛日或模型。回归适配开机加权及边界，并增加非10W阈值/全关情形。AST四文件和diff通过，未运行pytest/真实数据分析/训练/推理。

### 2026-09-10 每日启动均值统一档位重构
- pull73656d8；移除旧采样点power_bins/daily_power_bins生成和固定边界CLI。新增power_levels.py，以训练推理全部质量达标目标数据的合并日开机均值拟合用户档位；时间过滤沿用，训练优先去重有限同时间戳，每日等权，统一阈值单独解析记录。默认/强制stage all，单阶段选项明确报错。
- 档位按最大组跨度<=max(100W,0.2*组内最低均值)分组，参数可配、编号升序；未开机日不拟合，全部未开机NO_ON_SAMPLES。power_bins输出统一档位范围/中心/天数占比及溯源；daily目标行新增启动档位/合并日启动均值，组成行留空。不代表启动冲击或设备物理档位，不用于模型校准。
- 档位输入在日质量门禁后收集，不受阶段漂移参考样本不足影响；缺失一侧由status/manifest暴露，不宣称完整覆盖。中文表头/README/指南更新。新增经验分组/防链式合并/全关/中文schema回归；AST五文件及diff检查通过，未执行pytest/真实数据分析或模型运行。

### 2026-09-10 档位独立判定上下限
- pull9347584已最新；保留观测范围/中心/daily分组不变。新增判定裕度参数默认max(30W,中心5%)，下限不低于统一开启阈值，记录原始/最终范围及端点和调整标志。
- 相邻初始范围重叠或接触，在两档观测间隙中点共享切分，边界归高档，保证原样本组别不变；极不对称裕度可能向外调整某端，文档明确非纯裁切。保留间隙和外侧未匹配，不强制最近档。新增冻结均值判档辅助函数。
- 补充重叠/接触/巨大裕度多档/零裕度/阈值夹限/无匹配/非法参数测试，原中文schema测试涵盖新列。AST四文件/diff通过；未执行pytest、真实数据分析或训练推理。详细规则/算例已追加指南。

### 2026-09-10 档位详细设计归档与档位分层划分
- pull远程a94c6c3已最新。TUNING_GUIDE新增完整设计A-F：全量分析输入/日开机均值/排序分组/观测L-U与等权中心/独立裕度与判定边界冲突/数字算例、落盘及新划分配置与限制。
- 新增可选split_strategy=stratified_by_level，当前训练候选日内拟合经验档位，未开机单独分层，每层日期升序比例切分；沿用整日锚定及全局空集修复并校验无日内拆分。默认与已有配置不变，不读取infer或全量分析power_bins。
- 单用户训练新策略拒绝auto开启阈值，各split独立构建特征，样本不足报错不回退。输出power_level_split.json及power_level_split_days.csv并挂入split_decision，反映特征剔除后真实覆盖、稀有档不足/锚定影响。
- 明确目标标签知情分层并非严格未来外推，不宣称完全无test标签参与；禁止根据test分数调容差，pooled_runtime不改。新增3组回归覆盖各档分布、互斥整日、池外目标不参与、缺输入/非法选项、稀有/无效日和部分日锚定。AST四文件及diff通过，未执行pytest/训练/推理/真实数据划分。

### 2026-09-10 单用户与批量CLI开放档位划分
- pull0917e16已最新。两个入口--split-strategy统一引用SPLIT_STRATEGIES，开放stratified_by_level，批量现有透传链路复用；显式固定策略保存逻辑纳入新策略，避免--save-config遗漏。
- 单用户训练前检查最终档位策略+有效开启阈值，非固定正数在overlay/训练前拒绝；批量仍逐户隔离失败。旧策略及默认不变，不改pooled链路。新增CLI转发/overlay不回写/auto阈值提前拒绝无训练回归。
- TUNING_GUIDE Step1c更新完整策略表，加入单用户/批量训练命令、force与save-config语义、固定阈值/JSON参数、实际覆盖审计及标签知情评估限制。AST三文件/diff通过，pytest和训练推理未运行。

### 2026-09-10 V3用户内部档位分层
- pull远程f310d65已最新。共享common/power_level_split.py抽取原单用户日标签算法，V3契约与assign_pooled_splits新增stratified_by_level。仅当前折训练用户独立拟合，各层日期顺序按[1-val_ratio,val_ratio,0]分配，留出组仍全test；不读infer或全量分析表。拒绝训练用户配置auto阈值，未知档位参数报错。
- 预处理保留日目标/特征配置，采用新策略训练用户在折内train/val独立重建特征并限制原候选索引；不变更共享pre，维持V3验证三段和nested OOF。全局空val明确失败，稀有层风险审计不复制日期，默认策略不变。
- 两V3入口新增--inner-split-strategy显式覆盖用户/基础策略；本折输出power_level_split.json/csv及meta字段，light内层同样记录。共享源码纳入cache指纹和group_oof环境清单。指南追加配置/命令/范围/评估边界，未承诺其他auto/质量流程统一。
- 新增tests/test_v3_power_level_splits.py四组覆盖同输入同配额与单用户一致、独立用户档位、整组test、修改留出标签不影响训练日划分、池外日期、稀有/无效层、配置及错误参数。AST九文件/diff通过；未执行pytest/真实数据划分/训练推理，V3既有不部署结论不变。

### 2026-09-10 753档位划分前后双任务回传分析
- 拉取远程后读取output_tmp/753两运行（20261127_171941、20261221_114649）。只读CSV/JSON，不加载pkl或运行训练。生成reports/753_split_comparison详细中文报告、标准库复算脚本、audit.json及test_metrics.csv；脚本实际执行通过原始各split F1/MAE/SAE核验（导出精度容差已说明）。
- 两次cleaned文件SHA一致，但阈值57.086→10W、test日期/训练幅值覆盖和特征隔离均变化，非单因子实验。新Ridge F1 .8401/SAE .00553，Transformer .8063/.07377；旧状态好但功率整体低估，没有模型原口径同时通过F1>.90且SAE<=.20。
- 新Transformer173FN全为10–57.086W低幅样本；Ridge61低幅FN+129关态FP。新整体SAE存在逐日误差抵消；共同test仅7/11、14、15的288点，回归改善仍存在，但不可单独归因划分策略。57.086W重算仅阈值敏感性诊断，不据test改真值阈值凑分。
- 建议先固定物理状态口径/独立日期，再新增低幅困难样本状态头与连续功率解耦、保留短游程护栏、日级能量约束及验证联合门禁；不承诺未来达标，只承诺未联合通过不发布。不改配置/模型/划分，不重训、pytest或推理。报告明确新test已有旧train/val日期、无完整全关日、版本dirty及覆盖限制。

### 2026-09-10 单用户/批量六项CLI逐项优先级
- pull远程已最新。抽取CLI_CONFIG_FIELDS与effective_training_options，先逐项合并显式CLI再校验：auto/0有效，未传继承用户/_default，旧非法同字段可由合法CLI覆盖，避免覆盖前校验提前失败。
- ensure_user_config维持已有用户overlay，新用户保留_default已配置值，缺项才历史auto默认；无配置文件保持原读取/错误语义。档位固定阈值前置检查使用最终合并结果，不再忽略_default。
- 批量入口复用单用户字段映射，维持逐户显式值透传/未传独立配置；save-config备份和最终数值保存语义不变。补六字段参数化/显式0及auto/未传继承/覆盖先于校验/新用户默认回归，指南同步。AST三文件/diff通过，未pytest或模型执行。

### 2026-09-10 档位分层auto阈值：独立训练日校准、一次冻结
- 远程pull已最新。单用户/批量允许on-thr auto配stratified_by_level；数值阈值及其他策略不变。
- 新level_calibration模块：优先splits.train.include，否则按时间/训练比例预留日期，train.exclude及显式val/test日期不参与；整日约束，至少96有限点，高置信才冻结。运行层仅将训练范围内目标分路日质量达标数据送入校准；禁止全池初始自动定阈与二次刷新。
- 最终校准日期锁train，移出val/test，空评估集直接失败；代价是比例/档位覆盖可能偏离期望，不宣称严格未来外推。on_thr_calibration.json与meta记录来源/日期/样本数/置信度/冻结值。低置信不保存回退值。
- .venv安装numpy/pandas/pytest/pyyaml，仅环境依赖不入库；系统pip受PEP668限制后改用venv。早期样本不足测试因先命中无日期分支失败，已改显式训练日期覆盖并通过。
- 实际运行pytest：tests/test_level_calibration.py、tests/test_parameterized_batch_cli.py、tests/test_v3_power_level_splits.py，共27 passed（含真实估计器+分层合成联测、val/test振幅扰动不影响校准、失败保护及CLI覆盖回归）。compileall和diff检查通过。未真实用户训练，无私有原始数据，不承诺用户指标达标。

### 2026-09-10 校准拒绝状态/失败传播修复与总线双基线诊断
- 远程pull至71e011a后修改。CalibrationRejected业务异常、CALIBRATION_REJECTED状态；仅通过后frozen=true，拒绝审计frozen=false/status=rejected保留候选/日期/原因。失败写on_thr_calibration.json，无需删除冻结状态重新auto，未放宽置信护栏。
- 直接子批次失败/空批次返回非零；step2失败终止流程，force/no-resume要求新增_DONE+meta，禁止回退历史完成结果。窗口自检使用选定本次目录。已有用户失败不固化解析配置；新用户原配置初始化逻辑不变。
- 新bus_baselines.py只读分析，接入train和infer，按总线日质量放行，目标关系另需目标分路日达标。日历前日基线/严格过去最近全关日基线；全关需96有限目标点+有效冻结阈值；先比较后更新，不跨运行加载或读取未来数据。自动阈值失败也有前日诊断，未接受阈值不标全关。
- 输出bus_baselines/{daily.csv,comparisons.csv,curves.csv,summary.json,report.html,latest_off_bus.csv(有确认全关日时)}，中文表头UTF8-BOM。统一物理W与15min积分kWh，负差保留，缺点不补零/不外推，共同点和完整日电量分开；曲线Pearson/MAE/RMSE、跨日总量相关。仅诊断相关非因果、不参与训练或定阈。
- 新建隔离.venv安装numpy/pandas/pytest/pyyaml。初次原测试2失败是旧fixture缺rows及旧失败仍返回0断言，更新真实返回契约后通过。
- 实跑相关pytest五文件36 passed：双基线严格历史/不合格前日不回退/低质量目标不分析/缺点不判全关/签名电量/单位PTCT/无分路/空质量、校准状态/失败不保存/旧_DONE保护、既有参数透传及V3档位回归。compileall及git diff --check通过。未使用私有789原始CSV训练，未宣称真实指标提升。

### 2026-09-10 总线诊断V2：全训练CSV/上一合格日/精确输出契约/kW
- 远程pull至9974af7后修改。训练两处诊断传入全CSV范围，不按train.include/exclude或split裁剪；推理仍自身范围。仅总线达标日产生记录，目标另需分路日达标；基线从日历前一天改上一合格总线日，可跨缺口与坏日。
- 全关基线保持严格过去、先比后更新，未接受阈值/不完整目标日不确认全关。三主CSV精确中文列：comparisons每日两行状态常规基线/全关基线，curves每日96行并排双基线，daily保持六列。无基线对应字段空，零分母占比空，签名负差保留。
- 分路已kW，不再作为W积分；总线经PTCT转kW后直接使用；sum(kW)*.25为kWh，占比为小数。保持原branch_scale一次处理和训练阈值原生单位比较，不修改训练算法或配置。曲线关系移relationships.csv，跨日能量相关保留summary及HTML。
- .venv隔离安装numpy/pandas/pytest/pyyaml；相关五文件pytest实跑37 passed（含新精确列契约、跨坏日基线、全关严格历史、目标缺失/低质量、无基线、零分母、不完整日留空、PTCT/分路kW真实hook及训练调用范围AST契约）。compileall/diff通过。无用户原始CSV真实训练，不声称用户产物已重算。

### 2026-09-10 总线诊断V3主表去重与目标前向填充
- pull远程05f7146后修改。comparisons每日一行，删除状态列，新增最近全关日期；常规基线日期/电量与全关日期/电量并排，计数仅常规基线。relationships仍保留双基线关系，summary按去重日期汇总。
- 质量判定后，仅目标合格日内按时序ffill，日初/整日缺失不填、不跨日、不用未来、不填不达标目标；诊断副本用于曲线/电量/占比/有效点数。原数据和训练标签不改，全关确认仍要求填充前96完整点，不因补点伪造全关。
- 实跑相关五文件pytest39 passed；覆盖单日一行、精确列、全关日期严格过去、连续缺点前填、电量一致性、输入不变、无跨日/无整日填充/质量门禁和不凭填充更新全关。compileall、diff检查通过。未真实训练或重算用户私有CSV。

### 2026-09-10 总线诊断V4总线缺点前填
- pull至c1953fb。总线合格日内ffill，先质量判定再诊断补点；不跨日/不补日初无前值/整日缺失或不达标日期，不虚构未找到的基线。
- 在曲线层填充后统一重算comparisons能量、差值、占比及其他诊断输出，原始数据和训练数据不改，summary记录总线填充点数；目标及全关判定原规则不变。
- 实跑相关五文件pytest41 passed；新增总线连续缺点、基线同步填充、电量/变化/占比一致性、输入不变及日初/整日/质量边界测试。compileall/diff通过。无私有CSV真实训练或历史产物重算。

### 2026-09-10 总线诊断V5节假日全关保护/日初后填
- 远程pull872d011。新增核心依赖chinese-calendar>=1.12.1,<2，按大陆官方放假安排识别：官方放假全关日不替换最近全关基线；普通周末/调休工作日可更新。节假日日统计和常规基线仍保留，未有有效全关记录不兜底；日历未覆盖年份保守跳过更新并summary审计。
- 合格总线/目标日内ffill后bfill，内部优先前值、日初无前值用下一个有效值；不跨日/不补整日缺失/不绕质量门禁。模型和原始数据不变，全关确认仍要求填充前目标96点完整。
- .venv安装新依赖并验证：1.12.1覆盖2004–2027，元旦官方放假/Jan4调休工作日/普通周末识别；2035未覆盖有明确审计。实际相关五文件pytest44 passed，覆盖节假日保留日统计但不更新、此前全关延续、普通周末与调休、无先前基线、未知年份、前后填优先级和全关保护。compileall/diff通过。未真实用户训练或私有CSV重算。

### 2026-09-10 批量decision+runs整体回归指标补齐
- 远程pull最新后修改batch_report，只读报告层。链分类仍累计混淆计数；同运行/模型/split优先继承整体raw回归，日级日期点数可用时核对范围，排除日期无法确认时不强拼。
- 缺失/非有限项或范围不符，流式读取当前运行逐点功率，匹配模型/split/有效标签/状态、排除日期并校验混淆计数与可用日期点数后补缺；不平均每日指标，不状态门控功率，不读模型/重训/找历史。保留空值并report_warning说明无法匹配原因。
- 新增regression_source（相对路径，多来源分号）及regression_scope，原source保留分类来源。EPS/MAPE/零方差R2与既有评估注册表一致，Welford计算目标方差。历史导出舍入差异明确文档。
- 实跑六个相关测试文件60 passed，包括新增5个报告用例：精确匹配与分类不变、逐点重算对照注册表/SAE不平均、infer排除/缺标/非有限、日期范围冲突留空警告、部分回归源缺项补齐及来源。compileall与git diff --check通过，无真实用户训练或批次产物重写。

### 2026-09-10 批量入口显式多用户选择
- pull最新817296e后新增run_batch_users.py --user-keys KEY1 KEY2...，与旧--user-key互斥；格式验证/去重，train/infer/all及普通/参数化两路径统一选择，仅运行所选户。旧单用户与未指定扫描逻辑保留。
- config-users-only逐项校验所选用户；backend对显式选择中的缺目录用户逐户逐阶段记录DATA_MISSING_BUS，避免部分成功时漏报。继续失败隔离、原参数优先级、断点/force和汇总机制，不新增并行训练。
- 新增tests/test_multi_user_selection.py：三stage普通CLI透传去重/参数化仅所选、互斥/空列表/非法格式、config-only全量前置校验、后端各阶段缺户与排除额外目录。实际相关七文件71 passed；compileall/diff通过。测试均mock编排或合成报告，无真实用户训练/推理。

### 2026-09-10 batch_metrics链功率硬门控重算
- pull最新2e5f683。删除链行复制raw回归分支，强制本运行逐点最终状态硬门控pred（关=0/开=原值），target不变，按模型/split重算五项；不重阈值/游程，不平均日指标，不改变分类计数及raw指标。
- 缺功率/状态或非0/1状态不接受，保留既有排除日/有效样本及混淆矩阵/日期点数核对，不匹配留空警告，严禁回退未门控回归。regression_scope=final_state_hard_gated_power、source为逐点文件。日级仍原始功率，显式raw_power_no_state_gating区分。
- 实际七文件pytest74 passed：新增真实状态关且预测很高的训练/推理对照注册表、漏报真值不门控、开态负功率保留、train/test/model隔离、原raw不变、无状态不继承raw及既有范围/排除校验。compileall/diff通过，未真实训练或重写用户历史报告。

### 2026-09-10 load_iden_data87启动关联与主线集成专题报告
- pull最新1a5a4fc后只读审计feature87.py/feature87_detector.py、user_task、加载/特征/评估和现有说明。专题reports/feature87_start_event_study/README.md，配audit.py及audit.json源码指纹/合成证据。
- 结论：已有诊断MAD+模板但未进入主模型；真实87性能无数据证据。指出质量掩码未传入87、全范围混合评估、参考>与主线>=、候选最低点回溯/可用时刻、精确5min模板对秒抖动敏感、零启动期误报空缺、贪心匹配非最大匹配、文档尺度下限不符等。
- 报告给出物理/数据契约、流式因果检测、15min时间语义与标签区间、影子检测→因果特征→辅助头→谨慎融合/硬门控、train内OOF/冻结画像/新留出、事件与逐点状态和原始/门控回归联合验收；不承诺F1/SAE提升，不改10W真值或生产代码。
- 实跑既有feature87两文件pytest6 passed；专项6个合成探针通过（匹配10min贪心TP1而最优2、阈值相等参考偏移、合并时刻回溯、1秒抖动、零参考期有候选但FP空、尺度floor代码阈值-6而文档隐含-1）。compileall/diff通过。未加载pkl/未真实用户训练或重算指标。

### 2026-09-10 feature87逐文件数据字典更新
- pull最新185b1e6，核对feature87两模块及主线调用，专题README新增第10节：9个常规文件+detector_status条件文件的逐列含义/单位/公式/空值/生成路径及文件间交叉校验；澄清固定-100与MAD模板两条链、画像训练范围、就绪非电气质量、score非概率、空参考处理差异、符号时差非在线延迟及残留文件风险。
- 新file_contract_audit.py在临时目录执行合成train/infer/缺画像路径，产出file_contracts.json列名/行数/顶层键/参数证据；核对profile三点长度、comparisons追加列与推理无参考监督指标空值。未改生产代码/模型或用户产物。
- 现有6项feature87单测通过，原6风险探针通过，新增文件契约脚本通过，compileall/diff通过。环境重新建.venv，仅安装分析测试依赖。未真实用户训练/性能验收。
