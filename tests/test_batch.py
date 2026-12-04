"""端到端：多用户批量 + 单用户模式 + 失败隔离 + 断点续跑（指南 §12/§13）。"""

import json
from pathlib import Path

import pandas as pd

from nilm.common.contracts import INFERENCE_RESULT_REL, Status
from nilm.pipeline.batch import run_batch

from conftest import USER_KEY, write_user_dir

OTHER_KEY = "800080252842_4206894986488"


def _setup(tmp_path: Path):
    """两个合法用户 + 一个非法目录 + 一个缺总线用户（trains/infers 各一份）。"""
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    write_user_dir(data_root, OTHER_KEY, days=21, seed=7)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    write_user_dir(data_root, OTHER_KEY, days=21, seed=7, mode_dir="infers")
    (data_root / "trains" / "bad-name").mkdir(parents=True)          # INVALID_USER_DIR
    d = data_root / "trains" / "111_222"                             # DATA_MISSING_BUS
    d.mkdir(parents=True)
    return data_root


def test_batch_multi_user_isolation_and_resume(tmp_path, base_cfg_file, time_filter_file):
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"

    # —— 首次执行：train + infer ——
    info = run_batch(time_filter_file, base_config_path=base_cfg_file,
                     data_root=data_root, output_root=out_root,
                     stages=("train", "infer"))
    table = pd.read_csv(info["status_csv"])

    def row(uk, mode):
        sel = table[(table["user_key"] == uk) & (table["mode"] == mode)]
        assert len(sel) == 1, (uk, mode, table)
        return sel.iloc[0]

    # 两个合法用户训练 + 推理都成功；user_id 字段按接口输出（§0）
    for uk in (USER_KEY, OTHER_KEY):
        r_tr, r_in = row(uk, "train"), row(uk, "infer")
        assert r_tr["status"] == Status.OK, r_tr["message"]
        assert r_in["status"] == Status.OK, r_in["message"]
        assert r_tr["user_id"] == uk.split("_")[1]

    # 失败用户状态码正确，且不阻塞其他用户（§13）
    assert row("bad-name", "train")["status"] == Status.INVALID_USER_DIR
    assert row("111_222", "train")["status"] == Status.DATA_MISSING_BUS

    # 输出契约：predictions/inference_result.csv（§2.3）
    infer_dirs = sorted((out_root / USER_KEY / "infer").iterdir())
    result_csv = infer_dirs[-1] / INFERENCE_RESULT_REL
    assert result_csv.exists()
    res = pd.read_csv(result_csv)
    assert list(res.columns) == ["timestamp", "user_id", "target", "target_state",
                                 "on_thr_w", "pred", "pred_state",
                                 "decision_thr_w", "pred_prob"]
    assert (res["user_id"].astype(str) == USER_KEY.split("_")[1]).all()
    assert len(res) > 0
    # 阈值列自描述：on_thr_w=真值判态；decision_thr_w 缺省=on_thr_w
    assert res["on_thr_w"].nunique() == 1 and res["decision_thr_w"].nunique() == 1
    # 概率取值域 + 与 on_thr_w 决策边界一致（p>=0.5 ⟺ pred>=thr）
    assert res["pred_prob"].between(0.0, 1.0).all()
    # 状态真值：有 target 处为 0/1，与二值化口径一致
    have = res.dropna(subset=["target"])
    if len(have):
        assert set(have["target_state"].unique()) <= {0, 1}

    # 训练产物完备性（§1/§4/§9：配置快照/schema 报告/质量报告/可辨识性/聚合策略）
    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    for fname in ["meta.json", "metrics.json", "comparison.csv", "comparison.md",
                  "data_schema_report.json", "data_quality_report.html",
                  "identifiability_report.json", "agg_strategy.json",
                  "train_window_index.csv", "metrics_by_split.csv",
                  "metrics_daily.csv", "branch_sessions.csv", "_DONE"]:
        assert (train_dir / fname).exists(), fname
    train_version = json.loads((train_dir / "version.json").read_text(encoding="utf-8"))
    infer_version = json.loads((infer_dirs[-1] / "version.json").read_text(encoding="utf-8"))
    assert train_version["model_version"] == "single_user" and train_version["stage"] == "train"
    assert train_version["git"]["commit"] and train_version["models"]
    assert infer_version["training_provenance"] == train_version and infer_version["stage"] == "infer"
    assert infer_version["models"] == [json.loads((infer_dirs[-1]/"meta.json").read_text())["model"]]
    assert json.loads((train_dir/"meta.json").read_text())["provenance"] == train_version
    ident = json.loads((train_dir / "identifiability_report.json").read_text(encoding="utf-8"))
    assert ident["identifiable"] is True            # 合成数据高相关，应可辨识
    # 质量报告带清洗后数据统计（总天数/全关天数量/全关天清单）
    meta_q = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))["quality"]
    for kind in ("bus", "branch"):
        cs = meta_q[kind]["cleaned_stats"]
        assert cs["total_days"] > 0
        assert cs["all_off_days"] == len(cs["all_off_dates"])
    # branch 报告=有效通道（目标通道）口径 + 双达标天统计（总/全关/训练/验证/测试）
    assert meta_q["branch"]["target_cols"]                 # 记录了配置目标分路
    qs = meta_q["branch"]["qualified_days_stats"]
    assert qs["total_days"] > 0
    assert qs["train_days"] > 0 and qs["val_days"] > 0 and qs["test_days"] > 0
    html = (train_dir / "data_quality_report.html").read_text(encoding="utf-8")
    assert "清洗后数据统计（总线与分路同时达标的天）" in html
    assert "双达标天每天数据详细情况" in html
    assert "是否为全关日" in html and "全关日阈值" in html and "所属数据集" in html
    # 明细 CSV：列结构 + 汇总一致性
    qd = pd.read_csv(train_dir / "qualified_days_detail.csv")
    assert list(qd.columns) == ["date", "all_off", "on_thr_w", "dataset"]
    assert len(qd) == qs["total_days"]
    assert int((qd["all_off"] == 1).sum()) == qs["all_off_days"]
    assert qd["dataset"].str.contains("训练集").sum() == qs["train_days"]
    # 逐天质量表 + 各自达标/双达标统计 + 建议（新增产物与 HTML 段；任务⑫起含各自达标天数）
    assert "每天数据质量情况" in html
    assert "总线达标" in html and "分路达标" in html and "同时达标" in html
    assert "训练数据集划分与模型训练建议" in html
    dq = pd.read_csv(train_dir / "daily_quality.csv")
    assert {"date", "bus_score", "branch_score", "score_threshold",
            "qualified"} <= set(dq.columns)
    assert set(dq["qualified"].unique()) <= {0, 1}
    assert meta_q["branch"]["both_qualified_days"] == int((dq["qualified"] == 1).sum())
    assert (train_dir / "quality_advice.json").exists()
    # 无效通道（非目标）已丢弃：清洗产物与开机分析只含目标通道
    tcols = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))["target_cols"]
    sessions = pd.read_csv(train_dir / "branch_sessions.csv")
    assert set(sessions["branch"].unique()) <= set(tcols)
    cleaned_br = pd.read_csv(train_dir / "cleaned" / "branch_cleaned.csv")
    assert set(c for c in cleaned_br.columns if c != "timestamp") == set(tcols)

    # 推理侧质量报告（有分路数据时产出，与训练同构 + infer 切分统计）
    infer_dir2 = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    assert (infer_dir2 / "data_quality_report.html").exists()
    meta_i = json.loads((infer_dir2 / "meta.json").read_text(encoding="utf-8"))
    qi = meta_i["quality"]
    assert qi["bus"]["cleaned_stats"]["total_days"] > 0
    assert qi["branch"]["qualified_days_stats"]["infer_days"] > 0
    html_i = (infer_dir2 / "data_quality_report.html").read_text(encoding="utf-8")
    assert "清洗后数据统计（总线与分路同时达标的天）" in html_i
    assert "推理集" in html_i
    qd_i = pd.read_csv(infer_dir2 / "qualified_days_detail.csv")
    assert (qd_i["dataset"].str.contains("推理集")).any()
    sessions_i = pd.read_csv(infer_dir2 / "branch_sessions.csv")
    assert set(sessions_i["branch"].unique()) <= set(tcols)
    cleaned_br_i = pd.read_csv(infer_dir2 / "cleaned" / "branch_cleaned.csv")
    assert set(c for c in cleaned_br_i.columns if c != "timestamp") == set(tcols)
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["best_model"] in meta["models"]

    # —— 断点续跑：再次执行全部跳过（§13）——
    info2 = run_batch(time_filter_file, base_config_path=base_cfg_file,
                      data_root=data_root, output_root=out_root,
                      stages=("train", "infer"))
    table2 = pd.read_csv(info2["status_csv"])
    ok_rows = table2[table2["user_key"].isin([USER_KEY, OTHER_KEY])]
    assert (ok_rows["status"] == Status.SKIPPED_RESUME).all()

    # —— 原始数据目录不得被改动（§13）——
    assert sorted(p.name for p in (data_root / "trains" / USER_KEY).iterdir()) == \
        sorted(p.name for p in (data_root / "infers" / USER_KEY).iterdir())


def test_force_rerun_ignores_done(tmp_path, base_cfg_file, time_filter_file):
    """force=True：已有 _DONE 产物仍强制重新训练+推理，产物写入新时间戳目录。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"

    # 首次执行完成（产生 _DONE）
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])
    n_train_1 = len(list((out_root / USER_KEY / "train").iterdir()))
    n_infer_1 = len(list((out_root / USER_KEY / "infer").iterdir()))

    # force 重跑：不得出现 SKIPPED_RESUME，全部重新执行为 OK
    info = run_batch(time_filter_file, base_config_path=base_cfg_file,
                     data_root=data_root, output_root=out_root, stages=("train", "infer"),
                     user_keys=[USER_KEY], force=True)
    table = pd.read_csv(info["status_csv"])
    assert (table["status"] == Status.OK).all(), table
    assert not (table["status"] == Status.SKIPPED_RESUME).any()

    # 产物新增时间戳目录（历史产物不被覆盖删除）
    assert len(list((out_root / USER_KEY / "train").iterdir())) == n_train_1 + 1
    assert len(list((out_root / USER_KEY / "infer").iterdir())) == n_infer_1 + 1


def test_force_overrides_resume_default(tmp_path, base_cfg_file, time_filter_file):
    """force 优先级高于 resume：resume=True + force=True 仍重跑。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train",),
              user_keys=[USER_KEY])
    info = run_batch(time_filter_file, base_config_path=base_cfg_file,
                     data_root=data_root, output_root=out_root, stages=("train",),
                     user_keys=[USER_KEY], resume=True, force=True)
    table = pd.read_csv(info["status_csv"])
    r = table[(table["user_key"] == USER_KEY) & (table["mode"] == "train")].iloc[0]
    assert r["status"] == Status.OK, r["message"]


def test_split_and_daily_metrics_csv(tmp_path, base_cfg_file, time_filter_file):
    """训练：三阶段（train/val/test）指标 + 每模型每天指标落盘；推理：日级指标落盘。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])
    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    models = meta["models"]

    # —— 三阶段汇总：每模型 train/val/test 各一行，指标列非空
    by_split = pd.read_csv(train_dir / "metrics_by_split.csv")
    assert set(by_split["model"]) == set(models)
    for m in models:
        assert set(by_split[by_split["model"] == m]["split"]) == {"train", "val", "test"}
    assert {"mae", "rmse", "r2", "sae"} <= set(by_split.columns)
    assert by_split["mae"].notna().all()

    # —— 训练日级指标：model × split × date；每天点数总和 = 各切分样本数
    daily = pd.read_csv(train_dir / "metrics_daily.csv")
    assert {"model", "split", "date", "n_points"} <= set(daily.columns)
    assert set(daily["model"]) == set(models)
    for s, n in meta["split_sizes"].items():
        one_model = daily[(daily["model"] == models[0]) & (daily["split"] == s)]
        assert one_model["n_points"].sum() == n, (s, n)
    # 日级与整段一致性：test 全段 mae 应落在该模型各日 mae 的 [min, max] 区间
    t = daily[(daily["model"] == models[0]) & (daily["split"] == "test")]
    whole = by_split[(by_split["model"] == models[0]) &
                     (by_split["split"] == "test")]["mae"].iloc[0]
    assert t["mae"].min() - 1e-9 <= whole <= t["mae"].max() + 1e-9

    # —— 推理日级指标：单模型 × date
    idaily = pd.read_csv(infer_dir / "metrics_daily.csv")
    assert {"model", "date", "n_points"} <= set(idaily.columns)
    assert idaily["model"].nunique() == 1
    assert len(idaily) == idaily["date"].nunique()


def test_branch_sessions_artifact(tmp_path, base_cfg_file, time_filter_file):
    """训练与推理前的分路开机分析产物：结构、状态取值、整天关机行覆盖整天。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])
    for mode in ("train", "infer"):
        d = sorted((out_root / USER_KEY / mode).iterdir())[-1]
        f = d / "branch_sessions.csv"
        assert f.exists(), f
        df = pd.read_csv(f)
        assert {"branch", "date", "session_id", "state", "start_time", "end_time",
                "duration_min", "p_min_w", "p_mean_w", "p_max_w",
                "energy_kwh", "n_points"} <= set(df.columns)
        assert set(df["state"].unique()) <= {0, 1}
        assert (df["duration_min"] > 0).all()
        assert (df["p_max_w"] >= df["p_mean_w"]).all()
        assert (df["p_mean_w"] >= df["p_min_w"]).all()
        # 开机段行 session_id 从 1 起；整天关机行 session_id=0
        assert (df.loc[df["state"] == 1, "session_id"] >= 1).all()
        assert (df.loc[df["state"] == 0, "session_id"] == 0).all()


def test_infer_result_state_prob_semantics(tmp_path, base_cfg_file, time_filter_file):
    """推理结果语义：pred_prob 与 on_thr_w 决策边界一致；target_state 与真值二值化一致。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])
    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    res = pd.read_csv(infer_dir / INFERENCE_RESULT_REL)
    cfg = json.loads(Path(time_filter_file).read_text(encoding="utf-8"))
    thr = float(cfg.get(USER_KEY, {}).get("on_thr_w",
                cfg.get("_default", {}).get("on_thr_w", 10.0)))
    # 概率单调 & 决策边界：pred >= thr ⟺ prob >= 0.5
    assert ((res["pred"] >= thr) == (res["pred_prob"] >= 0.5)).all()
    # target_state 与 target 二值化一致（有真值处）
    have = res.dropna(subset=["target"])
    if len(have):
        assert (have["target_state"] == (have["target"] >= thr).astype(int)).all()


def test_cleaned_csv_saved(tmp_path, base_cfg_file, time_filter_file):
    """清洗后数据落盘：train 保存 bus+branch，infer 保存 bus+branch（离线评估侧）。"""
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])

    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    for d, names in ((train_dir, ["bus", "branch"]), (infer_dir, ["bus", "branch"])):
        for name in names:
            f = d / "cleaned" / f"{name}_cleaned.csv"
            assert f.exists(), f
            df = pd.read_csv(f)
            assert df.columns[0] == "timestamp"
            assert len(df) > 0

    # 清洗语义抽查：功率列非负（clip_negative=True）、时间戳无重复
    bus = pd.read_csv(train_dir / "cleaned" / "bus_cleaned.csv")
    p_cols = [c for c in bus.columns if c.startswith("p") and not c.startswith("pf")]
    assert p_cols and (bus[p_cols].fillna(0) >= 0).all().all()
    assert bus["timestamp"].is_unique


def test_invalid_days_excluded_from_training_and_metrics(tmp_path, base_cfg,
                                                         time_filter_file):
    """总线全天缺失/缺失率超阈值的天：不参与训练，且不出现在日级评估指标中。"""
    import numpy as np
    import yaml

    base_cfg["quality"]["max_daily_missing_rate"] = 0.9
    cfg_file = tmp_path / "base_daily.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    data_root = tmp_path / "data"
    d = write_user_dir(data_root, USER_KEY, days=21)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")

    # 把训练总线 CSV 的第 8 天（2026-01-08）改为全 NaN（哨兵值→NaN 路径同效，直接置空）
    bus_files = [p for p in d.iterdir() if p.name.startswith("e241_")]
    df = pd.read_csv(bus_files[0])
    ts = pd.to_datetime(df["event_time"])
    df.loc[ts.dt.strftime("%Y-%m-%d") == "2026-01-08",
           [c for c in df.columns if c != "event_time"]] = np.nan
    df.to_csv(bus_files[0], index=False)

    out_root = tmp_path / "outputs"
    info = run_batch(time_filter_file, base_config_path=cfg_file,
                     data_root=data_root, output_root=out_root,
                     stages=("train", "infer"), user_keys=[USER_KEY])
    table = pd.read_csv(info["status_csv"])
    assert (table["status"] == Status.OK).all(), table

    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    excl = json.loads((train_dir / "excluded_days.json").read_text(encoding="utf-8"))
    assert "2026-01-08" in excl["excluded_days"]
    # 该天不出现在任何模型/阶段的日级指标里（未参与训练与评估）
    daily = pd.read_csv(train_dir / "metrics_daily.csv")
    assert "2026-01-08" not in set(daily["date"])
    # 质量报告实际天数 = 总天数 − 全天缺失天
    meta_q = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))["quality"]
    cs = meta_q["bus"]["cleaned_stats"]
    assert cs["actual_days"] == cs["total_days"] - cs["missing_days"]
    # 全关天清单不含全天缺失天
    assert set(cs["all_off_dates"]).isdisjoint(set(cs.get("missing_dates", [])))
    # infer 侧 excluded_days.json 存在（本例推理段无坏天，清单可为空）
    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    assert (infer_dir / "excluded_days.json").exists()


def test_cleaned_csv_disabled_by_config(tmp_path, base_cfg, time_filter_file):
    """preprocess.save_cleaned_csv=false 时不产出 cleaned/ 目录。"""
    import yaml
    base_cfg["preprocess"]["save_cleaned_csv"] = False
    cfg_file = tmp_path / "base_off.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    data_root = _setup(tmp_path)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=cfg_file,
              data_root=data_root, output_root=out_root, stages=("train", "infer"),
              user_keys=[USER_KEY])
    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    assert not (train_dir / "cleaned").exists()
    assert not (infer_dir / "cleaned").exists()


def test_single_user_mode(tmp_path, base_cfg_file, time_filter_file):
    """单用户执行 = users=[一个 key] 的批量（同一代码路径）。"""
    data_root = _setup(tmp_path)
    info = run_batch(time_filter_file, base_config_path=base_cfg_file,
                     data_root=data_root, output_root=tmp_path / "outputs",
                     stages=("train",), user_keys=[USER_KEY])
    table = pd.read_csv(info["status_csv"])
    assert set(table["user_key"]) == {USER_KEY}
    assert (table["status"] == Status.OK).all()


def test_infer_without_train_gives_model_not_found(tmp_path, base_cfg_file, time_filter_file):
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")  # 只有 infer 侧
    info = run_batch(time_filter_file, base_config_path=base_cfg_file,
                     data_root=data_root, output_root=tmp_path / "outputs",
                     stages=("infer",))
    table = pd.read_csv(info["status_csv"])
    r = table[table["user_key"] == USER_KEY].iloc[0]
    assert r["status"] == Status.MODEL_NOT_FOUND     # §13：不得借用他人模型


def test_state_strategy_metrics_and_decision_thr(tmp_path, base_cfg, tmp_path_factory):
    """decision_thr_w + 状态策略评估产物：两策略×两口径齐备，raw 行与 by_split 对账。"""
    import yaml

    base_cfg["metrics"] = ["mae", "r2", "f1", "precision", "recall",
                           "tp", "fp", "fn", "tn"]
    cfg_file = tmp_path / "base_cls.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True,
                                       sort_keys=False), encoding="utf-8")
    cfg = {
        USER_KEY: {"target_col": "p1", "split_ratios": [0.7, 0.15, 0.15],
                   "split_strategy": "time", "on_thr_w": 10.0,
                   "decision_thr_w": 20.0, "post_min_on": 4,
                   "post_fill_short_off": 3},
        "_default": {"on_thr_w": 10.0},
    }
    tf = tmp_path / "tf.json"
    tf.write_text(json.dumps(cfg), encoding="utf-8")
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    out_root = tmp_path / "outputs"
    info = run_batch(tf, base_config_path=cfg_file, data_root=data_root,
                     output_root=out_root, stages=("train", "infer"),
                     user_keys=[USER_KEY])
    table = pd.read_csv(info["status_csv"])
    assert (table["status"] == Status.OK).all(), table

    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    sm = pd.read_csv(train_dir / "state_strategy_metrics.csv")
    assert {"model", "strategy", "scope", "decision_thr_w", "post_min_on", "f1",
            "precision", "recall", "tp", "fp", "fn"} <= set(sm.columns)
    assert set(sm["scope"].unique()) == {"all_days", "on_days_only"}
    assert set(sm["strategy"].unique()) == {"raw_on_thr", "decision+runs"}
    dr = sm[sm.strategy == "decision+runs"]
    assert (dr["decision_thr_w"] == 20.0).all()
    assert (dr["post_min_on"] == 4).all()
    # raw_on_thr 对照行 = metrics_by_split test 同口径（跨产物对账）
    bs = pd.read_csv(train_dir / "metrics_by_split.csv")
    for m in sm["model"].unique():
        raw = sm[(sm.model == m) & (sm.strategy == "raw_on_thr") &
                 (sm.scope == "all_days")].iloc[0]
        ref = bs[(bs.model == m) & (bs.split == "test")].iloc[0]
        assert raw["tp"] == ref["tp"] and raw["fp"] == ref["fp"] \
            and raw["fn"] == ref["fn"], m
        assert abs(raw["f1"] - ref["f1"]) < 1e-3, m
    # 开机日口径的 F1 ≥ 全量口径（去掉全关天只会减 FP）
    for m in sm["model"].unique():
        f_all = dr[(dr.model == m) & (dr.scope == "all_days")]["f1"].iloc[0]
        f_on = dr[(dr.model == m) & (dr.scope == "on_days_only")]["f1"].iloc[0]
        assert f_on >= f_all - 1e-9


def test_train_predictions_artifact(tmp_path, base_cfg_file, time_filter_file):
    """训练阶段预测结果落盘：timestamp/split/target + 各模型预测列，行数与切分一致。"""
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train",),
              user_keys=[USER_KEY])
    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    pf = train_dir / "predictions" / "train_predictions.csv"
    assert pf.exists()
    df = pd.read_csv(pf)
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    # 列契约：timestamp/split/target/target_state + pred_<model>/pred_state_<model>
    assert {"timestamp", "split", "target", "target_state",
            "on_thr_w", "decision_thr_w"} <= set(df.columns)
    # 阈值一致性：target_state 必须严格等于 target ≥ on_thr_w 列值（同行口径）
    assert (df["target_state"] == (df["target"] >= df["on_thr_w"]).astype(int)).all()
    # metrics_daily 的分类指标阈值（state_thr_w）与预测结果的 on_thr_w 一致
    md = pd.read_csv(train_dir / "metrics_daily.csv")
    assert "state_thr_w" in md.columns
    assert set(md["state_thr_w"].unique()) == set(df["on_thr_w"].unique())
    # 由预测结果按 state_thr_w 重算日级 TP/FP/FN/TN，与 metrics_daily 逐日对账
    # （基础夹具 metrics 不含混淆计数时跳过；完整对账见 state_strategy 测试）
    if "tp" in md.columns:
        meta_chk = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
        m0 = meta_chk["models"][0]
        thr = float(md["state_thr_w"].iloc[0])
        df2 = df.copy()
        df2["date"] = pd.to_datetime(df2["timestamp"]).dt.strftime("%Y-%m-%d")
        for (day, sp), g in df2.groupby(["date", "split"]):
            row = md[(md.model == m0) & (md.split == sp) & (md.date == day)]
            if row.empty:
                continue
            p_on = g[f"pred_{m0}"] >= thr
            t_on = g["target"] >= thr
            assert int((p_on & t_on).sum()) == int(row["tp"].iloc[0]), (day, sp)
            assert int((p_on & ~t_on).sum()) == int(row["fp"].iloc[0]), (day, sp)
            assert int((~p_on & t_on).sum()) == int(row["fn"].iloc[0]), (day, sp)
            assert int((~p_on & ~t_on).sum()) == int(row["tn"].iloc[0]), (day, sp)
    for m in meta["models"]:
        assert f"pred_{m}" in df.columns, m
        assert f"pred_state_{m}" in df.columns, m
    # 行数 = 三切分样本数之和；split 取值合法
    assert len(df) == sum(meta["split_sizes"].values())
    assert set(df["split"].unique()) <= {"train", "val", "test"}
    for s, n in meta["split_sizes"].items():
        assert int((df["split"] == s).sum()) == n, s
    # 真实值与预测值均无空、预测非负（clip 约束）；状态为 0/1
    assert df["target"].notna().all()
    thr = meta["on_thr_w"]
    assert (df["target_state"] == (df["target"] >= thr).astype(int)).all()
    for m in meta["models"]:
        assert df[f"pred_{m}"].notna().all()
        assert (df[f"pred_{m}"] >= 0).all()
        assert set(df[f"pred_state_{m}"].unique()) <= {0, 1}
    # 时间有序
    assert pd.to_datetime(df["timestamp"]).is_monotonic_increasing


def test_proportional_predicts_physical_scale(tmp_path, base_cfg_file,
                                              time_filter_file):
    """回归守卫（2842 F1=0 缺陷）：pbus 不缩放，proportional 预测为物理量级。

    缺陷史：pbus 曾被 z-score 标准化（中位≈0），proportional 的 pred=share×z(pbus)
    经 clip(0) 后恒≈0 → 永不过开机阈值 → TP=0、F1 全 0。
    """
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    out_root = tmp_path / "outputs"
    run_batch(time_filter_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root, stages=("train",),
              user_keys=[USER_KEY])
    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    # 全局默认 auto：第1步统一先跑稳健基态 raw（pbus 不在缩放列）
    assert meta["pbus_mode_configured"] == "auto"
    assert meta["pbus_mode"] == "raw"
    assert meta["pbus_mode_decision"]["stage"] == "default_raw"
    # raw 下 pbus 不在缩放列
    i = meta["feature_names"].index("pbus")
    assert i not in meta["scale_cols"], "pbus_mode=raw 下 pbus 不得被 z-score 标准化"
    df = pd.read_csv(train_dir / "predictions" / "train_predictions.csv")
    # 合成数据 p1≈0.5×pbus（pbus>100W）：proportional 预测应为物理量级而非 z 值
    on = df[df["target"] > 50]
    assert len(on) > 0
    assert on["pred_proportional"].median() > 10, \
        "proportional 预测应为物理功率量级（W），而非标准化 z 值"
    # F1 不再恒 0（能预测出开机）
    t_on = df["target"] >= 10
    p_on = df["pred_proportional"] >= 10
    assert int((p_on & t_on).sum()) > 0, "proportional 应能产生 TP"


def test_pbus_mode_scaled_dual_path_train_and_infer(tmp_path, base_cfg_file, caplog):
    """按户双路径 pbus_mode='scaled'（733 类大厂小占比 + 多分路求和）：
    - pbus 移出 NON_SCALED_COLS 参与 z-score；
    - proportional 联动走线性改学（y≈a·pbus_z+b），既不坍缩为 0（2842 缺陷），
      也不因分摊 share=1 爆成大总线功率（733 MAE 1300+ 缺陷）；
    - infer 端复用训练 scaler 与模型，若配置切换 pbus_mode 未重训则打告警日志。
    """
    import logging

    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    # 模拟 733 大变比（pt*ct=15 -> 总线一次侧 ~1800kW，而 p1+p2 求和仅 ~96kW，占比 ~5%）
    tf_cfg = {
        USER_KEY: {
            "target_col": "p1+p2",
            "on_thr_w": 10.0,
            "pbus_mode": "scaled",
            "pt_ratio": 15.0,
            "ct_ratio": 1.0,
            "infer_model": "proportional",
            "split_ratios": [0.7, 0.15, 0.15],
            "split_strategy": "time",
            "post_min_on": 1,
            "post_fill_short_off": 3,
        },
        "_default": {"on_thr_w": 10.0},
    }
    tf_file = tmp_path / "tf_scaled.json"
    tf_file.write_text(json.dumps(tf_cfg), encoding="utf-8")

    out_root = tmp_path / "outputs"
    run_batch(tf_file, base_config_path=base_cfg_file,
              data_root=data_root, output_root=out_root,
              stages=("train", "infer"), user_keys=[USER_KEY])

    train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["pbus_mode"] == "scaled"
    p_idx = meta["feature_names"].index("pbus")
    assert p_idx in meta["scale_cols"], "pbus_mode=scaled 下 pbus 必须参与 z-score 缩放"

    df = pd.read_csv(train_dir / "predictions" / "train_predictions.csv")
    mae_prop = (df["pred_proportional"] - df["target"]).abs().mean()
    # 若误走物理分摊 pred≈1800kW，MAE 会 >1500；线性改学应紧贴 ~96kW 目标（含谐波噪声 MAE≈7.2 < 15）
    assert mae_prop < 15.0, f"scaled 改学 proportional 不应爆成总线功率，实测 MAE={mae_prop}"
    assert df["pred_proportional"].median() > 40.0, "scaled proportional 不得坍缩为 0"

    infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
    infer_meta = json.loads((infer_dir / "meta.json").read_text(encoding="utf-8"))
    assert infer_meta["pbus_mode"] == "scaled"
    inf_df = pd.read_csv(infer_dir / "predictions" / "inference_result.csv")
    assert (inf_df["pred"] - inf_df["target"]).abs().mean() < 15.0

    # 若用户在配置中改回 raw 但未 --force 重训直接跑 infer，应输出不一致告警
    tf_cfg[USER_KEY]["pbus_mode"] = "raw"
    tf_file.write_text(json.dumps(tf_cfg), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        run_batch(tf_file, base_config_path=base_cfg_file,
                  data_root=data_root, output_root=out_root,
                  stages=("infer",), user_keys=[USER_KEY], force=True)
    assert any("pbus_mode" in r.message and "不一致" in r.message for r in caplog.records)


def test_proportional_legacy_pickle_and_mode_validation():
    """ProportionalAllocation 兼容无 mode 属性的旧版 pickle（分摊版 & 改学版），且拒绝非法 mode。"""
    import pickle
    import numpy as np
    import pytest
    from nilm.models.baselines import ProportionalAllocation

    with pytest.raises(ValueError, match="proportional.mode"):
        ProportionalAllocation(mode="bad")

    X = np.array([[100.0, 1.0], [200.0, 2.0]])
    y = np.array([[30.0], [60.0]])

    # 模拟旧版物理分摊 pickle（无 mode 属性，仅有 _p_idx/_shares）
    m_raw = ProportionalAllocation(mode="share")
    m_raw.fit(X, y, feature_names=["pbus", "slot"])
    del m_raw.__dict__["mode"]
    m_raw_loaded = pickle.loads(pickle.dumps(m_raw))
    np.testing.assert_allclose(m_raw_loaded.predict(X), [[100.0], [200.0]])

    # 模拟旧版线性改学 pickle（无 mode 属性，仅有 _p_idx/_a/_b）
    Xz = np.array([[-1.0, 1.0], [1.0, 2.0]])
    m_lin = ProportionalAllocation(mode="linear")
    m_lin.fit(Xz, y, feature_names=["pbus", "slot"])
    del m_lin.__dict__["mode"]
    m_lin_loaded = pickle.loads(pickle.dumps(m_lin))
    np.testing.assert_allclose(m_lin_loaded.predict(Xz), [[30.0], [60.0]])


def test_resolve_auto_pbus_mode_boundaries():
    """零泄漏三步验证闭环单测（覆盖 2842 / 856 / 870 / 778 / 733 真实分布与双向门禁边界）。"""
    import numpy as np
    from nilm.pipeline.user_task import (
        resolve_auto_pbus_mode,
        _should_fallback_raw_to_scaled,
        _accept_scaled_candidate,
    )

    # ---- 第1步：取消静态千瓦阈值盲跳，所有母线规模统一默认先试抗漂移基态 raw（物理画像完整留痕）----
    pb_small = np.linspace(100.0, 210.0, 200)
    m1, d1 = resolve_auto_pbus_mode(pb_small, 0.5 * pb_small, on_thr_w=10.0)
    assert m1 == "raw" and d1["stage"] == "default_raw"

    # 856 真实分布（低占空比 18%）：留痕准确且默认先试 raw
    rng = np.random.default_rng(42)
    n_tot, n_on = 955, 173
    y_856 = np.zeros(n_tot)
    y_856[:n_on] = rng.uniform(480.0, 610.0, size=n_on)
    pb_856 = np.where(y_856 >= 10.0,
                      y_856 + rng.uniform(850.0, 1050.0, size=n_tot),
                      rng.uniform(220.0, 460.0, size=n_tot))
    m_856, d_856 = resolve_auto_pbus_mode(pb_856, y_856, on_thr_w=10.0)
    assert d_856["train_contrib_ratio"] < 0.22
    assert d_856["train_on_contrib_ratio"] >= 0.30
    assert m_856 == "raw" and d_856["reasons"] == ["DEFAULT_RAW_BEFORE_VAL_CHECK"]

    # 870 真实分布（双峰同步大负荷）与 778 极端超大母线（P95≈5442, std≈2252, on_contrib≈0.127）及 733：
    # 第1步均统一先跑 raw，不再被静态 P95/std/on_contrib 误送进 scaled！
    pb_778 = np.concatenate([rng.uniform(1200.0, 2800.0, 666),
                             rng.uniform(3800.0, 5650.0, 671)])
    y_778 = np.concatenate([np.zeros(666), rng.uniform(520.0, 680.0, 671)])
    m_778, d_778 = resolve_auto_pbus_mode(pb_778, y_778, on_thr_w=50.0)
    assert d_778["train_pbus_p95"] > 5000.0
    assert d_778["train_on_contrib_ratio"] < 0.16
    assert m_778 == "raw" and d_778["stage"] == "default_raw"

    pb_733 = np.linspace(500.0, 4250.0, 300)
    m_733, d_733 = resolve_auto_pbus_mode(pb_733, 0.20 * pb_733, on_thr_w=10.0)
    assert m_733 == "raw" and d_733["stage"] == "default_raw"

    # ---- 第2步：候选重训触发检测（仅用 train + val，严禁看 test）----
    bands_ok = {"transformer": {"train": 500.0, "val": 500.0}}

    # 2a) 2842/870 类正常领先基线 -> 不触发
    res_ok = {
        "history_profile": {"train": {"r2": {"macro": 0.80}, "mae": {"macro": 62.0}},
                            "val": {"r2": {"macro": 0.72}, "mae": {"macro": 75.0}}},
        "ridge": {"train": {"r2": {"macro": 0.91}, "mae": {"macro": 61.0}},
                  "val": {"r2": {"macro": 0.82}, "mae": {"macro": 73.0}}},
        "transformer": {"train": {"r2": {"macro": 0.96}, "mae": {"macro": 33.0}},
                        "val": {"r2": {"macro": 0.80}, "mae": {"macro": 63.0}}},
    }
    assert _should_fallback_raw_to_scaled(res_ok, bands_ok, 10.0) == (False, [])

    # 2b) 856 SmoothL1 vs MSE 保护：ridge R² 略高但 val MAE (42.9) 远差于 transformer (29.5) -> 不触发
    res_856_like = {
        "history_profile": {"train": {"r2": {"macro": 0.507}, "mae": {"macro": 51.3}},
                            "val": {"r2": {"macro": 0.292}, "mae": {"macro": 52.5}}},
        "ridge": {"train": {"r2": {"macro": 0.918}, "mae": {"macro": 25.8}},
                  "val": {"r2": {"macro": 0.804}, "mae": {"macro": 42.9}}},
        "transformer": {"train": {"r2": {"macro": 0.875}, "mae": {"macro": 28.0}},
                        "val": {"r2": {"macro": 0.775}, "mae": {"macro": 29.5}}},
    }
    assert _should_fallback_raw_to_scaled(res_856_like, bands_ok, 10.0) == (False, [])

    # 2c) 复现 778 实测 raw 日志（val R²=0.7736 与 ridge 0.7828 仅差 0.0092 < 0.02）-> 第2步即直接留用 raw！
    res_778_raw = {
        "history_profile": {"train": {"r2": {"macro": 0.8080}, "mae": {"macro": 76.9}, "f1": {"macro": 0.9933}},
                            "val": {"r2": {"macro": 0.7790}, "mae": {"macro": 78.6}, "f1": {"macro": 0.9931}}},
        "ridge": {"train": {"r2": {"macro": 0.9081}, "mae": {"macro": 68.9}, "f1": {"macro": 0.9850}},
                  "val": {"r2": {"macro": 0.7828}, "mae": {"macro": 84.5}, "f1": {"macro": 0.9620}}},
        "transformer": {"train": {"r2": {"macro": 0.7500}, "mae": {"macro": 112.8}, "f1": {"macro": 0.9778}},
                        "val": {"r2": {"macro": 0.7736}, "mae": {"macro": 115.9}, "f1": {"macro": 0.9743}}},
    }
    assert _should_fallback_raw_to_scaled(res_778_raw, bands_ok, 50.0) == (False, [])

    # 2d) 复现 733 实测 raw 真欠拟合（R² 与 val MAE 双双显著劣于 ridge）-> 触发候选 scaled 重训！
    res_733_raw = {
        "history_profile": {"train": {"r2": {"macro": 0.7979}, "mae": {"macro": 62.9}, "f1": {"macro": 0.9050}},
                            "val": {"r2": {"macro": 0.7197}, "mae": {"macro": 75.7}, "f1": {"macro": 0.8920}}},
        "ridge": {"train": {"r2": {"macro": 0.9137}, "mae": {"macro": 61.1}, "f1": {"macro": 0.9200}},
                  "val": {"r2": {"macro": 0.8199}, "mae": {"macro": 73.4}, "f1": {"macro": 0.9100}}},
        "transformer": {"train": {"r2": {"macro": 0.8297}, "mae": {"macro": 68.5}, "f1": {"macro": 0.9150}},
                        "val": {"r2": {"macro": 0.7673}, "mae": {"macro": 81.2}, "f1": {"macro": 0.9120}}},
    }
    fb, fb_r = _should_fallback_raw_to_scaled(res_733_raw, bands_ok, 10.0)
    assert fb is True and any("UNDERFIT_VS_BASELINE" in r for r in fb_r)

    # 2e) 坍缩触发
    fb_c, fb_cr = _should_fallback_raw_to_scaled(
        res_ok, {"transformer": {"train": 3.0, "val": 3.0}}, 10.0)
    assert fb_c is True and any("TRAIN_COLLAPSED" in r for r in fb_cr)

    # 2f) 复现 733 边界案例：val 含异常周日压低 ridge val R²=0.7847，使 transformer val R²=0.7651 距 -0.02 仅差 0.0004，
    #     但 prop_train_r2=-31.83 且训练重度欠拟合 (train_r2=0.7219, train_mae=126.42>1.8x, val_mae=96.29>1.08x) -> 触发候选重训！
    res_733_run2_edge = {
        "history_profile": {"train": {"r2": {"macro": 0.7953}, "mae": {"macro": 60.1379}, "f1": {"macro": 0.9468}},
                            "val": {"r2": {"macro": 0.6766}, "mae": {"macro": 86.8312}, "f1": {"macro": 0.9719}}},
        "proportional": {"train": {"r2": {"macro": -31.8348}, "mae": {"macro": 1776.8952}, "f1": {"macro": 0.5774}},
                         "val": {"r2": {"macro": -25.3292}, "mae": {"macro": 1399.6438}, "f1": {"macro": 0.6474}}},
        "ridge": {"train": {"r2": {"macro": 0.9160}, "mae": {"macro": 59.7877}, "f1": {"macro": 0.7700}},
                  "val": {"r2": {"macro": 0.7847}, "mae": {"macro": 88.6477}, "f1": {"macro": 0.7383}}},
        "transformer": {"train": {"r2": {"macro": 0.7219}, "mae": {"macro": 126.4172}, "f1": {"macro": 0.7031}},
                        "val": {"r2": {"macro": 0.7651}, "mae": {"macro": 96.2856}, "f1": {"macro": 0.8589}}},
    }
    fb_edge, fb_edge_r = _should_fallback_raw_to_scaled(res_733_run2_edge, bands_ok, 10.0)
    assert fb_edge is True and any("SEVERE_RAW_UNDERFIT" in r for r in fb_edge_r)

    # ---- 第3步：验证集 MAE + F1 双向验收门禁（严禁看 test 零泄漏）----
    # 3a) 733 真改善：val MAE 81.2->56.4 (-30.5% >= 5%) 且 val F1 0.9120->0.9480 不退化 -> 验收通过！
    res_733_scaled = {
        "transformer": {"train": {"r2": {"macro": 0.9610}, "mae": {"macro": 33.2}, "f1": {"macro": 0.9650}},
                        "val": {"r2": {"macro": 0.8750}, "mae": {"macro": 56.4}, "f1": {"macro": 0.9480}}},
    }
    ok_733, notes_733 = _accept_scaled_candidate(
        res_733_raw, bands_ok, res_733_scaled, bands_ok, on_thr=10.0, triggered_reasons=fb_r)
    assert ok_733 is True and any("VAL_DUAL_GATE_PASS" in n for n in notes_733)

    # 3b) 778 漂移陷阱拦截：即便假设触发了候选重训，scaled 虽将 val MAE 降为 33.4，
    #     但关机虚报激增致 val F1 从 0.9743 跌至 0.9366（drop=0.0377 > 0.015）-> 坚决拒绝切换！
    res_778_scaled = {
        "transformer": {"train": {"r2": {"macro": 0.9710}, "mae": {"macro": 32.5}, "f1": {"macro": 0.9728}},
                        "val": {"r2": {"macro": 0.9660}, "mae": {"macro": 33.4}, "f1": {"macro": 0.9366}}},
    }
    ok_778, notes_778 = _accept_scaled_candidate(
        res_778_raw, bands_ok, res_778_scaled, bands_ok, on_thr=50.0)
    assert ok_778 is False and any("VAL_F1_DEGRADED" in n for n in notes_778)

    # 3c) val MAE 改善不足 5%（如 81.2 -> 79.0 仅 -2.7%）-> 拒绝切换
    res_tiny_gain = {
        "transformer": {"train": {"r2": {"macro": 0.85}, "mae": {"macro": 65.0}, "f1": {"macro": 0.92}},
                        "val": {"r2": {"macro": 0.78}, "mae": {"macro": 79.0}, "f1": {"macro": 0.92}}},
    }
    ok_tiny, notes_tiny = _accept_scaled_candidate(
        res_733_raw, bands_ok, res_tiny_gain, bands_ok, on_thr=10.0, triggered_reasons=fb_r)
    assert ok_tiny is False and any("MAE_GAIN_INSUFFICIENT" in n for n in notes_tiny)

    # 3d) 首轮 raw 发生坍缩（band=2.0<10, F1=0）-> scaled 唤醒（band=500, F1=0.93）放行
    res_raw_col = {
        "transformer": {"train": {"r2": {"macro": 0.0}, "mae": {"macro": 45.0}, "f1": {"macro": 0.0}},
                        "val": {"r2": {"macro": 0.0}, "mae": {"macro": 48.0}, "f1": {"macro": 0.0}}},
    }
    ok_rec, notes_rec = _accept_scaled_candidate(
        res_raw_col, {"transformer": {"train": 2.0, "val": 2.0}},
        res_733_scaled, bands_ok, on_thr=10.0)
    assert ok_rec is True and any("RECOVERED_FROM_COLLAPSE" in n for n in notes_rec)


from nilm.models.base import BaseModel as _BaseModelForStub


class _RawSensitiveTransformerStub(_BaseModelForStub):
    """模块级可 pickle 桩模型（模拟 733）：未缩放 pbus(std>5) 下病态欠拟合，
    z-score pbus(std<=5) 下正常收敛且零点无漂移，用于端到端验证双向验收通过后红色熔断重训。"""
    name = "transformer"

    def fit(self, X, y, feature_names=None, X_val=None, y_val=None,
            index=None, val_index=None):
        import numpy as np
        self._p_idx = list(feature_names).index("pbus")
        p = np.asarray(X[:, self._p_idx], dtype=np.float64)
        yv = np.asarray(y[:, 0], dtype=np.float64)
        self._k = y.shape[1]
        self._y_mean = float(yv.mean())
        if float(p.std()) > 5.0:
            # 未缩放 raw pbus：模拟早停欠拟合（带宽>10非坍缩，但斜率失准 R²≈0.75 << ridge 0.995）
            self._underfit = True
            self._a = 0.25
            self._b = self._y_mean - self._a * float(p.mean())
        else:
            # z-score scaled pbus：正常最小二乘收敛 -> R²>0.99，MAE 大幅下降且 F1 不退化
            self._underfit = False
            pc = p - p.mean()
            self._a = float((pc @ (yv - self._y_mean)) / (pc @ pc))
            self._b = self._y_mean - self._a * float(p.mean())

    def predict(self, X, index=None):
        import numpy as np
        p = np.asarray(X[:, self._p_idx], dtype=np.float64)
        out = p * self._a + self._b
        return np.repeat(out[:, None], self._k, axis=1)


class _DriftProne778TransformerStub(_BaseModelForStub):
    """模块级可 pickle 桩模型（模拟 778 大母线规律启停 + 背景基荷漂移陷阱）：
    - raw 模式(p.std()>5)：按 slot 画像保守预测（关机段严格锁 0W -> val F1≈1.0，但波峰幅值欠拟合触发第2步）；
    - scaled 模式(p.std()<=5)：紧耦合 z(pbus) 使波峰 MAE 下降，但关机段因母线背景偏高全部正漂至 25W(>on_thr 10W)，
      导致 val F1 大幅退化（跌幅 > 0.015），验证第3步双向门禁自动拒绝切换并保住 raw！
    """
    name = "transformer"

    def fit(self, X, y, feature_names=None, X_val=None, y_val=None,
            index=None, val_index=None):
        import numpy as np
        fnames = list(feature_names)
        self._p_idx = fnames.index("pbus")
        self._s_idx = fnames.index("slot")
        p = np.asarray(X[:, self._p_idx], dtype=np.float64)
        s = np.asarray(X[:, self._s_idx], dtype=np.int64)
        yv = np.asarray(y[:, 0], dtype=np.float64)
        self._k = y.shape[1]
        self._is_raw = float(p.std()) > 5.0
        # 记录每个 slot 的开机稳态均值；raw 下幅值打 0.62 折（模拟波峰欠拟合触发第2步，但关机槽位严格为 0W！）
        self._slot_map = {}
        for sl in np.unique(s):
            vals = yv[s == sl]
            m = float(np.median(vals))
            self._slot_map[int(sl)] = (0.62 * m if m >= 10.0 else 0.0)
        # scaled 下波峰紧贴真值（val MAE 显著下降），但关机槽位因耦合母线背景正漂至 +25W (>on_thr=10W)
        self._slot_map_scaled = {
            int(sl): (float(np.mean(yv[s == sl])) if float(np.median(yv[s == sl])) >= 10.0 else 25.0)
            for sl in np.unique(s)
        }

    def predict(self, X, index=None):
        import numpy as np
        s = np.asarray(X[:, self._s_idx], dtype=np.int64)
        mp = self._slot_map if self._is_raw else self._slot_map_scaled
        out = np.array([mp.get(int(v), 0.0) for v in s], dtype=np.float64)
        return np.repeat(out[:, None], self._k, axis=1)


def test_pbus_mode_auto_rejects_scaled_when_val_f1_degrades_like_778(
        tmp_path, base_cfg, caplog):
    """端到端验证 778 类大变比（pt=16）规律启停负荷防误切保护：
    - 第1步：即便 pt=16 母线高达数千 kW，auto 仍默认先试 raw；
    - 第2步：raw 因波峰欠拟合触发候选 scaled 重训；
    - 第3步：候选 scaled 虽降低了 val MAE，但关机段正漂致 val F1 显著下跌（即使 base_cfg.metrics
      未显式配 f1 亦自动从 pred_frames['val'] 补算拦截），打印 [AUTO-REJECT-SCALED] 拒绝切换，
      保留 pbus_mode='raw'（不发红色 AUTO-FALLBACK，落盘与推理均为零点干净的 raw 模型）。
    """
    import logging
    import numpy as np
    import yaml
    from nilm.models import MODEL_REGISTRY

    data_root = tmp_path / "data"
    d_tr = write_user_dir(data_root, USER_KEY, days=21)
    d_inf = write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    # 将合成数据改造成类似 778 的 50% 占空比规律启停分路（00:00~11:45 严格关机 0W，12:00~23:45 开机 ~120W）
    for d in (d_tr, d_inf):
        br_f = next(d.glob(f"{USER_KEY.split('_')[1]}-*.csv"))
        bdf = pd.read_csv(br_f)
        hrs = pd.to_datetime(bdf["time"]).dt.hour
        bdf["p1"] = np.where(hrs >= 12, bdf["p1"] + 60.0, 0.0)
        bdf.to_csv(br_f, index=False)

    tf_cfg = {
        USER_KEY: {
            "target_col": "p1",
            "on_thr_w": 10.0,
            "pt_ratio": 16.0,
            "ct_ratio": 1.0,
            "infer_model": "transformer",
            "split_ratios": [0.7, 0.15, 0.15],
            "split_strategy": "time",
            "post_min_on": 1,
            "post_fill_short_off": 3,
        },
        "_default": {"on_thr_w": 10.0},
    }
    tf_file = tmp_path / "tf_778_like.json"
    tf_file.write_text(json.dumps(tf_cfg), encoding="utf-8")

    orig_cls = MODEL_REGISTRY._factories.get("transformer")
    MODEL_REGISTRY._factories["transformer"] = _DriftProne778TransformerStub
    try:
        cfg_with_tf = dict(base_cfg)
        cfg_with_tf["models"] = list(base_cfg["models"]) + [{"name": "transformer"}]
        base_path = tmp_path / "base_778_like.yaml"
        base_path.write_text(yaml.safe_dump(cfg_with_tf, allow_unicode=True, sort_keys=False),
                             encoding="utf-8")

        out_root = tmp_path / "outputs"
        with caplog.at_level(logging.WARNING):
            run_batch(tf_file, base_config_path=base_path,
                      data_root=data_root, output_root=out_root,
                      stages=("train", "infer"), user_keys=[USER_KEY])

        # 1) 必须记录 [AUTO-REJECT-SCALED] 告警，且不得发出红色 [AUTO-FALLBACK] 切换
        rej_logs = [r.message for r in caplog.records if "[AUTO-REJECT-SCALED]" in r.message]
        fb_logs = [r.message for r in caplog.records if "[AUTO-FALLBACK]" in r.message]
        assert len(rej_logs) == 1, f"应触发验证集 F1 退化拒切告警，实得: {rej_logs}"
        assert len(fb_logs) == 0, f"拒切时严禁输出红色 AUTO-FALLBACK 切换日志: {fb_logs}"
        assert "F1_DEGRADED" in rej_logs[0]

        # 2) 最终训练产物稳留 raw（pbus 不进 scale_cols），决策轨迹完整留痕
        train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
        meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["pbus_mode_configured"] == "auto"
        assert meta["pbus_mode"] == "raw"
        assert meta["pbus_mode_decision"]["stage"] == "post_fallback_rejected"
        assert meta["pbus_mode_decision"]["val_acceptance"]["accepted"] is False
        assert meta["feature_names"].index("pbus") not in meta["scale_cols"]

        # 3) 推理产物无缝沿用抗漂移的 raw，关机段预测严格锁 0W 零误报
        infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
        infer_meta = json.loads((infer_dir / "meta.json").read_text(encoding="utf-8"))
        assert infer_meta["pbus_mode"] == "raw"
        assert not any("pbus_mode" in r.message and "不一致" in r.message for r in caplog.records)
        inf_df = pd.read_csv(infer_dir / "predictions" / "inference_result.csv")
        off_rows = inf_df[inf_df["target_state"] == 0]
        assert len(off_rows) > 0 and (off_rows["pred_state"] == 0).all()
    finally:
        if orig_cls is not None:
            MODEL_REGISTRY._factories["transformer"] = orig_cls
        else:
            MODEL_REGISTRY._factories.pop("transformer", None)


def test_pbus_mode_auto_post_fallback_retrains_scaled_with_red_warning(
        tmp_path, base_cfg, time_filter_file, caplog):
    """端到端验证第2+3步闭环通过（733 类真欠拟合）：
    - 第1步默认先跑 raw；
    - 第2步 transformer 在 raw 下欠拟合输给 history_profile/ridge；
    - 第3步候选 scaled 在验证集同时满足 MAE 实质改善且 F1 不退化，输出 ANSI 亮红色告警切换为 scaled；
    - 文件日志剥离 ANSI 转义符保持干净，落盘模型与推理均为重训后的 scaled 版本且无混版告警。
    """
    import logging
    import yaml
    from nilm.common.logging import setup_logging
    from nilm.models import MODEL_REGISTRY

    log_file = tmp_path / "run.log"
    setup_logging(log_path=log_file)

    orig_cls = MODEL_REGISTRY._factories.get("transformer")
    MODEL_REGISTRY._factories["transformer"] = _RawSensitiveTransformerStub
    try:
        cfg_with_tf = dict(base_cfg)
        cfg_with_tf["models"] = list(base_cfg["models"]) + [{"name": "transformer"}]
        base_path = tmp_path / "base_with_tf.yaml"
        base_path.write_text(yaml.safe_dump(cfg_with_tf, allow_unicode=True, sort_keys=False),
                             encoding="utf-8")

        data_root = tmp_path / "data"
        write_user_dir(data_root, USER_KEY, days=21)
        write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
        out_root = tmp_path / "outputs"

        with caplog.at_level(logging.WARNING):
            run_batch(time_filter_file, base_config_path=base_path,
                      data_root=data_root, output_root=out_root,
                      stages=("train", "infer"), user_keys=[USER_KEY])

        # 1) 控制台日志含 ANSI 红色转义符 (\033[91m) 与 AUTO-FALLBACK 重训提示
        fb_logs = [r.message for r in caplog.records if "[AUTO-FALLBACK]" in r.message]
        assert len(fb_logs) == 1, f"应精确触发一次后置熔断日志，实得: {fb_logs}"
        assert "\033[91m" in fb_logs[0] and "\033[0m" in fb_logs[0], "熔断日志须为 ANSI 红色字体"
        assert "自动重训切换为 pbus_mode=scaled" in fb_logs[0]

        # 2) 文件日志已自动剥离 ANSI 控制符
        file_text = log_file.read_text(encoding="utf-8")
        assert "[AUTO-FALLBACK]" in file_text
        assert "\033[91m" not in file_text

        # 3) 训练产物已切换为重训后的 scaled 版本，双向验收记录为 True
        train_dir = sorted((out_root / USER_KEY / "train").iterdir())[-1]
        meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["pbus_mode_configured"] == "auto"
        assert meta["pbus_mode"] == "scaled"
        assert meta["pbus_mode_decision"]["stage"] == "post_fallback"
        assert meta["pbus_mode_decision"]["val_acceptance"]["accepted"] is True
        assert any("transformer_UNDERFIT" in r for r in meta["pbus_mode_decision"]["fallback_reasons"])
        assert meta["feature_names"].index("pbus") in meta["scale_cols"]

        pred_df = pd.read_csv(train_dir / "predictions" / "train_predictions.csv")
        mae_tf = (pred_df["pred_transformer"] - pred_df["target"]).abs().mean()
        assert mae_tf < 5.0, f"重训切换 scaled 后 transformer 应收敛，实测 MAE={mae_tf}"

        # 4) 推理产物无缝沿用 scaled 且无不一致告警
        infer_dir = sorted((out_root / USER_KEY / "infer").iterdir())[-1]
        infer_meta = json.loads((infer_dir / "meta.json").read_text(encoding="utf-8"))
        assert infer_meta["pbus_mode"] == "scaled"
        assert infer_meta["pbus_mode_configured"] == "auto"
        assert not any("pbus_mode" in r.message and "不一致" in r.message for r in caplog.records)
    finally:
        if orig_cls is not None:
            MODEL_REGISTRY._factories["transformer"] = orig_cls
        else:
            MODEL_REGISTRY._factories.pop("transformer", None)


def test_auto_run_ensure_user_config_defaults_to_auto(tmp_path):
    """auto_run_steps2to5: 新用户默认补 pbus_mode='auto'；已有用户覆盖生成 overlay 不改原文件。"""
    from scripts.auto_run_steps2to5 import ensure_user_config

    tf_path = tmp_path / "time_filters.json"
    tf_path.write_text(json.dumps({"_default": {"on_thr_w": 10.0}}), encoding="utf-8")

    # 1) 新用户未传 pbus_mode -> 默认写入 "auto"
    out_tf = ensure_user_config(USER_KEY, tf_path, target_col="p1+p2")
    assert out_tf == tf_path
    saved = json.loads(tf_path.read_text(encoding="utf-8"))
    assert saved[USER_KEY]["pbus_mode"] == "auto"

    # 2) 已有用户传 --pbus-mode raw -> 生成 overlay，原文件仍为 "auto"
    ov = ensure_user_config(USER_KEY, tf_path, pbus_mode="raw")
    assert ov != tf_path and "overlay" in ov.name
    assert json.loads(ov.read_text(encoding="utf-8"))[USER_KEY]["pbus_mode"] == "raw"
    assert json.loads(tf_path.read_text(encoding="utf-8"))[USER_KEY]["pbus_mode"] == "auto"


class _ConstantStub:
    """恒定输出 3.0W 的坍缩桩模型（带宽 0 < on_thr_w=10）；模块级保证可 pickle。"""
    pass


def _register_constant_stub():
    from nilm.models import MODEL_REGISTRY
    from nilm.models.base import BaseModel

    name = "constant_stub"
    if name in MODEL_REGISTRY.names():
        return name

    @MODEL_REGISTRY.register(name)
    class ConstantStub(BaseModel):
        name = "constant_stub"

        def fit(self, X, y, feature_names=None, X_val=None, y_val=None,
                index=None, val_index=None):   # W-1 接口扩展：接受并忽略时间索引
            self._k = y.shape[1]

        def predict(self, X, index=None):
            import numpy as np
            return np.full((len(X), self._k), 3.0)

    global _StubCls
    _StubCls = ConstantStub          # 模块级引用，pickle 可寻址
    ConstantStub.__qualname__ = "_StubCls"
    ConstantStub.__module__ = __name__
    return name


def test_collapsed_model_detected_and_flagged(tmp_path, base_cfg, time_filter_file):
    """坍缩模型检测（0800 transformer 教训）：test 预测带宽 < on_thr_w 的模型
    进 meta.collapsed_models；被 infer_model 指定时推理不失败但日志告警。"""
    import yaml

    name = _register_constant_stub()

    cfg = dict(base_cfg)
    cfg["models"] = base_cfg["models"] + [{"name": name}]
    cfg_file = tmp_path / "base_stub.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    data_root = tmp_path / "data"
    write_user_dir(data_root, USER_KEY, days=21)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")

    info = run_batch(time_filter_file, base_config_path=cfg_file,
                     data_root=data_root, output_root=tmp_path / "outputs",
                     stages=("train",))
    table = pd.read_csv(info["status_csv"])
    assert (table["status"] == Status.OK).all()
    run_dir = Path(table.iloc[0]["output_dir"])
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert name in meta["collapsed_models"]          # 桩模型被标记
    assert "ridge" not in meta["collapsed_models"]   # 正常模型不误伤

    # 指定坍缩模型推理：不失败（软告警），日志含 PRED_COLLAPSED
    tf = json.loads(Path(time_filter_file).read_text(encoding="utf-8"))
    tf[USER_KEY]["infer_model"] = name
    tf_file = tmp_path / "tf_stub.json"
    tf_file.write_text(json.dumps(tf), encoding="utf-8")
    import logging as _lg
    records = []
    handler = _lg.Handler()
    handler.emit = lambda r: records.append(r.getMessage())
    _lg.getLogger("nilm.pipeline.user_task").addHandler(handler)
    try:
        info2 = run_batch(tf_file, base_config_path=cfg_file,
                          data_root=data_root, output_root=tmp_path / "outputs",
                          stages=("infer",))
    finally:
        _lg.getLogger("nilm.pipeline.user_task").removeHandler(handler)
    t2 = pd.read_csv(info2["status_csv"])
    assert (t2["status"] == Status.OK).all()
    assert any("PRED_COLLAPSED" in m for m in records)


def test_quality_gate_scope_train_range(tmp_path, base_cfg):
    """任务⑬（2844 放行 B）：gate_scope=train_range 门禁后移——全范围不合格但
    缩窗后训练范围合格 → 放行训练；默认 full 维持全范围拦截。"""
    import yaml

    data_root = tmp_path / "data"
    d1 = write_user_dir(data_root, USER_KEY, days=21)
    d2 = write_user_dir(data_root, OTHER_KEY, days=21, seed=7)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    write_user_dir(data_root, OTHER_KEY, days=21, seed=7, mode_dir="infers")
    # 总线前 10 天数值置 NaN（行保留）：全范围 bus 得分≈52<70；训练范围（后 11 天）健康
    for d in (d1, d2):
        f = next(d.glob("e241_*-Ch1-*.csv"))
        df = pd.read_csv(f)
        mask = pd.to_datetime(df["event_time"]) < pd.Timestamp("2026-01-11")
        df.loc[mask, [c for c in df.columns if c.startswith("load_iden_data")]] = float("nan")
        df.to_csv(f, index=False)

    base = dict(base_cfg)
    base["quality"] = {"max_missing_rate": 0.9, "min_coverage": 0.15,
                       "min_score": 70, "min_days": 3}
    base_p = tmp_path / "base.yaml"
    base_p.write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")

    tcfg = {
        USER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time",
                   "quality": {"gate_scope": "train_range"},
                   "train": {"include": [["2026-01-11", "2026-01-21"]]}},
        OTHER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time",
                    "train": {"include": [["2026-01-11", "2026-01-21"]]}},
    }
    t_p = tmp_path / "tf.json"
    t_p.write_text(json.dumps(tcfg), encoding="utf-8")

    info = run_batch(t_p, base_config_path=base_p, data_root=data_root,
                     output_root=tmp_path / "outputs", stages=("train",))
    table = pd.read_csv(info["status_csv"])
    r1 = table[(table["user_key"] == USER_KEY) & (table["mode"] == "train")].iloc[0]
    r2 = table[(table["user_key"] == OTHER_KEY) & (table["mode"] == "train")].iloc[0]
    assert r1["status"] == Status.OK, r1["message"]      # 门禁后移 → 训练范围合格 → 放行
    assert r2["status"] == Status.DATA_QUALITY_FAILED    # 默认 full → 全范围拦截（现状语义）
    assert "质量分" in r2["message"]


def _degrade_bus_days(d: Path, end_day: int, hours: int = 18) -> None:
    """把总线 CSV 前 end_day 天的 00:00~hours 点**整段连续**置 NaN（重采样后该段 15min
    窗全 NaN；PF 列 resample 会 fillna(0)，有效缺失按剩余功率/电压列计）：日缺失率
    ≈hours/24×6/12=0.375（<0.9，无效天机制不剔）、日质量得分≈62.5<70（日级不达标），
    day_gate 关闭时样本碎段无法构窗（现状管线失败）。"""
    f = next(d.glob("e241_*-Ch1-*.csv"))
    df = pd.read_csv(f)
    t = pd.to_datetime(df["event_time"])
    mask = (t.dt.day <= end_day) & (t.dt.hour < hours)
    cols = [c for c in df.columns if c.startswith("load_iden_data")]
    df.loc[df.index[mask], cols] = float("nan")
    df.to_csv(f, index=False)


def test_day_gate_filters_unqualified_days(tmp_path, base_cfg):
    """任务⑭：day_gate——非双达标天剔除、全范围门禁跳过；默认关闭保持拦截（对照）。"""
    import yaml

    data_root = tmp_path / "data"
    d1 = write_user_dir(data_root, USER_KEY, days=21)
    d2 = write_user_dir(data_root, OTHER_KEY, days=21, seed=7)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    write_user_dir(data_root, OTHER_KEY, days=21, seed=7, mode_dir="infers")
    _degrade_bus_days(d1, 14)   # 前 14 天 00-12 时缺失：日分≈50（不达标）、全范围分≈67（可拦截）
    _degrade_bus_days(d2, 14)

    base = dict(base_cfg)
    base["quality"] = {"max_missing_rate": 0.9, "min_coverage": 0.15,
                       "min_score": 70, "min_days": 3}
    base_p = tmp_path / "base.yaml"
    base_p.write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tcfg = {USER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time",
                       "quality": {"day_gate": True}},
            OTHER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time"}}
    t_p = tmp_path / "tf.json"
    t_p.write_text(json.dumps(tcfg), encoding="utf-8")

    info = run_batch(t_p, base_config_path=base_p, data_root=data_root,
                     output_root=tmp_path / "outputs", stages=("train",))
    table = pd.read_csv(info["status_csv"])
    r1 = table[(table["user_key"] == USER_KEY) & (table["mode"] == "train")].iloc[0]
    r2 = table[(table["user_key"] == OTHER_KEY) & (table["mode"] == "train")].iloc[0]
    assert r1["status"] == Status.OK, r1["message"]          # 日级放行 → 只训双达标天
    assert r2["status"] != Status.OK                         # 默认关闭 → 劣化天未剔、现状管线无法正常训练（对照）
    train_dir = sorted((tmp_path / "outputs" / USER_KEY / "train").iterdir())[-1]
    dg = json.loads((train_dir / "day_gate.json").read_text(encoding="utf-8"))
    assert dg["both_qualified_days"] == 7                    # 01-15~21
    assert dg["excluded_unqualified_days"] == [f"2026-01-{d:02d}" for d in range(1, 15)]
    assert dg["on_day_ratio"] == 1.0                         # 合成数据恒开机
    assert dg["min_on_day_ratio"] is None


def test_day_gate_min_on_day_ratio(tmp_path, base_cfg):
    """任务⑭：可选开机日占比门禁——全关双达标天占比超限不放行；正例（开机占比 1.0≥0.9）放行。"""
    import yaml

    data_root = tmp_path / "data"
    d1 = write_user_dir(data_root, USER_KEY, days=21)
    d2 = write_user_dir(data_root, OTHER_KEY, days=21, seed=7)
    write_user_dir(data_root, USER_KEY, days=21, mode_dir="infers")
    write_user_dir(data_root, OTHER_KEY, days=21, seed=7, mode_dir="infers")
    for d in (d1,):                                          # USER：分路恒 1W（全关日）
        f = next(d.glob("4206602981958-*.csv"))
        df = pd.read_csv(f)
        df["p1"] = df["p2"] = 1.0
        df.to_csv(f, index=False)

    base = dict(base_cfg)
    base["quality"] = {"max_missing_rate": 0.9, "min_coverage": 0.15,
                       "min_score": 70, "min_days": 3}
    base_p = tmp_path / "base.yaml"
    base_p.write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tcfg = {USER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time",
                       "quality": {"day_gate": True, "min_on_day_ratio": 0.3}},
            OTHER_KEY: {"target_col": "p1", "on_thr_w": 10.0, "split_strategy": "time",
                        "quality": {"day_gate": True, "min_on_day_ratio": 0.9}}}
    t_p = tmp_path / "tf.json"
    t_p.write_text(json.dumps(tcfg), encoding="utf-8")

    info = run_batch(t_p, base_config_path=base_p, data_root=data_root,
                     output_root=tmp_path / "outputs", stages=("train",))
    table = pd.read_csv(info["status_csv"])
    r1 = table[(table["user_key"] == USER_KEY) & (table["mode"] == "train")].iloc[0]
    r2 = table[(table["user_key"] == OTHER_KEY) & (table["mode"] == "train")].iloc[0]
    assert r1["status"] == Status.DATA_QUALITY_FAILED
    assert "开机日占比" in r1["message"]
    assert r2["status"] == Status.OK, r2["message"]          # 开机占比 1.0 ≥ 0.9 → 放行


def test_single_user_inference_with_legacy_training_metadata(tmp_path, base_cfg_file, time_filter_file):
    data_root = _setup(tmp_path); out_root = tmp_path / "outputs"
    common = dict(base_config_path=base_cfg_file, data_root=data_root, output_root=out_root,
                  user_keys=[USER_KEY], resume=False)
    train = run_batch(time_filter_file, stages=("train",), **common)
    assert train["rows"][0].status == Status.OK
    train_dir = Path(train["rows"][0].output_dir)
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    meta.pop("provenance")
    (train_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    infer = run_batch(time_filter_file, stages=("infer",), **common)
    assert infer["rows"][0].status == Status.OK
    version = json.loads((Path(infer["rows"][0].output_dir) / "version.json").read_text(encoding="utf-8"))
    assert version["model_version"] == "single_user" and version["training_provenance"] is None
