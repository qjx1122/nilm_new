"""深度序列模型（M2，技术方案 §6.1）：LSTM / 1D-CNN / Transformer 时序回归。

实现要点（与占位说明一致）：
1. 适配器内部构造滑动窗口张量（左侧复制填充，保证逐点输出），对外仍暴露
   BaseModel.fit/predict 的 (n, f) → (n, k) 矩阵接口——评估层对模型族无感知；
2. 训练细节（窗口长度/轮数/批大小/学习率/早停耐心/设备/随机种子）经 params 传入；
3. 持久化沿用 BaseModel 整对象 pickle（torch 模块可 pickle），推理路径零改动；
4. 依赖 torch 写入 requirements-ml.txt，惰性导入——未安装时仅在实例化时报错。

窗口语义（Seq2Point 逐点版）：预测时刻 t 的输入为 [t-L+1, t] 的特征序列
（序列头部不足 L 时复制首行填充），标签为 t 时刻分路功率——推理时每个
时间点都有输出，与扁平模型输出对齐。
时间连续性（W-1 修复，2026-09-10）：fit/predict 接受 ``index`` 时间索引，
窗口按 common.schema.segment_bounds 的连续段构造——间断两侧不拼窗、
段头用段内首行填充；未提供索引时退回纯位置滑窗并告警（仅建议测试用）。
"""

from __future__ import annotations

import numpy as np

from nilm.v3_runtime.common.logging import get_logger
from nilm.v3_runtime.common.schema import MODEL_STEP, segment_bounds
from nilm.v3_runtime.models.base import BaseModel
from nilm.v3_runtime.models.registry import MODEL_REGISTRY

log = get_logger("models.seq")


def resolve_device(device: str = "auto") -> str:
    """设备解析：'auto' 自动检测——有 CUDA 用 cuda，其次 Apple MPS，否则 cpu；
    显式传 'cuda'/'cpu'/'mps' 则尊重配置（cuda 不可用时回退 cpu 并告警）。"""
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            log.info("检测到 GPU（CUDA）: %s，深度模型将使用 GPU 训练/推理", name)
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and \
                torch.backends.mps.is_available():
            log.info("检测到 Apple MPS，深度模型将使用 MPS 训练/推理")
            return "mps"
        log.info("未检测到 GPU，深度模型使用 CPU 训练/推理")
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("配置指定 cuda 但 CUDA 不可用，回退 CPU")
        return "cpu"
    return device


def _padded_windows(X: np.ndarray, window: int,
                    bounds: list[tuple[int, int]] | None = None) -> np.ndarray:
    """(n, f) → (n, window, f) 滑窗视图；头部复制首行填充（零拷贝 stride 视图）。

    W-1 修复（2026-09-10，指南 §10「窗口必须连续」）：给定 ``bounds``
    （common.schema.segment_bounds 的时间连续段）时，逐段构造——
    每段头部只复制**该段首行**，间断两侧的时间点绝不进入同一窗口；
    ``bounds=None`` 保留旧行为（整体头填充，纯位置滑窗，仅建议测试用）。
    """
    if bounds is None or (len(bounds) == 1 and bounds[0] == (0, len(X))):
        pad = np.repeat(X[:1], window - 1, axis=0)
        Xp = np.concatenate([pad, X], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(Xp, window, axis=0)
        return np.swapaxes(win, 1, 2)  # (n, window, f)
    return np.concatenate([_padded_windows(X[s:e], window) for s, e in bounds], axis=0)


class _SeqTorchModel(BaseModel):
    """torch 序列回归适配器基类：滑窗构造 / 训练循环 / 早停 / 批推理。"""

    name = "seq_base"

    def __init__(self, window: int = 96, epochs: int = 60, batch_size: int = 256,
                 lr: float = 1e-3, patience: int = 8, device: str = "auto",
                 random_state: int = 42, off_day_weight: float = 1.0,
                 off_day_thr_w: float = 10.0, **params) -> None:
        super().__init__(window=window, epochs=epochs, batch_size=batch_size,
                         lr=lr, patience=patience, device=device,
                         random_state=random_state, off_day_weight=off_day_weight,
                         off_day_thr_w=off_day_thr_w, **params)

    # 子类实现：返回 nn.Module，输入 (B, L, F) 输出 (B, K)
    def _build_net(self, n_feat: int, n_out: int):
        raise NotImplementedError

    def _off_day_weights(self, y: np.ndarray, index) -> np.ndarray:
        """全关日样本加权（⑯ 全关天虚报治理，2026-09-15）。

        目标日为「全关日」（当日目标功率峰值 < off_day_thr_w）的点，损失权重乘
        off_day_weight；权重按均值归一（整体损失量级不变，只改天型间相对权重），
        用于对消「训练池开机天占比高 → 全关天 MSE 占比过小 → 全关日虚报得不到
        充分抑制」的失效模式（2844 day_gate 试点 infer 实录定位）。
        off_day_weight=1.0（默认）恒返回全 1，与历史行为逐位一致；
        早停验证损失不加权（与基线早停语义一致，便于对照）。
        index 缺省时退化为点级判定（管线恒提供时间索引，正常不达此分支）。
        """
        w = np.ones(len(y), np.float32)
        boost = float(self.params.get("off_day_weight", 1.0))
        if boost == 1.0 or len(y) == 0:
            return w
        thr = float(self.params.get("off_day_thr_w", 10.0))
        y2 = np.asarray(y, np.float32)
        y0 = y2[:, 0] if y2.ndim == 2 else y2
        if index is None:
            peak = y0
        else:
            import pandas as pd
            day = pd.DatetimeIndex(index).floor("D")
            peak = pd.Series(y0).groupby(day).transform("max").to_numpy()
        off = peak < thr
        w[off] = np.float32(boost)
        if w.mean() > 0:
            w = w / w.mean()
        log.info("[%s] 全关日加权 off_day_weight=%.1f（thr=%.1fW）：全关日点 %d/%d，"
                 "权重均值归一 1.0", self.name, boost, thr, int(off.sum()), len(w))
        return w

    def _bounds(self, index, n: int) -> list[tuple[int, int]]:
        """由时间索引求连续段；index 缺省时退回纯位置单段（并告警，W-1）。"""
        if index is None:
            log.warning("[%s] 未提供时间索引，滑窗按纯位置构造（可能跨时间间断，"
                        "违反指南 §10「窗口必须连续」）", self.name)
            return [(0, n)]
        import pandas as pd

        bounds = segment_bounds(pd.DatetimeIndex(index), MODEL_STEP)
        log.info("[%s] 滑窗按时间连续段构造：%d 段（步长 %s，间断处不跨段）",
                 self.name, len(bounds), MODEL_STEP)
        return bounds

    def fit(self, X, y, feature_names=None, X_val=None, y_val=None,
            index=None, val_index=None, sample_weight=None,
            state_target=None, state_target_val=None, state_sample_weight=None,
            power_context=None, power_val_context=None) -> None:
        import torch

        if bool(self.params.get('adapters_enabled',False)) and (self.name != 'transformer' or
                not self.params.get('state_head_enabled',False) or state_target is None):
            raise ValueError('V3 dual adapters require Transformer and real state targets')
        if self.params.get('freeze_state_decision', False) and (
                self.name != 'transformer' or self.params.get('state_gate_enabled', False)):
            raise ValueError('reference state requires Transformer with raw (ungated) power')
        if self.params.get('power_independent_encoder') and (not self.params.get('power_conditional_residual')
                or not self.params.get('freeze_state_decision') or not self.params.get('power_objective_audit')):
            raise ValueError('independent power encoder requires frozen reference and audited bounded power')
        if self.params.get('power_conditional_residual') and self.params.get('adapters_enabled') and not self.params.get('power_objective_audit'):
            raise ValueError('conditional residual requires audited power optimization')
        seed = int(self.params["random_state"])
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)   # 打乱用独立 RNG（同种子可复现）
        window = int(self.params["window"])
        device = torch.device(resolve_device(self.params["device"]))
        self._n_feat, self._n_out = X.shape[1], y.shape[1]
        self._net = self._build_net(self._n_feat, self._n_out).to(device)
        if hasattr(self._net, "adapters_active"):
            self._net.adapters_active = False

        Xw = _padded_windows(np.asarray(X, np.float32), window,
                             self._bounds(index, len(X)))
        yt = np.asarray(y, np.float32)
        # —— 全关日样本加权（⑯，2026-09-15）：在全关日虚报主导的户上按需启用
        # （用户级 model_params: {"transformer": {"off_day_weight": 3.0}}）；
        # 权重由原始瓦数量纲计算，须在标签标准化之前。
        w_train = self._off_day_weights(yt, index)
        if sample_weight is not None:
            user_w = np.asarray(sample_weight, np.float32).reshape(-1)
            if len(user_w) != len(w_train) or not np.isfinite(user_w).all() or (user_w < 0).any():
                raise ValueError("sample_weight must be finite, nonnegative and match training rows")
            # Keep the existing off-day weighting, then normalize the combined weights
            # so the overall loss scale remains comparable to the historical baseline.
            w_train *= user_w
            if w_train.mean() > 0:
                w_train /= w_train.mean()
        # —— 标签标准化（0800 均值坍缩修复，2026-09-02）：y 原瓦数直接进 MSE 时，
        # 随机初始化网络前期梯度全在「常数输出爬向 y 均值」方向；小样本×大 batch
        # 下总步数不足以爬完，预测坍缩在远低于 on_thr_w 的窄带（F1=0 且 FP=0，
        # 貌似保守实为未收敛）。训练在标准化域进行，predict 反标准化还原瓦数——
        # 对照实验：0800 其他参数不动仅此一项，test F1 0→0.889。
        self._y_mean = yt.mean(axis=0)
        self._y_std = yt.std(axis=0)
        self._y_std[self._y_std < 1e-6] = 1.0   # 常量标签防除零
        yt = (yt - self._y_mean) / self._y_std
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        use_state_head = state_target is not None and bool(self.params.get("state_head_enabled", False))
        state_y = None
        state_w = None
        if use_state_head:
            state_y = np.asarray(state_target, np.float32).reshape(-1)
            if len(state_y) != len(Xw) or not np.isfinite(state_y).all():
                raise ValueError("state_target must be finite and match training rows")
            if state_sample_weight is None:
                state_w = np.ones(len(state_y), np.float32)
            else:
                state_w = np.asarray(state_sample_weight, np.float32).reshape(-1)
                if len(state_w) != len(state_y) or not np.isfinite(state_w).all() or (state_w < 0).any():
                    raise ValueError("state_sample_weight must be finite, nonnegative and match training rows")
                state_w = state_w / max(float(state_w.mean()), 1e-12)
            state_w = torch.from_numpy(state_w).to(device)
            state_y = torch.from_numpy(state_y).to(device)
        has_state_val = use_state_head and state_target_val is not None
        if has_state_val:
            state_y_val_np = np.asarray(state_target_val, np.float32).reshape(-1)
            if len(state_y_val_np) != len(X_val) or not np.isfinite(state_y_val_np).all():
                raise ValueError("state_target_val must be finite and match validation rows")
            state_y_val = torch.from_numpy(state_y_val_np).to(device)
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            vb = self._bounds(val_index, len(X_val))
            Xw_val = _padded_windows(np.asarray(X_val, np.float32), window, vb)
            yv_n = (np.asarray(y_val, np.float32) - self._y_mean) / self._y_std
            yv = torch.from_numpy(yv_n).to(device)   # 早停损失与训练同域

        opt = torch.optim.Adam(self._net.parameters(), lr=float(self.params["lr"]))
        loss_fn = torch.nn.MSELoss()
        # —— batch 自适应护栏：保证每 epoch ≥8 步梯度更新（下限 16），
        # 避免小样本×大 batch 的「每 epoch 2 步」欠训练；总步数过少时显式告警。
        bs = min(int(self.params["batch_size"]), max(16, len(Xw) // 8))
        total_steps = -(-len(Xw) // bs) * int(self.params["epochs"])
        if bs < int(self.params["batch_size"]):
            log.info("[%s] batch_size 自适应 %d→%d（训练样本 %d，保证每 epoch ≥8 步）",
                     self.name, int(self.params["batch_size"]), bs, len(Xw))
        if total_steps < 500:
            log.warning("[%s] UNDER_TRAINED 风险：总梯度步数≈%d（<500），样本 %d×epochs %s "
                        "可能不足以收敛，建议增大 epochs 或补充训练数据",
                        self.name, total_steps, len(Xw), self.params["epochs"])
        best_val, best_state, bad = float("inf"), None, 0

        snapshot_mode = self.params.get('pretraining_snapshot_mode')
        snapshot_path = None
        if snapshot_mode:
            if self.name != 'transformer' or snapshot_mode not in {'write', 'read'}:
                raise ValueError('Snapshots require V3 Transformer write/read mode')
            if not self.params.get('freeze_state_decision', False) or (snapshot_mode == 'write') == bool(self.params.get('adapters_enabled', False)):
                raise ValueError('Snapshot producer must disable adapters; reader must enable adapters; frozen reference required')
            from pathlib import Path
            from nilm.v3_runtime.models.pretraining_snapshot import snapshot_key, restore
            key = snapshot_key(self.params, dict(
                train_x=np.asarray(X, np.float32), train_y=yt, train_weights=w_train,
                train_bounds=np.asarray(self._bounds(index, len(X)), dtype=np.int64),
                val_x=np.asarray(X_val, np.float32) if has_val else None,
                val_bounds=np.asarray(vb, dtype=np.int64) if has_val else None,
                val_y=yv_n if has_val else None,
                state_y=state_target, state_val=state_target_val,
                state_weights=state_sample_weight,
                y_mean=self._y_mean, y_std=self._y_std), feature_names, device, self._net)
            from nilm.v3_runtime.models.snapshot_paths import io_path, prepare_write
            snapshot_path = io_path(Path(self.params['pretraining_snapshot_root']) / (key + '.pt'))
            if snapshot_mode == 'read':
                digest = restore(snapshot_path, key, self._net)
                log.info('Shared pretraining snapshot read: %s; pretraining skipped', key)
                self.pretraining_snapshot_ = dict(key=key, mode='read', state_hash=digest,
                                                  pretraining_skipped=True)
            else:
                snapshot_path = prepare_write(snapshot_path)

        for epoch in range(0 if snapshot_mode == 'read' else int(self.params["epochs"])):
            self._net.train()
            perm = rng.permutation(len(Xw))
            total = 0.0
            for s in range(0, len(perm), bs):
                idx = perm[s:s + bs]
                xb = torch.from_numpy(np.ascontiguousarray(Xw[idx])).to(device)
                yb = torch.from_numpy(yt[idx]).to(device)
                opt.zero_grad()
                wb = torch.from_numpy(w_train[idx]).to(device)
                output = self._net(xb)
                if isinstance(output, tuple):
                    pred, state_logits = output
                else:
                    pred, state_logits = output, None
                diff = pred - yb
                loss = (wb.unsqueeze(1) * diff * diff).mean()   # 加权 MSE（w 均值已归一）
                if use_state_head:
                    if state_logits is None:
                        raise RuntimeError("state head enabled but model returned no state logits")
                    import torch.nn.functional as F
                    bce = F.binary_cross_entropy_with_logits(
                        state_logits, state_y[idx], reduction="none")
                    loss = loss + float(self.params.get("state_loss_weight", 0.5)) * (
                        bce * state_w[idx]).mean()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            train_loss = total / len(Xw)

            if has_val:  # 早停：验证损失不再下降 patience 轮则回滚最优权重
                self._net.eval()
                with torch.no_grad():
                    out_val = self._net(torch.from_numpy(np.ascontiguousarray(Xw_val)).to(device))
                    if isinstance(out_val, tuple):
                        pv, state_logits_val = out_val
                    else:
                        pv, state_logits_val = out_val, None
                    val_loss = float(loss_fn(pv, yv))
                    if has_state_val and state_logits_val is not None:
                        import torch.nn.functional as F
                        val_loss += float(self.params.get("state_loss_weight", 0.5)) * float(
                            F.binary_cross_entropy_with_logits(state_logits_val, state_y_val))
                if val_loss < best_val - 1e-9:
                    best_val, bad = val_loss, 0
                    best_state = {k: v.detach().clone()
                                  for k, v in self._net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= int(self.params["patience"]):
                        log.info("[%s] 早停于 epoch %d（best val_loss=%.6f）",
                                 self.name, epoch + 1, best_val)
                        break
            log.debug("[%s] epoch %d train_loss=%.6f", self.name, epoch + 1, train_loss)

        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._net.eval()
        if snapshot_mode == 'write':
            from nilm.v3_runtime.models.pretraining_snapshot import publish
            digest = publish(snapshot_path, key, self._net)
            log.info('Shared pretraining snapshot written: %s', key)
            self.pretraining_snapshot_ = dict(key=key, mode='write', state_hash=digest,
                                              pretraining_skipped=False)
        if self.name == 'transformer':
            import hashlib
            from nilm.v3_runtime.models.task_adapters import parameter_hash
            def array_digest(value):
                if value is None:
                    return None
                value = np.ascontiguousarray(value)
                return hashlib.sha256((str(value.shape)+str(value.dtype)).encode()+value.tobytes()).hexdigest()
            self.training_identity_ = dict(
                backbone_hash=parameter_hash(self._net, ('proj.', 'pos', 'enc.')),
                power_head_hash=parameter_hash(self._net, ('head.',)),
                state_head_hash=parameter_hash(self._net, ('state_head.',)),
                train_x=array_digest(np.asarray(X, np.float32)), train_y=array_digest(np.asarray(y, np.float32)),
                val_x=array_digest(np.asarray(X_val, np.float32)) if has_val else None,
                val_y=array_digest(np.asarray(y_val, np.float32)) if has_val else None,
                sample_weights=array_digest(w_train),
                y_mean=self._y_mean.tolist(), y_std=self._y_std.tolist())
        if bool(self.params.get('freeze_state_decision', False)):
            if hasattr(self._net, 'power_residual_scale'):
                self._net.power_residual_scale.copy_(torch.as_tensor(self._y_std, device=device))
            self._net.capture_state_reference()
            for parameter in self._net.parameters():
                parameter.requires_grad_(False)
        if self.name == 'transformer' and bool(self.params.get('adapters_enabled',False)):
            from nilm.v3_runtime.models.task_adapters import finetune_tasks
            self.adapter_training_ = finetune_tasks(self._net,self.params,Xw,yt,w_train,state_y,state_w,
                Xw_val=Xw_val if has_val else None,power_val=yv if has_val else None,
                state_val=state_y_val if has_state_val else None,
                power_context=power_context, power_val_context=power_val_context,
                y_mean=self._y_mean, y_std=self._y_std)

    def _predict_windows(self, Xw: np.ndarray, device):
        """批量前向（返回 torch.Tensor，调用方决定 detach/numpy）。"""
        import torch

        outs = []
        bs = int(self.params["batch_size"])
        for s in range(0, len(Xw), bs):
            xb = torch.from_numpy(np.ascontiguousarray(Xw[s:s + bs])).to(device)
            out = self._net(xb)
            outs.append(out[0] if isinstance(out, tuple) else out)
        return torch.cat(outs, dim=0)

    def predict(self, X, index=None) -> np.ndarray:
        return self._predict_power(X, index=index, reference=False)

    def predict_state_power(self, X, index=None) -> np.ndarray:
        """Immutable pre-adapter power used ONLY for state policy decisions."""
        return self._predict_power(X, index=index,
            reference=bool(self.params.get('freeze_state_decision', False)))

    def _predict_power(self, X, index=None, reference=False) -> np.ndarray:
        import torch

        # 每次推理独立解析设备：GPU 机器训练的模型可在 CPU 机器加载推理（反之亦然）
        device = torch.device(resolve_device(self.params["device"]))
        self._net.to(device)
        Xw = _padded_windows(np.asarray(X, np.float32), int(self.params["window"]),
                             self._bounds(index, len(X)))
        self._net.eval()
        with torch.no_grad():
            outputs = []
            probs = []
            bs = int(self.params["batch_size"])
            for start in range(0, len(Xw), bs):
                xb = torch.from_numpy(np.ascontiguousarray(Xw[start:start + bs])).to(device)
                out = self._net.forward_reference(xb) if reference else self._net(xb)
                if isinstance(out, tuple):
                    power_out, logits = out
                    probs.append(torch.sigmoid(logits).cpu().numpy())
                else:
                    power_out = out
                outputs.append(power_out)
            out = torch.cat(outputs, dim=0)
        pred = out.cpu().numpy().reshape(len(X), self._n_out)
        # 标签标准化的反变换（旧模型 pickle 无该属性时兼容直通）
        if getattr(self, "_y_mean", None) is not None:
            pred = pred * self._y_std + self._y_mean
        if probs and bool(self.params.get("state_gate_enabled", False)):
            p_on = np.concatenate(probs).reshape(-1)
            threshold = float(getattr(self, "_state_gate_threshold",
                                      self.params.get("state_gate_threshold", 0.5)))
            pred[p_on < threshold, :] = 0.0
        return pred

    def predict_state_probability(self, X, index=None) -> np.ndarray:
        """Return auxiliary on-state probability without applying the power gate."""
        import torch
        if not bool(self.params.get("state_head_enabled", False)):
            raise RuntimeError("state head is not enabled for this model")
        device = torch.device(resolve_device(self.params["device"]))
        self._net.to(device).eval()
        Xw = _padded_windows(np.asarray(X, np.float32), int(self.params["window"]),
                             self._bounds(index, len(X)))
        probabilities = []
        with torch.no_grad():
            bs = int(self.params["batch_size"])
            for start in range(0, len(Xw), bs):
                xb = torch.from_numpy(np.ascontiguousarray(Xw[start:start + bs])).to(device)
                out = (self._net.forward_reference(xb) if self.params.get('freeze_state_decision', False)
                       else self._net(xb))
                if not isinstance(out, tuple):
                    raise RuntimeError("state head is not present in the fitted network")
                probabilities.append(torch.sigmoid(out[1]).cpu().numpy())
        return np.concatenate(probabilities).reshape(-1)

    def set_state_gate_threshold(self, threshold: float) -> None:
        threshold = float(threshold)
        if not 0.0 < threshold < 1.0:
            raise ValueError("state gate threshold must be between zero and one")
        self._state_gate_threshold = threshold

    # ---- 持久化：nn.Module 为局部类不可直接 pickle——只序列化权重 state_dict，
    #      反序列化时经 _build_net 重建结构再载入权重（BaseModel.load 路径不变）。
    def __getstate__(self) -> dict:
        state = {k: v for k, v in self.__dict__.items() if k != "_net"}
        if getattr(self, "_net", None) is not None:
            state["_net_state_dict"] = {k: v.cpu() for k, v in
                                        self._net.state_dict().items()}
        return state

    def __setstate__(self, state: dict) -> None:
        net_state = state.pop("_net_state_dict", None)
        self.__dict__.update(state)
        if net_state is not None:
            self._net = self._build_net(self._n_feat, self._n_out)
            self._net.load_state_dict(net_state)
            self._net.eval()
            if self.params.get('freeze_state_decision', False):
                for parameter in self._net.parameters():
                    parameter.requires_grad_(False)


@MODEL_REGISTRY.register("lstm")
class LSTMDisaggregator(_SeqTorchModel):
    """LSTM 时序回归：LSTM 末隐状态 → 全连接头。"""

    name = "lstm"

    def __init__(self, hidden_size: int = 64, num_layers: int = 1,
                 dropout: float = 0.0, **params) -> None:
        super().__init__(hidden_size=hidden_size, num_layers=num_layers,
                         dropout=dropout, **params)

    def _build_net(self, n_feat: int, n_out: int):
        import torch.nn as nn

        hidden = int(self.params["hidden_size"])
        layers = int(self.params["num_layers"])

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers,
                                    batch_first=True,
                                    dropout=float(0.0 if layers == 1 else 0.1))
                self.head = nn.Linear(hidden, n_out)

            def forward(self, x):  # x: (B, L, F)
                out, _ = self.lstm(x)
                return self.head(out[:, -1])

        return Net()


@MODEL_REGISTRY.register("cnn1d")
class CNN1DDisaggregator(_SeqTorchModel):
    """1D-CNN 时序回归（Seq2Point 风格）：卷积堆叠 → 全局平均池化 → 全连接头。"""

    name = "cnn1d"

    def __init__(self, channels: int = 32, kernel_size: int = 5,
                 num_blocks: int = 3, **params) -> None:
        super().__init__(channels=channels, kernel_size=kernel_size,
                         num_blocks=num_blocks, **params)

    def _build_net(self, n_feat: int, n_out: int):
        import torch.nn as nn

        ch = int(self.params["channels"])
        k = int(self.params["kernel_size"])
        blocks = int(self.params["num_blocks"])

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                convs, c_in = [], n_feat
                for _ in range(blocks):
                    convs += [nn.Conv1d(c_in, ch, k, padding=k // 2), nn.ReLU()]
                    c_in = ch
                self.conv = nn.Sequential(*convs)
                self.head = nn.Linear(ch, n_out)

            def forward(self, x):  # x: (B, L, F) → Conv1d 期望 (B, F, L)
                h = self.conv(x.transpose(1, 2))
                return self.head(h.mean(dim=2))

        return Net()


@MODEL_REGISTRY.register("transformer")
class TransformerDisaggregator(_SeqTorchModel):
    """Transformer 时序回归：线性投影 + 位置编码 → Encoder → 末 token → 全连接头。"""

    name = "transformer"

    def __init__(self, d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 128, dropout: float = 0.1, **params) -> None:
        super().__init__(d_model=d_model, nhead=nhead, num_layers=num_layers,
                         dim_feedforward=dim_feedforward, dropout=dropout, **params)

    def _build_net(self, n_feat: int, n_out: int):
        import torch
        import torch.nn as nn

        d = int(self.params["d_model"])
        window = int(self.params["window"])

        class Net(nn.Module):
            def __init__(self, p) -> None:
                super().__init__()
                self.proj = nn.Linear(n_feat, d)
                self.pos = nn.Parameter(torch.zeros(1, window, d))
                layer = nn.TransformerEncoderLayer(
                    d_model=d, nhead=int(p["nhead"]),
                    dim_feedforward=int(p["dim_feedforward"]),
                    dropout=float(p["dropout"]), batch_first=True)
                self.enc = nn.TransformerEncoder(layer, int(p["num_layers"]))
                self.head = nn.Linear(d, n_out)
                self.adapters_active = bool(p.get('adapters_enabled',False))
                if self.adapters_active:
                    hidden=int(p.get('adapter_hidden',16))
                    if hidden<1:raise ValueError('adapter_hidden must be positive')
                    def adapter():
                        layer=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.Linear(hidden,d))
                        nn.init.zeros_(layer[-1].weight);nn.init.zeros_(layer[-1].bias)
                        return layer
                    # Adapter initialization must not shift baseline pretraining RNG.
                    with torch.random.fork_rng(devices=[]):
                        self.power_adapter=adapter();self.state_adapter=adapter()
                self.state_head_enabled = bool(p.get("state_head_enabled", False))
                self.state_head = nn.Linear(d, 1) if self.state_head_enabled else None
                self.reference_enabled = bool(p.get('freeze_state_decision', False))
                if self.reference_enabled:
                    import copy
                    self.reference_head = copy.deepcopy(self.head)
                    self.reference_state_head = copy.deepcopy(self.state_head)
                    for module in (self.reference_head, self.reference_state_head):
                        if module is not None:
                            for value in module.parameters():
                                value.requires_grad_(False)

                self.conditional_residual = bool(p.get('power_conditional_residual', False))
                if self.conditional_residual and self.adapters_active:
                    limit = float(p.get('power_residual_limit', .1))
                    if not np.isfinite(limit) or limit <= 0:
                        raise ValueError('residual limit must be finite and positive')
                    self.residual_limit = limit
                    self.residual_condition = p.get('power_residual_condition', 'full')
                    if self.residual_condition not in {'full', 'latent_only'}:
                        raise ValueError('unknown power_residual_condition')
                    self.independent_power = bool(p.get('power_independent_encoder', False))
                    if self.independent_power:
                        if self.residual_condition != 'full':
                            raise ValueError('independent power encoder cannot mix residual-condition ablations')
                        if not self.reference_enabled:
                            raise ValueError('independent power encoder requires frozen reference')
                        # Deep copies consume no random numbers and never alias state tensors.
                        # Re-synchronized AFTER baseline pretraining/snapshot restore below.
                        import copy
                        self.power_tower = nn.Module()
                        self.power_tower.proj = copy.deepcopy(self.proj)
                        self.power_tower.enc = copy.deepcopy(self.enc)
                        self.power_tower.head = copy.deepcopy(self.head)
                        self.power_tower.register_parameter('pos', nn.Parameter(self.pos.detach().clone()))
                    else:
                        with torch.random.fork_rng(devices=[]):
                            self.power_residual = nn.Sequential(nn.Linear(d+n_feat+n_out, 16), nn.GELU(), nn.Linear(16, n_out))
                            nn.init.zeros_(self.power_residual[-1].weight)
                            nn.init.zeros_(self.power_residual[-1].bias)
                    self.register_buffer('power_residual_scale', torch.ones(n_out))

            def capture_state_reference(self):
                if hasattr(self, 'power_tower'):
                    # Never initialize the power Encoder from pretraining-time random weights.
                    for name in ('proj', 'enc', 'head'):
                        getattr(self.power_tower, name).load_state_dict(getattr(self, name).state_dict())
                    with torch.no_grad():
                        self.power_tower.pos.copy_(self.pos)
                self.reference_head.load_state_dict(self.head.state_dict())
                if self.reference_state_head is not None:
                    self.reference_state_head.load_state_dict(self.state_head.state_dict())

            def forward_reference(self, x):
                # Share the immutable Encoder; retain only separate reference heads.
                h = self.enc(self.proj(x) + self.pos[:, :x.shape[1]])[:, -1]
                power = self.reference_head(h)
                if self.reference_state_head is not None:
                    return power, self.reference_state_head(h).squeeze(-1)
                return power

            def forward(self, x):  # x: (B, L, F)
                h = self.proj(x) + self.pos[:, :x.shape[1]]
                h = self.enc(h)[:, -1]
                if getattr(self, 'conditional_residual', False) and self.adapters_active:
                    base = self.head(h)
                    if getattr(self, 'independent_power', False):
                        tower = self.power_tower
                        hp = tower.enc(tower.proj(x) + tower.pos[:, :x.shape[1]])[:, -1]
                        # z -> cap delta -> bounded cap correction -> z. Base never receives gradients.
                        delta = (tower.head(hp)-base.detach()) * self.power_residual_scale
                        residual = self.residual_limit * torch.tanh(delta/self.residual_limit)
                        return base + residual/self.power_residual_scale, self.state_head(h).squeeze(-1)
                    # Keep architecture/RNG/capacity identical; ablate only shortcut inputs.
                    raw_condition, base_condition = x[:, -1].detach(), base.detach()
                    if self.residual_condition == 'latent_only':
                        raw_condition = torch.zeros_like(raw_condition)
                        base_condition = torch.zeros_like(base_condition)
                    condition = torch.cat([h.detach(), raw_condition, base_condition], dim=1)
                    residual = self.residual_limit * torch.tanh(self.power_residual(condition))
                    power = base + residual / self.power_residual_scale
                    return power, self.state_head(h).squeeze(-1)
                hp=h+self.power_adapter(h) if self.adapters_active else h
                hs=h+self.state_adapter(h) if self.adapters_active else h
                power = self.head(hp)
                if self.state_head is not None:
                    return power, self.state_head(hs).squeeze(-1)
                return power

        return Net(self.params)
