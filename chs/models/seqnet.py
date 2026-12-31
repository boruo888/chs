# -*- coding: utf-8 -*-
"""CHSNet：序列 + 截面的双分支神经网络（「参考开源 Kronos 的 K 线序列建模思想，但轻得多」）。

输入：
  1) 过去 L=40 个交易日的 6 通道量价序列（日收益、振幅、收盘位置、量能 z、额能 z、超额日收益）
     → 单层 GRU(hidden=48) 取末态；
  2) 当日 65 个特征的横截面百分位（[-1,1]）→ 与 GRU 隐状态拼接 → MLP；
输出：
  * 10 日超额收益的 5 个分位（用「基准 + 4 个正增量」参数化，天然单调）；
  * 10 日超额为正的概率 logit。

训练目标：pinball loss（5 个分位）+ BCE（方向）。
它的定位是 GBDT 的「异质队友」：GBDT 看手工特征的当日截面，CHSNet 看序列形态；
两者在验证段的 RankIC 决定集成权重（见 pipeline.py）。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

F32 = np.float32
Q_ALPHAS = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float32)
N_CHANNELS = 6
SEQ_LEN = 40


# ---------------------------------------------------------------------------
# 序列通道构建（缓存到 data/cache/seq_channels.npy，形状 (6, T, N) float32）
# ---------------------------------------------------------------------------

def build_seq_channels(panel) -> np.ndarray:
    """6 通道日频序列，数值都做了温和截断，缺失填 0。"""
    from ..features import ops as O
    from ..features.engine import compute_base

    base = compute_base(panel)
    c = base["c"]
    h = panel.high.astype(F32)
    l = panel.low.astype(F32)
    v = panel.volume.astype(F32)
    a = panel.amount.astype(F32)
    r1 = base["r1"]
    T, N = c.shape

    def zscore60(x: np.ndarray) -> np.ndarray:
        lx = np.log(np.maximum(x, 1.0))
        m = O.roll_mean(lx, 60, min_periods=20)
        sd = O.roll_std(lx, 60, min_periods=20)
        z = (lx - m) / np.maximum(sd, 1e-6)
        return np.clip(z, -5.0, 5.0).astype(F32)

    with np.errstate(divide="ignore", invalid="ignore"):
        rng = np.log(h / l).astype(F32)
        loc = ((c - l) / np.maximum(h - l, 1e-9) * 2.0 - 1.0).astype(F32)
    # 超额日收益：减去当日横截面等权均值
    ok = np.isfinite(r1)
    mu = np.where(ok.sum(1) > 0, np.where(ok, r1, 0.0).sum(1) / np.maximum(ok.sum(1), 1), 0.0).astype(F32)
    ex_r1 = (r1 - mu[:, None]).astype(F32)

    chans = np.stack([
        np.clip(r1, -0.21, 0.21),
        np.clip(rng, 0.0, 0.5),
        np.clip(loc, -1.0, 1.0),
        zscore60(v),
        zscore60(a),
        np.clip(ex_r1, -0.21, 0.21),
    ], axis=0).astype(F32)
    chans[~np.isfinite(chans)] = 0.0
    return chans


def build_seq_channels_cache(panel, paths) -> np.ndarray:
    chans = build_seq_channels(panel)
    np.save(paths.cache / "seq_channels.npy", chans)
    return chans


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def cs_rank_by_date(X: np.ndarray, t_pos: np.ndarray) -> np.ndarray:
    """把每个交易日内的特征做横截面百分位（[-1,1]），NaN → 0。"""
    out = np.empty_like(X, dtype=F32)
    order = np.argsort(t_pos, kind="stable")
    Xs = X[order]
    ts = t_pos[order]
    out_s = np.zeros_like(Xs, dtype=F32)
    uniq, starts = np.unique(ts, return_index=True)
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        sub = Xs[a:b]
        n = b - a
        if n <= 1:
            continue
        nanm = ~np.isfinite(sub)
        sub2 = np.where(nanm, np.nan, sub)
        # 用双 argsort 得到列内秩；NaN 的秩也计算但最后置 0
        order1 = np.argsort(sub2, axis=0, kind="stable")
        ranks = np.empty_like(order1)
        rows = np.arange(n)[:, None]
        np.put_along_axis(ranks, order1, rows.repeat(sub2.shape[1], axis=1), axis=0)
        pct = ranks.astype(F32) / F32(max(n - 1, 1)) * 2.0 - 1.0
        pct[nanm] = 0.0
        out_s[a:b] = pct
    out[order] = out_s
    return out


def cs_rank_day(X: np.ndarray) -> np.ndarray:
    """单日截面的 ranks（用于实盘预测）。"""
    n, f = X.shape
    X2 = np.where(np.isfinite(X), X, np.nan)
    o = np.argsort(X2, axis=0, kind="stable")
    ranks = np.empty_like(o)
    rows = np.arange(n)[:, None]
    np.put_along_axis(ranks, o, rows.repeat(f, axis=1), axis=0)
    pct = ranks.astype(F32) / F32(max(n - 1, 1)) * 2.0 - 1.0
    pct[~np.isfinite(X)] = 0.0
    return pct


def gather_sequences(seq_chan: np.ndarray, t_arr: np.ndarray, col_arr: np.ndarray,
                     seq_len: int = SEQ_LEN) -> np.ndarray:
    """按 (t, col) 索引取过去 seq_len 日序列 → (B, seq_len, 6)，越界/缺失填 0。"""
    T = seq_chan.shape[1]
    B = len(t_arr)
    offs = np.arange(seq_len, dtype=np.int64)[None, :] - (seq_len - 1)  # (1, L), 相对 t
    tt = t_arr[:, None] + offs                                          # (B, L)
    valid = (tt >= 0) & (tt < T)
    ttc = np.clip(tt, 0, T - 1)
    out = np.zeros((B, seq_len, N_CHANNELS), dtype=F32)
    cols = col_arr[:, None]
    for k in range(N_CHANNELS):
        vals = seq_chan[k][ttc, cols]
        out[:, :, k] = np.where(valid, vals, 0.0)
    return out


# ---------------------------------------------------------------------------
# 模型（torch，延迟导入）
# ---------------------------------------------------------------------------

def make_model(n_static: int, hidden: int = 48):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CHSNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(N_CHANNELS, hidden, num_layers=1, batch_first=True)
            self.mlp = nn.Sequential(
                nn.Linear(hidden + n_static, 128), nn.GELU(), nn.Dropout(0.10),
                nn.Linear(128, 64), nn.GELU(),
            )
            self.q_base = nn.Linear(64, 1)   # q10
            self.q_inc = nn.Linear(64, 4)    # 4 个 softplus 正增量
            self.dir_head = nn.Linear(64, 1)

        def forward(self, seq, static):
            h = self.gru(seq)[0][:, -1]
            z = self.mlp(torch.cat([h, static], dim=1))
            base = self.q_base(z)
            inc = F.softplus(self.q_inc(z))
            q = torch.cat([base, base + torch.cumsum(inc, dim=1)], dim=1)  # (B,5) 单调
            logit = self.dir_head(z).squeeze(-1)
            return q, logit

    return CHSNet()


def _batch_tensors(frame_x: np.ndarray, seq_chan: np.ndarray, t_arr, col_arr, idx, device):
    import torch
    seq = gather_sequences(seq_chan, t_arr[idx], col_arr[idx])
    seq_t = torch.from_numpy(np.ascontiguousarray(seq)).to(device, non_blocking=True)
    st_t = torch.from_numpy(np.ascontiguousarray(frame_x[idx])).to(device, non_blocking=True)
    return seq_t, st_t


def fit_chsnet(X_rank: np.ndarray, y_ex: np.ndarray, t_arr: np.ndarray, col_arr: np.ndarray,
               seq_chan: np.ndarray, es_idx: np.ndarray, fit_idx: np.ndarray,
               epochs: int = 8, steps_per_epoch: int = 220, batch: int = 3072,
               lr: float = 1.2e-3, seed: int = 42, device: str | None = None,
               log=print) -> dict:
    """训练 CHSNet；用 es_idx（时间上最后一段日期）选最优 epoch。返回 state_dict 与训练信息。"""
    import torch
    import torch.nn.functional as Fn

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(X_rank.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    alphas = torch.tensor(Q_ALPHAS, device=device, dtype=torch.float32)

    y_fit = np.clip(y_ex, -0.35, 0.35).astype(F32)
    # ES 子集（固定抽样，避免每轮波动）
    rng = np.random.default_rng(seed)
    es_sub = es_idx if len(es_idx) <= 40000 else rng.choice(es_idx, 40000, replace=False)
    es_sub = np.asarray(es_sub)

    def evaluate_es() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for a in range(0, len(es_sub), 8192):
                idx = es_sub[a:a + 8192]
                seq, st = _batch_tensors(X_rank, seq_chan, t_arr, col_arr, idx, device)
                q, logit = model(seq, st)
                yt = torch.from_numpy(y_fit[idx]).to(device)
                e = yt[:, None] - q
                ql = torch.maximum(alphas * e, (alphas - 1.0) * e).mean()
                bc = Fn.binary_cross_entropy_with_logits(logit, (yt > 0).float())
                losses.append(float((ql + 0.5 * bc).item()) * len(idx))
        model.train()
        return float(sum(losses) / max(len(es_sub), 1))

    best_state, best_loss, best_epoch = None, 1e9, 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            idx = rng.integers(0, len(fit_idx), size=batch)
            idx = fit_idx[idx]
            seq, st = _batch_tensors(X_rank, seq_chan, t_arr, col_arr, idx, device)
            q, logit = model(seq, st)
            yt = torch.from_numpy(y_fit[idx]).to(device)
            e = yt[:, None] - q
            ql = torch.maximum(alphas * e, (alphas - 1.0) * e).mean()
            bc = Fn.binary_cross_entropy_with_logits(logit, (yt > 0).float())
            loss = ql + 0.5 * bc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        es_loss = evaluate_es()
        log(f"[chsnet] epoch {ep}/{epochs} train={tot / steps_per_epoch:.5f} es={es_loss:.5f}")
        if es_loss < best_loss:
            best_loss, best_epoch = es_loss, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"state_dict": best_state, "best_epoch": best_epoch, "best_loss": best_loss, "n_static": int(X_rank.shape[1]),
            "device": device}


def predict_chsnet(state_dict: dict, n_static: int, X_rank: np.ndarray, t_arr: np.ndarray,
                   col_arr: np.ndarray, seq_chan: np.ndarray, batch: int = 8192,
                   device: str | None = None):
    """返回 (q[M,5], p[M])，q 已按分位顺序单调。"""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(int(n_static))
    model.load_state_dict(state_dict)
    model.to(device).eval()
    M = len(t_arr)
    q_out = np.empty((M, 5), dtype=F32)
    p_out = np.empty(M, dtype=F32)
    with torch.no_grad():
        for a in range(0, M, batch):
            b = min(a + batch, M)
            idx = np.arange(a, b)
            seq, st = _batch_tensors(X_rank, seq_chan, t_arr, col_arr, idx, device)
            q, logit = model(seq, st)
            q_out[a:b] = q.cpu().numpy()
            p_out[a:b] = torch.sigmoid(logit).cpu().numpy()
    return q_out, p_out
