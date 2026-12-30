# -*- coding: utf-8 -*-
"""CHS 日报：单文件自包含 HTML（内联 CSS + 手写 SVG 图表，无外部依赖、离线可看）。

内容：
  1. 市场温度计（指数、宽度、波动、市场 10 日分布、制度判定）
  2. 今日焦点 Top 12 卡片（迷你扇形图 + 方向概率 + 区间 + 形态 + 回撤预算 + 驱动因子）
  3. Top 30 明细表（可下载 CSV 同源）
  4. 样本外体检（滚动 3 折 + 汇总：RankIC/ICIR/AUC/方向准确率/覆盖率/分位损失）
  5. 校准图（预测概率 vs 实际频率）+ 共形校准前后覆盖率对比
  6. 10 日调仓回测净值曲线（策略 vs 等权 vs 沪深300）
  7. 特征重要性 Top 20 + 免责声明
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np

from .config import SETTINGS, Settings
from .eval.metrics import daily_rank_ic, decile_spread, direction_accuracy, ic_summary
from .models.calibrate import brier, reliability_table

E = html.escape


# ---------------------------------------------------------------------------
# SVG 小工具
# ---------------------------------------------------------------------------

def _poly(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _fmt_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%"


def fan_svg(fd: dict, close: float, w: int = 232, h: int = 112) -> str:
    hist = np.asarray(fd["hist"], dtype=float)
    med = np.asarray(fd["med"], dtype=float)
    q10, q25 = np.asarray(fd["q10"]), np.asarray(fd["q25"])
    q75, q90 = np.asarray(fd["q75"]), np.asarray(fd["q90"])
    fc_vals = close * (1.0 + q10)
    fc_vals = np.concatenate([fc_vals, close * (1 + q90), close * (1 + med), [hist.min(), hist.max()]])
    lo, hi = float(fc_vals.min()), float(fc_vals.max())
    pad = (hi - lo) * 0.08 + 1e-6
    lo, hi = lo - pad, hi + pad
    n_hist = len(hist)
    n_tot = n_hist + 10
    ml, mr, mt, mb = 4, 4, 6, 12
    pw, ph = w - ml - mr, h - mt - mb

    def sx(i: float) -> float:
        return ml + pw * i / max(n_tot - 1, 1)

    def sy(v: float) -> float:
        return mt + ph * (1 - (v - lo) / (hi - lo))

    # 历史
    hp = _poly([(sx(i), sy(hist[i])) for i in range(n_hist)])
    # 预测 x 点：n_hist-1 是最后历史点（h=0）
    xs = [sx(n_hist - 1 + k) for k in range(11)]

    def band_poly(lo_arr: np.ndarray, hi_arr: np.ndarray) -> str:
        top = [(xs[k], sy(close * (1 + hi_arr[k]))) for k in range(11)]
        bot = [(xs[k], sy(close * (1 + lo_arr[k]))) for k in range(10, -1, -1)]
        return _poly(top + bot)

    med_pts = _poly([(xs[k], sy(close * (1 + med[k]))) for k in range(11)])
    sep_x = sx(n_hist - 1)
    svg = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="6" fill="#fbfcfe"/>',
        f'<polygon points="{band_poly(q10, q90)}" fill="#93c5fd" fill-opacity="0.35"/>',
        f'<polygon points="{band_poly(q25, q75)}" fill="#60a5fa" fill-opacity="0.40"/>',
        f'<polyline points="{hp}" fill="none" stroke="#475569" stroke-width="1.4"/>',
        f'<polyline points="{med_pts}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3 2"/>',
        f'<line x1="{sep_x:.1f}" y1="{mt}" x2="{sep_x:.1f}" y2="{h - mb}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2 3"/>',
        f'<text x="{ml}" y="{h - 2}" font-size="9" fill="#94a3b8">近{len(hist)}日</text>',
        f'<text x="{w - mr}" y="{h - 2}" font-size="9" fill="#94a3b8" text-anchor="end">未来10日</text>',
        '</svg>',
    ]
    return "".join(svg)


def line_svg(series: list[dict], w: int = 780, h: int = 260, y_label: str = "净值") -> str:
    """series: [{x: [0..n], y: [...], color, name}]，等权拼接后的净值曲线。"""
    ml, mr, mt, mb = 48, 14, 14, 26
    pw, ph = w - ml - mr, h - mt - mb
    ys = np.concatenate([np.asarray(s["y"], dtype=float) for s in series])
    lo, hi = float(np.nanmin(ys)), float(np.nanmax(ys))
    if hi - lo < 1e-6:
        hi = lo + 0.01
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    n = max(len(s["y"]) for s in series)

    def sx(i: float) -> float:
        return ml + pw * i / max(n - 1, 1)

    def sy(v: float) -> float:
        return mt + ph * (1 - (v - lo) / (hi - lo))

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">',
           f'<rect width="{w}" height="{h}" fill="#fbfcfe" rx="8"/>']
    for g in range(5):
        v = lo + (hi - lo) * g / 4
        y = sy(v)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{ml - 6}" y="{y + 3:.1f}" font-size="10" fill="#64748b" text-anchor="end">{v:.2f}</text>')
    for s in series:
        pts = _poly([(sx(i), sy(v)) for i, v in enumerate(s["y"])])
        out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="1.8"/>')
    # 图例
    lx = ml + 6
    for s in series:
        out.append(f'<rect x="{lx}" y="{mt - 8}" width="10" height="3" fill="{s["color"]}"/>')
        out.append(f'<text x="{lx + 14}" y="{mt - 5}" font-size="10" fill="#334155">{E(s["name"])}</text>')
        lx += 26 + 12 * len(s["name"])
    out.append(f'<text x="{ml}" y="{h - 8}" font-size="10" fill="#64748b">{y_label} · {n} 个持仓期（每期 10 个交易日）</text>')
    out.append('</svg>')
    return "".join(out)


def reliability_svg(rows: list[dict], w: int = 320, h: int = 240) -> str:
    ml, mr, mt, mb = 34, 10, 12, 28
    pw, ph = w - ml - mr, h - mt - mb

    def sx(p: float) -> float:
        return ml + pw * p

    def sy(p: float) -> float:
        return mt + ph * (1 - p)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">',
           f'<rect width="{w}" height="{h}" fill="#fbfcfe" rx="8"/>',
           f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>']
    for g in (0.25, 0.5, 0.75):
        out.append(f'<line x1="{ml}" y1="{sy(g):.1f}" x2="{w - mr}" y2="{sy(g):.1f}" stroke="#e2e8f0"/>')
        out.append(f'<line x1="{sx(g):.1f}" y1="{mt}" x2="{sx(g):.1f}" y2="{h - mb}" stroke="#e2e8f0"/>')
    pts = []
    for r in rows:
        px, py = sx(float(r["p_mean"])), sy(float(r["freq"]))
        pts.append((px, py))
        rad = 2.2 + min(4.0, math.sqrt(r["n"]) / 120.0)
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad:.1f}" fill="#2563eb" fill-opacity="0.75"/>')
    if len(pts) > 1:
        out.append(f'<polyline points="{_poly(pts)}" fill="none" stroke="#2563eb" stroke-width="1.2" stroke-opacity="0.6"/>')
    for g in (0, 0.5, 1):
        out.append(f'<text x="{sx(g):.0f}" y="{h - 12}" font-size="10" fill="#64748b" text-anchor="middle">{int(g * 100)}%</text>')
        out.append(f'<text x="{ml - 5}" y="{sy(g) + 3:.0f}" font-size="10" fill="#64748b" text-anchor="end">{int(g * 100)}%</text>')
    out.append(f'<text x="{w / 2}" y="{h - 1}" font-size="10" fill="#64748b" text-anchor="middle">预测上涨概率</text>')
    out.append('</svg>')
    return "".join(out)


def bars_svg(items: list[dict], w: int = 760, row_h: int = 21) -> str:
    if not items:
        return ""
    h = row_h * len(items) + 10
    maxv = max(i["gain"] for i in items) or 1.0
    colors = {"趋势动量": "#2563eb", "价格位置": "#0ea5e9", "波动风险": "#7c3aed", "量能资金": "#0d9488",
              "形态微观": "#d97706", "相对强弱": "#db2777", "市场环境": "#475569"}
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">']
    for k, it in enumerate(items):
        y = 4 + k * row_h
        bw = (w - 250) * it["gain"] / maxv
        c = colors.get(it["group"], "#64748b")
        out.append(f'<text x="150" y="{y + 13}" font-size="11" fill="#334155" text-anchor="end">{E(it["zh"])}</text>')
        out.append(f'<rect x="156" y="{y + 2}" width="{bw:.1f}" height="13" rx="2" fill="{c}" fill-opacity="0.85"/>')
        out.append(f'<text x="{156 + bw + 4:.1f}" y="{y + 13}" font-size="10" fill="#64748b">{it["gain"] * 100:.1f}%</text>')
    out.append('</svg>')
    return "".join(out)


def _band_bar(q10: float, q50: float, q90: float, lo: float = -30, hi: float = 30) -> str:
    """一条横向区间条（单位 %）。"""
    def x(v: float) -> float:
        v = min(max(v, lo), hi)
        return (v - lo) / (hi - lo) * 100
    a, m, b = x(q10), x(q50), x(q90)
    z = x(0)
    return (f'<div class="bb"><div class="bb-zero" style="left:{z:.1f}%"></div>'
            f'<div class="bb-band" style="left:{a:.1f}%;width:{max(b - a, 1.0):.1f}%"></div>'
            f'<div class="bb-med" style="left:{m:.1f}%"></div></div>')


# ---------------------------------------------------------------------------
# 报告主体
# ---------------------------------------------------------------------------

CSS = """
*{box-sizing:border-box} body{margin:0;background:#f1f5f9;color:#0f172a;font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",system-ui,sans-serif;font-size:14px;line-height:1.55}
.wrap{max-width:1180px;margin:0 auto;padding:22px 18px 60px}
header{background:linear-gradient(120deg,#0f172a,#1e3a8a);color:#fff;border-radius:14px;padding:22px 26px;margin-bottom:18px}
header h1{margin:0 0 4px;font-size:24px;letter-spacing:.5px}
header .sub{opacity:.82;font-size:13px}
.badge{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;font-weight:600;margin-left:8px}
.b-attack{background:#fee2e2;color:#b91c1c}.b-neutral{background:#e0f2fe;color:#0369a1}.b-defend{background:#dcfce7;color:#166534}
section{background:#fff;border-radius:12px;padding:18px 20px;margin-bottom:16px;box-shadow:0 1px 2px rgba(15,23,42,.06)}
h2{margin:0 0 12px;font-size:17px;border-left:4px solid #2563eb;padding-left:9px}
h3{margin:14px 0 6px;font-size:14px;color:#334155}
.muted{color:#64748b;font-size:12px}
.grid{display:grid;gap:12px}
.g4{grid-template-columns:repeat(4,1fr)}.g3{grid-template-columns:repeat(3,1fr)}.g2{grid-template-columns:repeat(2,1fr)}
@media(max-width:860px){.g4,.g3,.g2{grid-template-columns:repeat(2,1fr)}}
.kpi{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:10px 12px}
.kpi .k{font-size:12px;color:#64748b}.kpi .v{font-size:20px;font-weight:700;margin-top:2px}
.up{color:#dc2626}.down{color:#059669}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(268px,1fr));gap:12px}
.card{border:1px solid #e2e8f0;border-radius:12px;padding:11px 12px;background:#fff}
.card .hd{display:flex;justify-content:space-between;align-items:baseline}
.card .nm{font-weight:700;font-size:15px}.card .cd{color:#64748b;font-size:12px;margin-left:5px}
.card .rk{background:#1e3a8a;color:#fff;border-radius:6px;padding:0 6px;font-size:11px;margin-right:5px}
.card .big{font-size:22px;font-weight:800}
.row{display:flex;justify-content:space-between;font-size:12px;color:#334155;margin-top:3px}
.tag{display:inline-block;background:#eff6ff;color:#1d4ed8;border-radius:5px;padding:0 6px;font-size:11px;margin-right:4px}
.drv{font-size:11px;color:#64748b;margin-top:6px;border-top:1px dashed #e2e8f0;padding-top:5px}
.bb{position:relative;height:10px;background:#f1f5f9;border-radius:5px;margin:6px 0 2px}
.bb-zero{position:absolute;top:-2px;width:1px;height:14px;background:#94a3b8}
.bb-band{position:absolute;top:2px;height:6px;background:#93c5fd;border-radius:3px}
.bb-med{position:absolute;top:0;width:2px;height:10px;background:#dc2626}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:6px 7px;border-bottom:1px solid #e2e8f0;text-align:right;white-space:nowrap}
th{background:#f8fafc;color:#475569;font-weight:600;position:sticky;top:0}
td.l,th.l{text-align:left}
tr:hover td{background:#f8fafc}
.scroll{overflow-x:auto}
.note{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:9px 12px;font-size:12px;color:#78350f}
.two{display:grid;grid-template-columns:1.1fr 1fr;gap:16px}
@media(max-width:860px){.two{grid-template-columns:1fr}}
footer{color:#64748b;font-size:12px;text-align:center;margin-top:18px}
"""


def _load_test_preds(models_dir: Path) -> dict:
    """拼接所有已评估折的测试段预测（用于汇总指标/校准/净值曲线）。"""
    parts = []
    fold_summaries = []
    for fold in SETTINGS.folds:
        if not fold.get("test"):
            continue
        d = models_dir / fold["name"]
        if (d / "test_preds.npz").exists() and (d / "summary.json").exists():
            z = np.load(d / "test_preds.npz")
            parts.append({k: z[k] for k in z.files})
            fold_summaries.append(json.loads((d / "summary.json").read_text(encoding="utf-8")))
    return {"parts": parts, "summaries": fold_summaries}


def generate_report(forecast: dict, settings: Settings | None = None, out_path: Path | None = None) -> Path:
    settings = settings or SETTINGS
    paths = settings.paths
    df = forecast["df"]
    top = forecast["top"]
    mkt = forecast["market"]
    fan = forecast["fan"]
    imp = forecast["importance"]
    tp = _load_test_preds(paths.models)
    parts = tp["parts"]
    sums = tp["summaries"]

    # ---------- 汇总指标 ----------
    pooled = {}
    if parts:
        t_all = np.concatenate([p["t_pos"] for p in parts])
        score = np.concatenate([p["score"] for p in parts])
        ex = np.concatenate([p["y_ex10"] for p in parts])
        fwd = np.concatenate([p["y_fwd10"] for p in parts])
        p_abs = np.concatenate([p["p_up_abs"] for p in parts])
        p_ex = np.concatenate([p["p_ex_up"] for p in parts])
        y_dir_ex = np.concatenate([p["y_dir_ex"] for p in parts])
        q_abs = np.concatenate([p["q_abs"] for p in parts])
        q_ex = np.concatenate([p["ex_q"] for p in parts])
        q_gbdt = np.concatenate([p["ex_q_gbdt_raw"] for p in parts])
        pooled = {
            "ic": ic_summary(score, ex, t_all),
            "decile": decile_spread(score, ex, t_all),
            "dir_acc": direction_accuracy(p_abs, fwd),
            "brier": brier(p_abs, (fwd > 0).astype(float)),
            "auc_ex": float(np.mean([s["alpha"]["auc"] for s in sums])),
            "auc_abs": float(np.mean([s["abs"]["auc"] for s in sums])),
            "cov80_abs": float(np.mean((fwd >= q_abs[:, 0]) & (fwd <= q_abs[:, 4]))),
            "cov50_abs": float(np.mean((fwd >= q_abs[:, 1]) & (fwd <= q_abs[:, 3]))),
            "cov80_ex_cal": float(np.mean((ex >= q_ex[:, 0]) & (ex <= q_ex[:, 4]))),
            "cov80_ex_raw": float(np.mean((ex >= q_gbdt[:, 0]) & (ex <= q_gbdt[:, 4]))),
            "cov50_ex_cal": float(np.mean((ex >= q_ex[:, 1]) & (ex <= q_ex[:, 3]))),
            "rel_abs": reliability_table(p_abs, (fwd > 0).astype(float), 10),
            "n_rows": int(len(t_all)),
            "n_days": int(len(np.unique(t_all))),
        }

    # ---------- 卡片 ----------
    cards_html = []
    for _, r in top.head(12).iterrows():
        fd = fan.get(r["code"])
        svg = fan_svg(fd, float(r["close"])) if fd else ""
        up_cls = "up" if r["exp_ret_pct"] >= 0 else "down"
        cards_html.append(f"""
        <div class="card">
          <div class="hd"><div><span class="rk">#{int(r['rank'])}</span><span class="nm">{E(r['name'])}</span><span class="cd">{E(r['code'])}</span></div>
          <div class="muted">收盘 {r['close']:.2f} · 20日均额 {r['amt20_yi']:.2f}亿</div></div>
          {svg}
          <div class="row"><span>综合得分 <b>{r['score']:.0f}</b></span><span class="big {'up' if r['p_up']>=50 else 'down'}">{r['p_up']:.0f}%<span class="muted" style="font-size:11px"> 上涨</span></span></div>
          <div class="row"><span>10日预期 <b class="{up_cls}">{r['exp_ret_pct']:+.1f}%</b></span><span>80%区间 <b>{r['q10_pct']:+.1f}% ~ {r['q90_pct']:+.1f}%</b></span></div>
          {_band_bar(r['q10_pct'], r['q50_pct'], r['q90_pct'], -25, 25)}
          <div class="row"><span><span class="tag">{E(r['trend'])}</span><span class="tag">{E(r['path_tag'])}</span></span><span>回撤预算 {r['mdd_q50_pct']:.1f}%~{r['mdd_q90_pct']:.1f}%</span></div>
          <div class="drv">SHAP: {E(r['drivers'])}</div>
        </div>""")

    # ---------- Top 30 表 ----------
    tr_html = []
    for _, r in top.head(30).iterrows():
        tr_html.append(
            f"<tr><td>{int(r['rank'])}</td><td class='l'>{E(r['name'])}</td><td class='l muted'>{E(r['code'])}</td>"
            f"<td>{r['close']:.2f}</td><td>{r['amt20_yi']:.2f}</td><td><b>{r['score']:.0f}</b></td><td>{r['p_up']:.1f}%</td>"
            f"<td class='{'up' if r['exp_ret_pct']>=0 else 'down'}'>{r['exp_ret_pct']:+.2f}%</td>"
            f"<td>{r['q10_pct']:+.1f}%</td><td>{r['q50_pct']:+.1f}%</td><td>{r['q90_pct']:+.1f}%</td>"
            f"<td>{E(r['shape'])}</td><td>{r['mdd_q90_pct']:.1f}%</td>"
            f"<td class='l muted' style='max-width:260px;white-space:normal'>{E(r['drivers'])}</td></tr>")

    # ---------- 折表 ----------
    fold_tr = []
    for s in sums:
        a, ab, mk, bt = s["alpha"], s["abs"], s["market"], s["backtest30"]
        fold_tr.append(
            f"<tr><td>{E(s['name'])}</td><td>{a['ic']['n_days']}</td>"
            f"<td><b>{a['ic']['rank_ic']:.4f}</b></td><td>{a['ic']['icir']:.2f}</td><td>{a['ic']['ic_pos_ratio']*100:.0f}%</td>"
            f"<td>{a['auc']:.3f}</td><td>{ab['dir_acc']*100:.1f}%</td><td>{ab['auc']:.3f}</td>"
            f"<td>{a['band_raw']['cov_80']*100:.1f}%</td><td><b>{a['band_cal']['cov_80']*100:.1f}%</b></td>"
            f"<td>{ab['band']['cov_80']*100:.1f}%</td><td>{ab['brier']:.3f}</td>"
            f"<td>{mk.get('dir_acc', float('nan'))*100:.1f}%</td>"
            f"<td class='{'up' if bt.get('annual_return',0)>=0 else 'down'}'>{bt.get('annual_return',0)*100:.1f}%</td>"
            f"<td>{bt.get('bench_ew_annual',0)*100:.1f}%</td>"
            f"<td class='{'up' if bt.get('excess_annual',0)>=0 else 'down'}'>{bt.get('excess_annual',0)*100:.1f}%</td>"
            f"<td>{bt.get('max_drawdown',0)*100:.1f}%</td><td>{bt.get('information_ratio', float('nan')):.2f}</td></tr>")
    if pooled:
        ic, dec = pooled["ic"], pooled["decile"]
        bt_all = sums
        tot_ret = float(np.mean([s["backtest30"].get("annual_return", 0) for s in bt_all]))
        tot_ew = float(np.mean([s["backtest30"].get("bench_ew_annual", 0) for s in bt_all]))
        fold_tr.append(
            f"<tr style='background:#f0f9ff;font-weight:700'><td>汇总(样本外)</td><td>{pooled['n_days']}</td>"
            f"<td>{ic['rank_ic']:.4f}</td><td>{ic['icir']:.2f}</td><td>{ic['ic_pos_ratio']*100:.0f}%</td>"
            f"<td>{pooled['auc_ex']:.3f}</td><td>{pooled['dir_acc']*100:.1f}%</td><td>{pooled['auc_abs']:.3f}</td>"
            f"<td>{pooled['cov80_ex_raw']*100:.1f}%</td><td>{pooled['cov80_ex_cal']*100:.1f}%</td>"
            f"<td>{pooled['cov80_abs']*100:.1f}%</td><td>{pooled['brier']:.3f}</td><td>—</td>"
            f"<td>{tot_ret*100:.1f}%</td><td>{tot_ew*100:.1f}%</td><td>{(tot_ret-tot_ew)*100:.1f}%</td><td>—</td><td>—</td></tr>")

    # ---------- 回测净值（跨折拼接） ----------
    eq_s, eq_ew, eq_csi = [1.0], [1.0], [1.0]
    for s in sums:
        bt = s["backtest30"]
        for key, arr in (("equity", eq_s), ("bench_ew", eq_ew), ("bench_csi", eq_csi)):
            vals = bt.get(key) or []
            if vals:
                base = arr[-1]
                arr.extend([base * v for v in vals])
    eq_svg = line_svg([
        {"y": eq_s, "color": "#dc2626", "name": "CHS Top30"},
        {"y": eq_ew, "color": "#64748b", "name": "全市场等权"},
        {"y": eq_csi, "color": "#2563eb", "name": "沪深300"},
    ])

    # ---------- 校准 ----------
    rel_svg = reliability_svg(pooled.get("rel_abs", [])) if pooled else ""
    cov_rows = ""
    if sums:
        for s in sums:
            a, ab = s["alpha"], s["abs"]
            cov_rows += (
                f"<tr><td>{E(s['name'])}</td>"
                f"<td>{a['band_raw']['cov_50']*100:.1f}% / {a['band_raw']['cov_80']*100:.1f}%</td>"
                f"<td>{a['band_cal']['cov_50']*100:.1f}% / {a['band_cal']['cov_80']*100:.1f}%</td>"
                f"<td>{ab['band']['cov_50']*100:.1f}% / {ab['band']['cov_80']*100:.1f}%</td>"
                f"<td>{a['band_raw']['pinball_mean']:.4f} → {a['band_cal']['pinball_mean']:.4f}</td></tr>")

    # ---------- 市场温度计 KPI ----------
    idx_kpi = ""
    for nm, info in mkt.get("indices", {}).items():
        cls = "up" if info["ret_1d"] >= 0 else "down"
        idx_kpi += (f"<div class='kpi'><div class='k'>{E(nm)} <span class='muted'>{info['code']}</span></div>"
                    f"<div class='v'>{info['close']:.2f}</div>"
                    f"<div class='muted'>日 <span class='{cls}'>{info['ret_1d']:+.2f}%</span> · 20日 {info['ret_20d']:+.2f}%</div></div>")
    regime_cls = {"进攻": "b-attack", "防守": "b-defend"}.get(mkt["regime"], "b-neutral")

    w = forecast["summary"]["weights"]
    dt = forecast["date"]
    n_up = int((df["p_up"] >= 50).sum())
    med_ret = float(df["exp_ret_pct"].median())

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CHS · 10日走势预测 · {dt}</title><style>{CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>CHS · A股 10 日走势预测<span class="badge {regime_cls}">市场制度：{E(mkt['regime'])}</span></h1>
  <div class="sub">Cross-sectional Horizon System · 数据截至 {dt} 收盘 · 特征 67 个 · 模型 GBDT×12 + CHSNet + 市场β层 · 集成权重 GBDT {w['gbdt']*100:.0f}% / CHSNet {w['chsnet']*100:.0f}%</div>
</header>

<section>
  <h2>一、市场温度计（β 层）</h2>
  <div class="grid g4">{idx_kpi}</div>
  <div class="grid g4" style="margin-top:12px">
    <div class="kpi"><div class="k">等权全市场 10 日上涨概率</div><div class="v">{mkt['p_up_10d']:.0f}%</div><div class="muted">分位分布隐含 {mkt.get('p_up_quant', mkt['p_up_10d']):.0f}% · 分类器 {mkt.get('p_up_cls', mkt['p_up_10d']):.0f}% · 中位 {mkt['q50_pct']:+.2f}% · 80%区间 {mkt['q10_pct']:+.1f}% ~ {mkt['q90_pct']:+.1f}%</div></div>
    <div class="kpi"><div class="k">市场宽度（站上20日线占比）</div><div class="v">{mkt['breadth_ma20']:.0f}%</div><div class="muted">5日上涨占比 {mkt['breadth_ret5']:.0f}% · 涨跌停比 {mkt['limit_up_ratio']:.1f}% / {mkt['limit_down_ratio']:.1f}%</div></div>
    <div class="kpi"><div class="k">市场波动（20日年化）</div><div class="v">{mkt['mkt_vol_20']:.0f}%</div><div class="muted">截面离散度 {mkt['disp_ret5']:.1f}% · 成交额比 {mkt['mkt_amt_ratio']:+.2f}</div></div>
    <div class="kpi"><div class="k">今日可交易池 / 预测上涨家数</div><div class="v">{len(df):,} / {n_up:,}</div><div class="muted">预期中位 {med_ret:+.2f}% · 上涨概率≥50% 占比 {n_up/len(df)*100:.0f}%</div></div>
  </div>
  <p class="muted" style="margin:10px 0 0">口径：β 层预测对象是「当日可交易股票池等权组合」未来 10 个交易日的收益；上涨概率 = 分位分布隐含概率与分类器校准概率的均值；制度判定：≥55% 进攻、≤45% 防守、其余中性。本系统只做研究输出，不构成投资建议。</p>
</section>

<section>
  <h2>二、今日焦点 Top 12（按综合得分排序）</h2>
  <div class="cards">{''.join(cards_html)}</div>
  <p class="muted" style="margin-top:10px">读图：灰色=近30日真实收盘；红虚线=预测中位路径；深蓝带=50%区间；浅蓝带=80%区间（已做共形校准）。卡片中「10日预期 / 80%区间 / 回撤预算」均为绝对收益口径（β+α 合成）。</p>
</section>

<section>
  <h2>三、Top 30 明细（全量见 outputs/predictions_{forecast['date_tag']}.csv）</h2>
  <div class="scroll"><table>
    <thead><tr><th>#</th><th class="l">名称</th><th class="l">代码</th><th>收盘</th><th>20日均额(亿)</th><th>得分</th><th>P(涨)</th><th>预期</th><th>Q10</th><th>Q50</th><th>Q90</th><th class="l">形态</th><th>回撤90%</th><th class="l">主要驱动（SHAP）</th></tr></thead>
    <tbody>{''.join(tr_html)}</tbody>
  </table></div>
</section>

<section>
  <h2>四、样本外体检（滚动 3 折，每年 7 月重训）</h2>
  <div class="scroll"><table>
    <thead><tr><th>测试段</th><th>交易日</th><th>RankIC</th><th>ICIR</th><th>IC胜率</th><th>AUC_超额</th><th>绝对方向准确率</th><th>AUC_绝对</th><th>超额80%覆盖(校准前)</th><th>超额80%覆盖(校准后)</th><th>绝对80%覆盖</th><th>Brier</th><th>市场方向准确率</th><th>Top30年化</th><th>等权年化</th><th>超额年化</th><th>最大回撤</th><th>信息比率</th></tr></thead>
    <tbody>{''.join(fold_tr)}</tbody>
  </table></div>
  <div class="two" style="margin-top:14px">
    <div>
      <h3>绝对上涨概率校准（测试段汇总）</h3>
      {rel_svg}
      <p class="muted">点越贴近虚线越好。共形校准前后分位覆盖率对比：</p>
      <table><thead><tr><th>测试段</th><th>超额 50%/80%（原始）</th><th>超额 50%/80%（共形后）</th><th>绝对 50%/80%</th><th>分位损失 均值(原始→校准)</th></tr></thead>
      <tbody>{cov_rows}</tbody></table>
    </div>
    <div>
      <h3>测试段信号强度</h3>
      <div class="grid g2">
        <div class="kpi"><div class="k">RankIC（汇总）</div><div class="v">{pooled.get('ic', {}).get('rank_ic', float('nan')):.4f}</div><div class="muted">ICIR {pooled.get('ic', {}).get('icir', float('nan')):.2f} · IC 胜率 {pooled.get('ic', {}).get('ic_pos_ratio', float('nan'))*100:.0f}%</div></div>
        <div class="kpi"><div class="k">前十 vs 后十 超额差</div><div class="v">{pooled.get('decile', {}).get('long_short', float('nan'))*100:+.2f}%</div><div class="muted">每 10 日 · 多空组合（未扣成本）</div></div>
        <div class="kpi"><div class="k">绝对方向准确率</div><div class="v">{pooled.get('dir_acc', float('nan'))*100:.1f}%</div><div class="muted">样本外共 {pooled.get('n_rows', 0):,} 个股票-日 · {pooled.get('n_days', 0)} 个交易日</div></div>
        <div class="kpi"><div class="k">80% 区间实际覆盖</div><div class="v">{pooled.get('cov80_abs', float('nan'))*100:.1f}%</div><div class="muted">名义 80% · 超额校准后 {pooled.get('cov80_ex_cal', float('nan'))*100:.1f}%</div></div>
      </div>
      <p class="muted" style="margin-top:8px">说明：方向准确率是用「β+α 合成的绝对上涨概率」直接与真实涨跌比较；A股 10 日涨跌接近五五开，方向能力的价值主要体现在排序（RankIC）与区间校准上。</p>
    </div>
  </div>
</section>

<section>
  <h2>五、10 日调仓回测（Top30 等权，扣双边 0.30% 成本，涨停买不进/跌停顺延）</h2>
  {eq_svg}
  <p class="muted">样本外三段首尾相接：2024H2 → 2025H2 → 2026H2；每折独立训练/校准后才进入测试。回测净值仅用于检验信号，不代表未来收益；等权基准未扣成本。</p>
</section>

<section>
  <h2>六、模型看得最重的个股因子（ex_q50 增益重要性 Top {len(imp)}）</h2>
  {bars_svg(imp)}
  <p class="muted">已剔除 10 个全市场共用的「市场环境」特征（它们合计贡献增益 {forecast.get('mkt_gain_share', 0.0)*100:.0f}%，主要承担制度开关/交互作用，不区分个股）。颜色=特征组：<span class="tag">趋势动量</span><span class="tag">价格位置</span><span class="tag">波动风险</span><span class="tag">量能资金</span><span class="tag">形态微观</span><span class="tag">相对强弱</span>。每个预测卡片的 SHAP 值来自 ex_reg 模型对该股票特征贡献的精确 TreeSHAP 分解。</p>
</section>

<footer>
  CHS — Cross-sectional Horizon System（自研开源项目）· 仅用于量化研究与技术交流，不构成任何投资建议。<br>
  行情数据由使用者自行提供（日线，截至 {dt}），回测忽略冲击成本与容量约束；历史表现不代表未来。
</footer>
</div></body></html>"""

    out_path = out_path or (paths.reports / f"CHS_日报_{forecast['date_tag']}.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
