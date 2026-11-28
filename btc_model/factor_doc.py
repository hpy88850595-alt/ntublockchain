"""生成 docs/segment_A_模型与因子说明.md：模型、流水线与全部 156 个因子的定义（因子表由代码生成，避免与实现不一致）。"""
import os, re, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btc_model.fresh_cv import load, feature_sets

BAR = {1: "15 分钟", 2: "30 分钟", 4: "1 小时", 6: "1.5 小时", 8: "2 小时", 9: "", 12: "3 小时", 14: "", 16: "4 小时",
       20: "", 26: "", 32: "8 小时", 48: "12 小时", 96: "1 天", 192: "2 天", 672: "7 天"}


def span(w):
    w = int(w)
    return f"{w} 根（{BAR[w]}）" if BAR.get(w) else f"{w} 根"


def describe(c):
    m = re.fullmatch
    if x := m(r"ret_lag(\d+)", c):
        k = int(x[1]); return "当前 K 线的对数收益 log(C_t/C_{t-1})" if k == 0 else f"{k} 根之前那根 K 线的对数收益"
    if x := m(r"ret_(\d+)", c):
        return f"过去 {span(x[1])} 的累计对数收益 log(C_t/C_{{t-w}})"
    if x := m(r"vol_(\d+)", c):
        return f"过去 {span(x[1])} 的 15 分钟收益标准差（已实现波动率）"
    if x := m(r"zret_(\d+)", c):
        return f"过去 {span(x[1])} 累计收益 ÷ (波动率 × √w)，即波动率标准化的趋势强度"
    if x := m(r"volratio_(\d+)_(\d+)", c):
        return f"短期/长期波动率之比：vol_{x[1]} ÷ vol_{x[2]}"
    if x := m(r"park_(\d+)", c):
        return f"Parkinson 波动率（基于 log(High/Low)²），窗口 {span(x[1])}"
    fixed = {
        "hl_range": "当根 K 线振幅 log(High/Low)",
        "body": "当根实体 log(Close/Open)，正 = 阳线",
        "upper_shadow": "上影线 log(High / max(Open, Close))",
        "lower_shadow": "下影线 log(min(Open, Close) / Low)",
        "close_pos": "收盘价在当根高低区间中的位置 (C−L)/(H−L) − 0.5，范围 [−0.5, 0.5]",
        "logvol": "当根成交量 log(1+Volume)",
        "volume_ratio_96": "当根成交量 ÷ 过去 1 天平均成交量",
        "signed_logvol": "带方向的成交量：sign(收益) × log(1+Volume)",
        "dollarvol_z96": "成交额 log(1+Volume×Close) 相对过去 1 天的 z 分数",
        "skew_96": "过去 1 天收益的偏度",
        "kurt_96": "过去 1 天收益的峰度",
        "hour_sin": "一天中时刻的正弦编码（UTC）", "hour_cos": "一天中时刻的余弦编码（UTC）",
        "dow_sin": "星期几（含小时）的正弦编码", "dow_cos": "星期几（含小时）的余弦编码",
        "minute": "当前 K 线在小时内是第几个 15 分钟（minute/15 = 0, 1, 2, 3）",
        "zero_vol_96": "过去 1 天成交量为 0 的 K 线数（近年恒为 0）",
        "abs_ret": "当根收益的绝对值",
        "ret_over_vol96": "当根收益 ÷ 过去 1 天波动率",
        "ret_x_range": "sign(收益) × 当根振幅",
        "macd": "MACD：EMA12 − EMA26（对数价格）",
        "macd_hist": "MACD 柱：MACD − MACD 的 9 期 EMA",
        "amihud_96": "Amihud 非流动性：过去 1 天 |收益|/成交额 的均值（取 log）",
        "ema_8_32": "EMA8 − EMA32（对数价格），短期趋势",
        "ema_32_192": "EMA32 − EMA192，中期趋势",
        "ema_96_672": "EMA96 − EMA672，长期趋势",
        "hmm_p0": "HMM 处于低波动状态的滤波概率", "hmm_p1": "HMM 处于中波动状态的滤波概率",
        "hmm_p2": "HMM 处于高波动状态的滤波概率", "hmm_state_exp": "HMM 期望状态 = Σ k·p_k（0 低 → 2 高）",
    }
    if c in fixed:
        return fixed[c]
    if x := m(r"(hl_range|close_pos)_lag(\d+)", c):
        return f"{x[2]} 根之前的 {x[1]}"
    if x := m(r"volz_(\d+)", c):
        return f"log 成交量相对过去 {span(x[1])} 的 z 分数"
    if x := m(r"dev_sma_(\d+)", c):
        return f"对数价格相对过去 {span(x[1])} 简单均线的偏离"
    if x := m(r"rsi_(\d+)", c):
        return f"RSI（{x[1]} 期，Wilder 平滑），中心化到 [−0.5, 0.5]"
    if x := m(r"boll_z_(\d+)", c):
        return f"布林带 z 分数：(Close − {x[1]} 期均值) ÷ {x[1]} 期标准差"
    if x := m(r"dist_(max|min)_(\d+)", c):
        return f"收盘价距过去 {span(x[2])}{'最高价' if x[1] == 'max' else '最低价'}的对数距离"
    if x := m(r"range_pos_(\d+)", c):
        return f"收盘价在过去 {span(x[1])} 高低区间中的位置 − 0.5"
    if x := m(r"autocorr_(\d+)", c):
        return f"过去 {span(x[1])} 收益的一阶自相关"
    if x := m(r"(1h|4h|1d)_(.+)", c):
        tf, k = x[1], x[2]
        name = {"1h": "1 小时", "4h": "4 小时", "1d": "1 天"}[tf]
        d = {"ret_l1": f"上一根已完成 {name} K 线的对数收益", "ret_l2": f"上上根已完成 {name} K 线的收益",
             "ret_l3": f"再往前一根已完成 {name} K 线的收益", "vol20": f"已完成 {name} K 线收益的 20 期标准差",
             "rsi14": f"{name} 周期 RSI(14)", "dev_ema20": f"{name} 收盘相对其 20 期 EMA 的偏离",
             "range": f"上一根已完成 {name} K 线的振幅 log(H/L)", "volz20": f"{name} 成交量相对 20 期的 z 分数",
             "partial_ret": f"当前未完成的 {name} K 线从开盘到现在的收益"}
        return d[k]
    if x := m(r"vn_ret_(\d+)", c):
        return f"过去 {span(x[1])} 累计收益 ÷ (σ × √w)"
    if x := m(r"vn_dev_sma_(\d+)", c):
        return f"对数价格相对 {span(x[1])} 均线的偏离 ÷ (σ × √w)"
    if x := m(r"vn_ema_(\d+)_(\d+)", c):
        return f"(EMA{x[1]} − EMA{x[2]}) ÷ σ"
    if x := m(r"es_(.+)_(\d+)", c):
        src, hl = x[1], x[2]
        norm = "（先除以 σ）" if src in ("ret_lag0", "body", "hl_range", "ret_x_range") else ""
        return f"{src}{norm} 的指数平滑，EWM 半衰期 {span(hl)}"
    raise KeyError(c)


def family(c):
    if c.startswith("hmm_"): return "HMM 状态"
    if c.startswith(("1h_", "4h_", "1d_")): return "多周期 MTF"
    if c.startswith("es_"): return "指数平滑 ES"
    if c.startswith("vn_"): return "波动率归一 VN"
    return "基础因子"


def main():
    d = load()
    cols = [c for c in d.columns if c not in {"Timestamp", "Target", "is_test", "sigma"}]
    sets = feature_sets(cols)
    use = {"lgb_esvn": set(sets["base_esvn"]), "cat_full": set(sets["full"]), "cat_esvn": set(sets["all"])}
    gain = pd.read_csv("results/feature_importance.csv", index_col=0)
    perm = pd.read_csv("results/perm_importance.csv", index_col=0)
    head = open(os.path.join(os.path.dirname(__file__), "factor_doc_header.md")).read()
    L = [head, "", "## 附录：全部 156 个因子", "",
         "列说明：**使用模型** L = lgb_esvn，F = cat_full，E = cat_esvn；**增益排名** = 三模型训练时的分裂增益综合排名（1 最重要）；"
         "**置换** = 24 个验证折上打乱该因子后最终 Pearson 的下降 ×100（括号内为 t 值，|t| > 2 视为显著）。", ""]
    for fam in ["基础因子", "多周期 MTF", "HMM 状态", "指数平滑 ES", "波动率归一 VN"]:
        fc = [c for c in cols if family(c) == fam]
        L += [f"### {fam}（{len(fc)} 个）", "", "| 因子 | 含义 | 使用模型 | 增益排名 | 置换 ×100 (t) |", "|---|---|---|---|---|"]
        for c in fc:
            u = "".join(k for k, m in zip("LFE", ["lgb_esvn", "cat_full", "cat_esvn"]) if c in use[m])
            L.append(f"| `{c}` | {describe(c).replace('|', chr(92) + '|')} | {u} | {int(gain.loc[c, '排名'])} | "
                     f"{perm.loc[c, 'mean']:+.3f} ({perm.loc[c, 't']:+.1f}) |")
        L.append("")
    os.makedirs("docs", exist_ok=True)
    open("docs/segment_A_模型与因子说明.md", "w").write("\n".join(L))
    print("written", len(cols), "factors")


if __name__ == "__main__":
    main()
