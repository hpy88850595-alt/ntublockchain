"""事后评估：用 test.csv 计算真实目标，对所有提交分别计算公榜(前半)/私榜(后半)/全期 Pearson。
仅用于评估，不能用于选择方案（否则等于拟合测试标签）。"""
import glob
import numpy as np, pandas as pd

te = pd.read_csv("test.csv", parse_dates=["Timestamp"])
te["y"] = np.log(te.Close.shift(-1) / te.Close)  # 与训练集 Target 定义一致；最后一行无目标
h = len(te) // 2
corr = lambda x: np.corrcoef(x.p, x.y)[0, 1]
trim = lambda x: x[x.y.abs() < x.y.abs().quantile(.99)]
rows = []
for f in sorted(glob.glob("submissions/submission_*.csv")):
    s = pd.read_csv(f, parse_dates=["Timestamp"])
    assert (s.Timestamp.values == te.Timestamp.values).all(), f
    d = te.assign(p=s.Prediction.values)
    a, b, full = d.iloc[:h].dropna(subset=["y"]), d.iloc[h:].dropna(subset=["y"]), d.dropna(subset=["y"])
    rows.append(dict(file=f.split("submission_")[1][:-4], public=corr(a), private=corr(b), full=corr(full),
                     pub_ex1=corr(trim(a)), priv_ex1=corr(trim(b))))
r = pd.DataFrame(rows).sort_values("private", ascending=False)
r.to_csv("results/test_period_scores.csv", index=False)
L = ["# 测试期本地评分（公榜=前半 10-16→10-31，私榜=后半 10-31→11-15）", "",
     "目标 = log(Close[T+1]/Close[T])，由 test.csv 计算（与训练集 Target 定义逐行一致）。最后一行无下一根 K 线，不计分。",
     "**仅用于事后评估**：所有方案的选择都在看到这些分数之前、只用训练期数据完成。", "",
     "| 文件 | 公榜(前半) | 私榜(后半) | 全期 | 公榜 去top1%\\|y\\| | 私榜 去top1%\\|y\\| |", "|---|---|---|---|---|---|"]
L += [f"| {x.file} | {x.public:+.4f} | {x.private:+.4f} | {x.full:+.4f} | {x.pub_ex1:+.4f} | {x.priv_ex1:+.4f} |" for x in r.itertuples()]
open("results/test_period_scores.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
