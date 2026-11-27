"""汇总所有模型结果并输出 Markdown 表格。"""
import glob, json
rows = [json.load(open(f)) for f in sorted(glob.glob("outputs/result_*.json"))]
print("| 模型 | 因子数 | CV Pearson | CV std | 正折数 | mean−std | Holdout | Holdout 去 top1% |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['n_features']} | {r['cv_mean']:+.4f} | {r['cv_std']:.4f} | {r['cv_pos']}/8 | "
          f"{r['cv_mean_minus_std']:+.4f} | {r['holdout']:+.4f} | {r['holdout_ex_top1pct']:+.4f} |")
