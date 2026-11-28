"""
事后评分（只读，不参与任何选择）
================================

test.csv 含有测试期的 OHLCV，因此测试期前 2,880 行的真实 Target 可以由
Close 推出（最后一行缺少 Close[T+1]）。本脚本**只在所有设计确定、submission
生成之后**运行，用来估计公榜（前 15 天）/ 私榜（后 15 天）的分数，结果不会
反馈到 Module 1–5 的任何参数中。

用法::

    python -m gemini_idea.posthoc
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gemini_idea.config import REPORT_DIR, ROOT, TEST_CSV
from gemini_idea.cv import pearson


def main():
    te = pd.read_csv(TEST_CSV, parse_dates=["Timestamp"])
    y = np.log(te["Close"].shift(-1) / te["Close"]).to_numpy()   # 事后标签：只用于打分
    half = len(te) // 2
    rows = []
    for name, path in [("gemini_idea", ROOT / "submissions" / "gemini" / "submission.csv"),
                       ("segment_A（main 分支原方案）", ROOT / "submissions" / "submission_segment_A.csv"),
                       ("sample_submission", ROOT / "sample_submission.csv")]:
        if not path.exists():
            continue
        p = pd.read_csv(path)["Prediction"].to_numpy()
        rows.append(dict(submission=name, public_first_half=pearson(y[:half], p[:half]),
                         private_second_half=pearson(y[half:], p[half:]), full=pearson(y, p)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    (REPORT_DIR / "posthoc_test.md").write_text(
        "# 事后测试期评分（不参与任何选择）\n\n" + df.to_markdown(index=False, floatfmt="+.4f") + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
