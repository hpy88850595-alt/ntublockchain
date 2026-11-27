#!/usr/bin/env bash
# 模型更新后一键运行：融合/后处理/分组加权/方案 B → 测试期打分与归因（事后评估）
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -W ignore btc_model/fresh_blend.py > /dev/null
python3 -W ignore btc_model/postproc.py > /dev/null
python3 -W ignore btc_model/segment_weight.py > /dev/null
if [ "$(ls outputs/fresh_win 2>/dev/null | wc -l)" -eq 25 ]; then python3 -W ignore btc_model/planb.py > /dev/null; fi
python3 -W ignore btc_model/score_test.py > /dev/null
python3 -W ignore btc_model/analyze_test.py
