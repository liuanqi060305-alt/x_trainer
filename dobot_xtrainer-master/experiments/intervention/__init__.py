"""人工接管与安全交还子系统。

在现有 VLA 推理链路（experiments/client_xtrainer_dual.py）之外，独立实现
"VLA 正常控制 — 人类临时接管 — 安全交还 VLA" 的控制权切换。纯 VLA 模式脚本
不受影响。详见 docs 与 /home/iml/.claude/plans/cuddly-munching-eagle.md。
"""
