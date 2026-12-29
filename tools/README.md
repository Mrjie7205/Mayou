# tools/

> 辅助工具脚本，独立于主程序。

## 当前实时工具

| 工具 | 用途 |
|---|---|---|
| `run_validation_bridge.py` | 最新目标帧识别、账本和策略桥接 |
| `run_validation_panel.py` | 启动只读桥接与 Mayou 前端 |
| `check_live_pipeline.py` | 检查视频、来源、账本、策略和前端版本 |
| `analyze_validation_history.py` | 回放窗口与策略审计 |
| `replay_perception.py` | 离线重跑识别 |
| `validate_claim_replay.py` | 吃碰样本回归 |
| `region_picker.py` | 生成或核对区域配置 |
| `template_annotator.py` | 标注模板样本 |

ADB 长连接采集、房间流程和测试控制脚本见 `tools/adb/`。正式策略只允许
`production_single_view` 目标输入；四视角脚本输出仅用于开发审计。

## 设计原则

- 每个工具一个 Python 文件，能 `python tools/xxx.py` 直接跑
- 工具的 UI 简陋，但**必须易用**（不能让 Max 调参时还要写代码）
- 工具的输出（配置、模板、报告）**必须能被主程序消费**

## 调试帧目录

`tools/debug_frames/YYYYMMDD/` 由主程序在调试模式下写入，工具可读取。

不进 Git，`.gitignore` 已排除。
