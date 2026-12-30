# Mayou

株洲碰胡云手机辅助工具 · 个人项目 · 仅用于欢乐豆纯娱乐房间

## 这是什么

Mayou 通过 ADB 读取一台红手指云手机的画面，识别株洲碰胡牌桌、记牌并计算出牌建议。面板提供观察、逐步确认和自动三种模式。

**换电脑请先读 [Windows 换机与实测交接](docs/14-windows-handoff.md)**。里面有环境安装、端口核验、离线验证、最近两局的异常记录和接续测试步骤。旧电脑上的会话目录与设备连接不会随 Git 迁移。

双击 [单账号启动入口](tools/adb/start_single.bat)，选择云手机并输入本次本地端口。启动后默认观察，新的会话使用独立目录。具体操作和异常处理见 [单账号指南](tools/adb/README.md)。

## 文档入口

| 文档 | 用途 | 何时读 |
|---|---|---|
| [PRD.md](PRD.md) | 项目定位、范围、里程碑 | 开工前 / 评估改动是否越界 |
| [ROADMAP.md](ROADMAP.md) | Sprint 拆分与当前进度 | 每次开工对一下进度 |
| [CLAUDE.md](CLAUDE.md) | 给 Claude Code 的指令 | Claude Code 自动读 |
| [docs/01-architecture.md](docs/01-architecture.md) | 五层架构总览 | 想理解系统怎么跑的时候 |
| [docs/02-cv-pipeline.md](docs/02-cv-pipeline.md) | 截图与识别层细节 | 改 CV 相关代码前 |
| [docs/03-state-machine.md](docs/03-state-machine.md) | 牌局状态机 | 改账本逻辑前 |
| [docs/04-decision-engine.md](docs/04-decision-engine.md) | 决策引擎 | 改建议逻辑前 |
| [docs/05-ui-spec.md](docs/05-ui-spec.md) | UI 规格 | 改界面前 |
| [docs/13-continuous-ledger-architecture.md](docs/13-continuous-ledger-architecture.md) | 持续视频、单视角账本与故障语义 | 改实时链路前 |
| [docs/07-zhuzhou-pengHu-rules.md](docs/07-zhuzhou-pengHu-rules.md) | 株洲碰胡规则（当前引擎依据） | 调引擎、对胡牌型时 |
| [docs/decisions/](docs/decisions/) | 关键决策记录（ADR） | 回顾"为什么这么定"时 |

## 当前状态

实时链路已完成一轮底层重构：

- ADB 长连接 H.264 视频采集，PyAV 增量解码
- 正式模式只连接当前选择的一台设备，默认标签为 `V1-5`，最近的实测设备需手动选择 `V1-9`
- `RoundLedger` 持久记录本局手牌、公开牌、未知槽和剩余牌上限
- 识别、账本、策略和前端使用同一个 `state_revision`
- 视频短断保留上一确认事实，但禁止不安全推荐
- 自动测试脚本与推荐面板共用 `src/engine/action_policy.py`

开发房间的四个视角可以用来核对识别准确率，但不会进入正式记牌或策略输入。

## 本地验证

```powershell
python -m pytest -q
python -m pytest -q tests/test_single_control.py tests/test_single_session.py
```

单账号测试覆盖截图识别、策略决策、模拟 ADB 输入和回执核对。运行时检查使用 `tools.check_live_pipeline --session-dir`，详见单账号指南。原有多设备文件桥仅供独立开发测试。

## 项目惯例

继承自 trading-terminal 的工程习惯：

- **Max 不直接改文件**：所有数据修改通过 UI 或 Claude Code 进行，不存在"手动编辑 JSON"的设计。
- **前端优先**：新功能涉及数据写入的，必须先有前端入口。
- **欢乐场原则**：本项目永不用于现金/积分/比赛场、永不分发、永不开源。
