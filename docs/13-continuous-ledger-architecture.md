# 13 · 持续视频与牌局账本

本文是 Mayou 实时链路的权威契约。正式使用只有一个玩家视角；四台设备交叉校验只属于
开发测试方法。

## 目标

实时工具必须同时满足：

1. 视频采集不因桌面窗口遮挡或四台同步而中断。
2. OCR 可以低于视频帧率，但不能积压旧帧。
3. 已确认手牌和公开牌不会因一帧识别失败而消失。
4. 记牌器从本局开始持续存在，并能说明“精确”或“已知信息上限”。
5. 策略、记牌器、当前局势和前端画面来自同一版本。
6. 正式策略不能读取其他三个玩家的隐藏视角。

## 数据流

```text
Persistent H.264 streams
        │
        ├─ V1-5: production, 8fps
        └─ others: development audit, 2fps
        ▼
FrameQualityGate + FrameRingBuffer
        ▼
controller live-state.v2
        ▼ only latest V1-5 frame
perception
        ▼
RoundLedger ── durable JSON/JSONL
        ▼
action_policy + live_strategy
        ▼
validation live.json
        ▼ same state_revision
Mayou UI
```

## 来源契约

正式控制器、识别桥接和账本输入必须携带：

```json
{
  "mode": "production_single_view",
  "target_device": "V1-5",
  "strategy_input_devices": ["V1-5"],
  "audit_only_devices": ["V1-4", "V1-6", "V1-7"],
  "strategy_eligible": true
}
```

以下任一情况都会拒绝策略：

- `mode` 不是 `production_single_view`
- `target_device` 不一致
- `strategy_input_devices` 不严格等于 `[target]`
- 目标视频帧陈旧或不可用
- 账本守恒失败
- 当前手牌与账本确认手牌不同版本

开发交叉视角状态使用 `development_cross_view`，只能形成审计报告。`RoundLedger` 会拒绝
这类状态，因此测试便利不会泄漏到正式方案。

## 采集与调度

### 长连接

每台设备运行最长 120 秒的 ADB H.264 流。流自然结束、ADB 暂断或解码失败后，采集工作线程
独立重连。stderr 不使用管道，避免长时间运行后因缓冲区塞满而死锁。

### 环形缓冲

目标账号保留约 3 秒帧历史，用于短断诊断与证据保存。策略只读取最新质量合格帧，不逐帧
追赶。三台审计设备使用更低帧率和更短历史，降低 CPU 与内存负担。

### 性能指标

每个设备持续发布：

- `effective_fps_10s`
- `p95_gap_ms`
- `max_gap_ms`
- `frame_age_seconds`
- `decoded_frames` / `published_frames` / `rejected_frames`
- `reconnects` / `process_failures`
- `last_error` / `last_quality`

默认硬门槛：

| 指标 | 正式目标 |
|---|---:|
| 目标有效帧率 | ≥ 4fps，配置目标为 8fps |
| 最新帧年龄 | ≤ 1.5s |
| P95 帧间隔 | ≤ 750ms |
| 控制状态年龄 | ≤ 3s |
| 验证状态年龄 | ≤ 5s |

这些是运行门禁，不是识别准确率指标。真实云手机环境中应根据实测分布调整，但不能通过
放宽阈值掩盖断流。

## RoundLedger

### 生命周期

`waiting`：

- 等待连续两次完整手牌
- 没有战略动作

`active`：

- 有本局 `round_id`
- 保存确认手牌、公开牌、未知公开槽、剩余牌和事件
- 只有 `health.strategy_safe=true` 才允许推荐

`settled`：

- 结算画面确认本局结束
- 仍保留本局事实供回放分析
- 下一副连续稳定手牌建立新 `round_id`

设置页、玩家档案、安卓桌面和视频短断不建立新局，也不清空牌。

### 事实模型

`self_hand`：

- 只接受完整、无 `?`、非时序继承且最低置信度达标的手牌
- 两次相同后确认
- 每次变化写 `hand_updated`

`public_counts`：

- 来源为目标视角可见弃牌区和四家右侧堆牌区
- 增量需要两次确认
- 一局内单调递增
- 写入 `public_tiles_confirmed` 事件

`unknown_public_slots`：

- 表示确认存在、但牌面身份暂时未知的公开槽
- 大于零时记牌器仍可显示每种牌的“剩余上限”，但不能声称精确

`remaining_counts`：

```text
4 - 自己当前手牌数量 - 已确认公开数量
```

它是单视角已知信息下的上限。只有所有公开槽身份都确认时，`counter_exact=true`。

### 守恒

对每一种牌必须满足：

```text
自己手牌数 + 已确认公开牌数 <= 4
```

违反时：

- `invariants.conservation_ok=false`
- `health.status=conflict`
- `health.strategy_safe=false`
- 前端保留上一确认显示并明确标记核对中

### 持久化

每次观察使用临时文件加原子替换：

```text
runtime/ledger/V1-5/live.json
runtime/ledger/V1-5/last_completed.json
runtime/ledger/V1-5/rounds/<round_id>.json
runtime/ledger/V1-5/rounds/<round_id>.jsonl
```

桥接进程重启时读取有效 `live.json`，不会从零开始记牌。重复
`source_revision` 是幂等操作。

## 状态版本

桥接最终发布：

```text
state_revision = <target_frame_id>:<ledger_revision>
```

同一个 `runtime/validation/live.json` 中的：

- `input.target_frame_id`
- `ledger.revision`
- `decision.ledger_revision`
- 前端手牌、记牌器、当前局势与推荐

必须互相一致。前端不从另一份文件拼接局部数据。

视频短断时，`input.display_frame` 指向最后一张原子冻结的完整帧，并标记非实时；不会显示
破损帧或把手牌清空。

## 策略边界

`src/engine/action_policy.py` 是纯函数策略层：

- 不访问 ADB
- 不读取图片
- 不读取运行文件
- 不依赖 UI
- 自动测试脚本和推荐面板调用同一入口

策略接收当前完整手牌、动作上下文和账本累计公开牌数。任何战略动作在发布前还要通过
账本门禁。`auto_player.py` 只负责执行测试动作，不再拥有另一套正式策略。

## 故障语义

| 情况 | 保留事实 | 允许推荐 | 处理 |
|---|---|---|---|
| 一帧 OCR 失败 | 是 | 否 | 等待下一质量帧 |
| 短视频断流 | 是 | 否 | 冻结画面并记 `video_gap` |
| 设置/资料页误触 | 是 | 否 | 退出页面，复盘坐标 |
| 审计设备掉线 | 是 | 是 | 仅降低测试审计能力 |
| 目标设备掉线 | 是 | 否 | 恢复对应 ADB，不盲点 |
| 牌数守恒冲突 | 是 | 否 | 保存证据并修复识别 |
| 结算 | 是 | 否 | 保存回放，等待新局 |
| 桥接重启 | 是 | 视恢复后验证 | 从 `live.json` 恢复 |

## 运行与验收

启动：

```powershell
.\start_controller.bat
.\start_validation_bridge.bat
.\start_validation_panel.bat
```

人工监督验证期间，`auto_player.py` 与 `panel_follower.py` 必须停止。

自动健康检查：

```powershell
python tools/check_live_pipeline.py --root . --target V1-5
```

返回：

- `healthy` / 退出码 0：所有硬门禁通过
- `degraded` / 退出码 2：处于启动或账本核对期，推荐已阻断
- `unhealthy` / 退出码 2：来源、视频、版本或守恒失败

回归：

```powershell
python -m pytest -q
```

## Room and replay identity

- A fresh `runtime/room_manager.json` supplies the six-digit `room_code` as
  the ledger namespace. A changed room code archives the old round and clears
  hand/public facts before any new-room recommendation is allowed.
- Every full-EV discard result carries an `input_contract`: the exact closed
  hand, visible public counts, clickable candidate set, seed, and simulation
  budget. Exact replay is reported only when this contract is present.
- Response, ready, and confirmation taps are bound to both a controller event
  id and a still-visible action flag. A delayed command is rejected before ADB
  if either part no longer matches the live screen.

真机验收至少覆盖：

1. 开局连续两次确认手牌并建立账本。
2. 四家每次弃牌、碰、吃、偎、提、跑后公开计数单调增加。
3. 快速动画期间不漏成永久错误；下一稳定画面能补齐累计状态。
4. 设置页/资料页退出后账本不清空。
5. 单独断开任一审计设备，目标推荐链路继续。
6. 断开目标设备，推荐立即撤销；恢复后按原账本继续。
7. 结算后保存本局，下一副牌建立新账本。
8. 前端四个模块始终显示同一 `state_revision`。
