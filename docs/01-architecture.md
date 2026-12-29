# 01 · 架构总览

## 一句话架构

**目标账号持续视频流 → 单视角识别 → 持久牌局账本 → 纯策略引擎 → 同版本前端。**

正式使用时只有 Mayou 对应的一个玩家视角。测试房间中的另外三台手机只能作为开发审计证据，
不得进入正式记牌或策略输入。

## 运行链路

```text
ADB screenrecord H.264
        │
        ▼
PersistentH264Capture (PyAV 增量解码)
        │  目标 8fps / 审计 2fps，可配置
        ▼
FrameQualityGate + 3 秒 FrameRingBuffer
        │
        ▼
controller.py
  ├─ 目标账号：production_single_view
  └─ 另外三台：development_audit
        │
        ▼
run_validation_bridge.py
  ├─ 快速界面状态
  ├─ 完整手牌/弃牌/堆牌识别
  ├─ RoundLedger 持久事件账本
  └─ action_policy 纯策略
        │
        ▼
runtime/validation/live.json
        │  state_revision
        ▼
PySide6 前端
```

## 模块边界

### 采集层

- `tools/adb/stream_capture.py`
- 保持长连接 H.264 解码，不再为每帧启动一次 `screenrecord`
- 拒绝尺寸错误、解码损坏、纯黑/纯白和明显宏块断裂帧
- 目标账号使用较高发布帧率，其他账号使用低频审计帧率
- 输出 BGR 帧、质量结果、FPS、P95/最大帧间隔、帧龄和重连数

采集层不识别牌，也不做策略。

### 控制与快速状态层

- `tools/adb/controller.py`
- 命令线程与采集线程分离
- 每个设备独立更新，不等待四台“同步”
- 目标帧陈旧时清除可点击动作并设置 `strategy_eligible=false`
- `runtime/live_state.json` 明确携带来源模式和设备角色

旧的一次性完整截图保留为兼容回退，但不是默认路径。

### 识别层

- `src/recognize/perception.py`
- 把目标账号画面转换为手牌、弃牌区、右侧堆牌区、动作按钮和界面状态
- 低置信度只作为候选，不直接覆盖已确认事实
- 正式桥接只把目标账号帧传入完整识别

四视角融合代码仅供离线开发审计。其输出带 `development_cross_view` 来源标记，
`RoundLedger` 会拒绝它。

### 持久状态层

- `src/state/round_ledger.py`
- 两次匹配后确认完整手牌和公开牌增量
- 公开牌计数在一局内只增不减
- 设置页、玩家资料、动画和视频短断只标记 `video_gap`，不清空事实
- 结算标记本局结束；下一副稳定手牌才建立新局
- 每种牌执行“自己手牌 + 已公开牌 ≤ 4”的守恒校验
- 每次更新原子写入：
  - `runtime/ledger/<target>/live.json`
  - `runtime/ledger/<target>/rounds/<round_id>.json`
  - `runtime/ledger/<target>/rounds/<round_id>.jsonl`
- 桥接重启后从 `live.json` 恢复

### 策略层

- `src/engine/action_policy.py`
- 只接收结构化识别和账本数据，不依赖 ADB、OpenCV、文件或 UI
- 自动测试脚本和推荐面板调用同一套策略
- 出牌排序使用账本累计公开牌数，不只看当前一帧
- 手牌未和账本同版本确认时，策略门禁返回 `needs_review`

完整 EV 入口仍在 `src/engine/live_strategy.py`，其已知公开牌同样接受账本覆盖。

### 前端层

- `src/ui/main_window.py`
- 所有模块读取同一个 `state_revision`
- 画面短断时冻结最后一张完整帧并明确标记为非实时
- 手牌和记牌器优先读取 `RoundLedger`，不使用 4 秒后清空的临时缓存
- 记牌器区分：
  - `exact`：所有公开槽身份已确认
  - `known-information-upper-bound`：按已知信息给出每种牌剩余上限
- 识别核对期间保留上一确认状态，不用全问号覆盖

## 来源隔离

正式策略状态必须满足：

```json
{
  "mode": "production_single_view",
  "target_device": "V1-5",
  "strategy_input_devices": ["V1-5"],
  "strategy_eligible": true
}
```

任何交叉视角、目标不一致、输入设备不唯一或目标帧陈旧的状态都不能修改账本，也不能输出
战略动作。三台审计设备断开不会阻塞正式链路。

## 性能模型

采集和完整识别解耦：

- 视频采集持续进行，目标默认发布 8fps
- 快速动作识别在控制器侧处理最新帧
- 完整 OCR/策略只处理桥接器开始计算时的最新目标帧，不积压旧帧
- 弃牌和堆牌是持续可见状态，账本按累计差异恢复事件

因此 OCR 不需要达到视频帧率。实际要求是：采集不能有长空洞，完整状态必须在玩家操作时间内更新。

## 关键文件

| 职责 | 文件 |
|---|---|
| 持续视频采集 | `tools/adb/stream_capture.py` |
| ADB 控制与快速状态 | `tools/adb/controller.py` |
| 单视角桥接 | `tools/run_validation_bridge.py` |
| 完整识别 | `src/recognize/perception.py` |
| 持久账本 | `src/state/round_ledger.py` |
| 纯策略 | `src/engine/action_policy.py` |
| 完整 EV | `src/engine/live_strategy.py` |
| 前端一致性 | `src/ui/main_window.py` |

更详细的数据契约和故障语义见
[13-continuous-ledger-architecture.md](13-continuous-ledger-architecture.md)。
