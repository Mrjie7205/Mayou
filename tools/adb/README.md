# ADB 接入（红手指云手机）

红手指 ADB 通道负责视频采集与测试操作。正式推荐只读取 Mayou 目标账号 `V1-5`；
`V1-4`、`V1-6`、`V1-7` 是开发审计设备，不参与记牌或策略。

## 当前采集模型

`controller.py` 默认为每台设备维持一条：

```text
adb exec-out screenrecord --output-format=h264 --time-limit 120 -
```

`stream_capture.py` 使用 PyAV 增量解码，并在流结束后自动重连。目标账号默认发布 8fps，
审计设备默认发布 2fps。每台设备独立更新，不再等待四台画面同步。

环境变量：

| 变量 | 默认值 | 用途 |
|---|---:|---|
| `MAYOU_STREAM_CAPTURE` | `1` | `0` 时使用旧完整截图回退 |
| `MAYOU_STREAM_TARGET` | `V1-5` | 正式目标账号 |
| `MAYOU_STREAM_TARGET_FPS` | `8` | 目标发布帧率 |
| `MAYOU_STREAM_AUDIT_FPS` | `2` | 审计发布帧率 |
| `MAYOU_STREAM_STALE_SECONDS` | `1.5` | 超时后撤销策略资格 |

每帧必须通过尺寸、解码、亮度和宏块连续性检查。采集状态写入
`runtime/live_state.json` 的 `capture` 和设备 `capture` 字段。

## 准备 adb 可执行文件（二选一）

1. **优先**：在红手指 ADB 调试对话框点「启动命令行工具」，在弹出的命令行里输入 `adb version`。
   如果有输出，说明红手指已自带 adb，**无需安装**。
2. 若没有：下载 Google 官方 platform-tools（Windows），解压，把整个 `platform-tools` 文件夹
   放到 `D:\AI Projects\Mayou\tools\platform-tools\`（即让 `tools\platform-tools\adb.exe` 存在）。
   官方下载：https://dl.google.com/android/repository/platform-tools-latest-windows.zip

## 建立连接 + 验证

1. 红手指客户端依次为四台设备建立 ADB 连接，记下前四个已连接设备的本地端口，并更新
   `controller.py` 的 `DEVICES`。不要点击“全部建立”，该入口在当前客户端可能闪退。
2. 运行验证脚本（命令行里）：

   ```
   D:\AI Projects\Mayou\tools\adb\connect_test.bat 端口号
   ```

   或直接双击 `connect_test.bat`，按提示输入端口号。

3. 脚本会：显示 adb 版本 → 连接 → 列设备 → 打印分辨率 → 截图到 `assets\adb_test.png`。
   四台都显示 `device` 后，运行 `start_controller.bat`。实时状态见
   `runtime/status.json` 和 `runtime/live_state.json`。

ADB 断线时，只对对应设备逐台点击“建立ADB连接”，每台等待约 10 秒后验证。

## 安全

- 红手指给的 **SSH Key / 连接密码 不要发给任何人/不要写进仓库**。客户端"建立ADB连接"会自动管理隧道，
  本脚本只用到不敏感的本地端口号 `127.0.0.1:xxxxx`。

## 辅助面板验证

控制层已运行并持续生成 `runtime/live_state.json` 后，双击
`start_validation_panel.bat`。它会以 `V1-5`（MAX）为目标账号启动只读识别桥接和辅助面板；关闭面板时桥接也会自动停止。

面板状态写入 `runtime/validation/live.json`，累计指标写入
`runtime/validation/live-metrics.json`，去重后的关键动作保存在
`runtime/validation/live-history/`。桥接本身不会向 ADB 写入点击命令。

运行硬门禁：

```powershell
python tools/check_live_pipeline.py --root . --target V1-5
```

只有持续流、单视角来源、目标帧新鲜度、账本守恒和前后端版本全部一致时才返回
`status=healthy` 和退出码 `0`。
