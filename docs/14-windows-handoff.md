# Windows 换机与实测交接

**本次交接停在空闲状态。** 旧机控制器已退出。先在新电脑验证离线识别，再用观察模式检查云手机。没有需要恢复的在途指令。仅限无现金、无实物和无兑换价值的娱乐测试。

## 1. 在新电脑取得代码

首次在 PowerShell 中运行下列命令。私有仓库需要有访问权的 GitHub 账号。

```powershell
git clone https://github.com/Mrjie7205/Mayou.git
Set-Location Mayou
git log -1 --oneline
```

若已有副本，在该项目根目录运行 `git status -sb`。先保存本地改动，再运行 `git switch main` 和 `git pull --ff-only origin main`。用 `git rev-parse HEAD` 核对交接提交。不要用旧版的 `git_push_adb.bat` 搬运项目，它只暂存旧文件列表。

## 2. 安装与离线检查

旧机验证环境为 Windows、64 位 Python 3.11.9、PyAV 15.1.0、OpenCV 4.13.0、NumPy 2.4.4 和 PySide6 6.11.1。依赖范围由 [requirements.txt](../requirements.txt) 管理。以下命令都在仓库根目录运行，无须激活虚拟环境。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m pytest -q tests/test_single_control.py tests/test_single_session.py tests/test_watch_round.py
& $py -m pytest -q tests/engine/test_rule_search.py tests/recognize/test_perception.py
```

第一次运行 `tests/test_single_session.py` 会创建测试面板。无桌面环境时可以在当前终端临时设置 `$env:QT_QPA_PLATFORM='offscreen'`。启动真实面板前新开 PowerShell 终端，避免窗口不可见。

完整检查用 `& $py -m pytest -q`。已知 `test_verified_templates_are_exact_reproducible_source_crops` 会因历史截图缺失而失败。模板清单中 55 个不同来源有 32 个指向本机 `runtime/` 下缺失的图片。仓库含运行所需的字牌模板和测试样本。要复现该项检查，需按 [manifest.json](../assets/templates/redfinger/tiles/manifest.json) 的 `source_frame` 恢复对应原始画面。不要用现有模板反拼原图或取消校验。

## 3. 连接 V1-9，先观察

1. 在红手指里打开目标设备，核实实际登录账号。进入 ADB 调试面板，只建立该设备的连接。每次以当前面板显示的本地端口为准。设备名本身不证明账号身份。
2. 运行 [setup_adb.bat](../tools/adb/setup_adb.bat) 安装 Android Platform Tools，或使用 PATH 中已有的 `adb.exe`。安装在 `tools/platform-tools/` 的版本优先。
3. 保持横屏，确认截图尺寸为 1280×720。下列命令只连接该端口并核实状态。

```powershell
$py = ".\.venv\Scripts\python.exe"
$adb = if (Test-Path .\tools\platform-tools\adb.exe) { (Resolve-Path .\tools\platform-tools\adb.exe).Path } else { (Get-Command adb.exe).Source }
$port = [int](Read-Host '输入 V1-9 当前本地端口')
$serial = "127.0.0.1:$port"
& $adb connect $serial
& $adb -s $serial get-state
```

状态应为 `device`。若显示 `offline`，先确认红手指里这台设备的连接，必要时仅重建 V1-9 隧道，重新读取端口。旧端口仍在监听也可能无法获取画面。不要同时运行两台电脑上的控制器。

4. 双击 [start_single.bat](../tools/adb/start_single.bat) 或运行 `& $py -m tools.run_single`。将默认标签改成 **V1-9**，填写当前端口。保持默认观察，核实牌桌、账号、手牌和可用按钮。每次会话都写入独立的 `runtime/single/<会话>`。
5. 面板保持打开时，可在另一个项目根目录终端运行以下检查。需要测试动作时，先用逐步确认。自动模式还需要在面板里解除冻结。按 Ctrl+Space 或点「冻结动作」暂停，关闭面板退出。详见 [单账号指南](../tools/adb/README.md)。

```powershell
$session = Get-ChildItem .\runtime\single -Directory | Sort-Object Name -Descending | Select-Object -First 1
& .\.venv\Scripts\python.exe -m tools.check_live_pipeline --session-dir $session.FullName --target V1-9
```

## 4. 上一次工作停在哪里

当前实测使用「字牌 → 闲逸碰胡 → 普通初级场」，底分 1,000，当时入场范围为 2,000 至 8 万。四人、80 张、庄 15 闲 14、留底 23 与亲友局一致。金币场结算画面显示强制胡牌、中庄 ×2，连中入口固定四小局。亲友局和金币场的结算选项仍有差异。

- [策略](04-decision-engine.md) 以 `rules_v1` 为主，只读取单台设备的手牌与公开信息。桌内实时决策由本地 Python 执行。新电脑无需恢复名为「牌手」的聊天会话。
- [识别和执行](13-continuous-ledger-architecture.md) 已适配金币场更低、更暗的出牌提示和两类结算页。此前一局独立复测完成 5 次过、1 次吃及选组合、1 次弃捌，弃牌有画面和账本确认。该局净增 9,700，不计入下表。
- 最近一批原计划 10 局，后续现场脚本上限调整为 3 局。实际只完成 **2 局**。第二局后出现余额不足提示，控制器已停。没有自动续局，第三局未入场。换机后先核实当前余额和场次，不能从旧记录直接发起下一局。

| 已完成局次 | 入场 | 发牌后 | 结算变化 | 推算余量 | 含入场扣费净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 25,863 | 25,563 | −16,000 | 9,563 | −16,300 |
| 2 | 6,000 | 5,700 | −5,000 | 700 | −5,300 |

本方胡牌 0/2，两局内合计净变化 −21,600。第一次结算后推算余额与第二次入场余额相差 −3,563，未查明原因，单独列账。期初到期末的推算差额为 −25,163。样本含断流和托管，不宜推断自主策略胜率。

**接续排查顺序**

1. 第 1 局程序打出叁和柒，两次均有画面和账本确认。之后 ADB 断流，系统电源日志没有对应待机事件。断流期间的操作和托管未知。先排查隧道在线状态、采集重连和过期帧。
2. 第 2 局对六建议过、对拾建议吃，均未生成执行记录，随后出现系统托管。两次桥接耗时约 1.9 秒，其中感知占 1.7 至 1.8 秒。动作检查要求帧龄不超过 1.5 秒，尚无证据证明是哪项检查阻止了发送。建议优先记录 [SingleControl.tick](../tools/adb/single_control.py) 各个提前返回原因和帧龄，再优化图像识别。
3. 本批未记录有效可碰机会。下一次分别统计独立可碰事件、策略选碰、指令已发、画面及账本确认。可碰时主动过牌单列。弃牌按 `self_discard_applied` 和独立画面核对，不能把 ADB 接受指令当作出牌成功。

## 5. 可选的单局采集脚本

[watch_round.py](../tools/adb/watch_round.py) 和 [start-next.ps1](../tools/adb/start-next.ps1) 从实机采集脚本整理而来，仅用于 V1-9 普通初级场。与面板二选一。脚本使用 1 Mbps 采集，每次调用最多进入一局。新路径版本只做了离线验证。日常使用推荐面板。

实机参考图、端口、指令队列、会话日志、比赛截图和环境目录均保留在本机。新电脑需要重新采集参考图。先关闭面板，确认当前画面是正确的普通初级场大厅且没有弹窗。沿用第 3 节终端变量，下列命令仅截图，不进入牌局。

```powershell
$batch = "trial-" + (Get-Date -Format "yyyyMMdd-HHmmss")
$dir = New-Item -ItemType Directory -Path ".\runtime\field\$batch" -Force
& $py -c "import pathlib,subprocess,sys; data=subprocess.check_output([sys.argv[1],'-s',sys.argv[2],'exec-out','screencap','-p'],timeout=25); pathlib.Path(sys.argv[3]).write_bytes(data)" $adb $serial (Join-Path $dir.FullName "readyLobby.png")
```

人工核对 `readyLobby.png`。脚本比较的是本机参考图的局部区域，无法自行核实场次、账号或余额。默认从大厅进入。仅在同一普通场次有经核实的 `readySettlement.png` 时，才支持从结算页继续。不要使用错误页面作为模板。

**下行会尝试入场并自动操作一局，产生游戏金币变化。** 仅在明确要实测、余额足够且端口核实后单独运行。若只是换机验收，在第 3 节结束即可。

```powershell
.\tools\adb\start-next.ps1 -Batch $batch -Round 1 -Port $port
```

- 启动器通过预检后写入本局的 `PLAY` 标记。脚本只在入口匹配时写入独占锁并点击一次。检查 `runtime/field/<批次>/01-watch.log` 和 `01/view.png`。不要因延迟重复启动。
- 要中止本局采集，在同一终端运行 `New-Item -ItemType File -Path (Join-Path $dir.FullName "01/STOP")`。若已入桌，须留意游戏倒计时并自行接管。冻结无法撤回已发送的指令。
- 核对 `end.png`、`settled.json`、`events.jsonl`、`peng-events.ndjson`、`execution-stages.ndjson` 和 `validation/execution-trace.ndjson`。无可碰事件或无受理指令时对应日志可能不存在。结算被弹窗遮挡、断流或超时都需要人工复核。
- 需要下一局时，让项目助手根据真实结算核对并保存上一局 `result.json`，包含整数局号 `round` 和已核实的余额 `balance_after`。启动器每次仍只处理一个局号，限 1 至 3。若缺少上一局确认、余额不足或局号已存在，会拒绝重复使用。请勿复制旧锁、旧指令或伪造结算。
