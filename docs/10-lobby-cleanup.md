# 清理大厅

`tools/adb/clean_lobby.py` 在创建测试房间之前清理四台云手机大厅。

流程固定为：

1. 强制停止 `com.wm.gamehall`。
2. 重新启动闲逸斗地主。
3. 等待 15 秒，不点击任何弹窗。
4. 通过 ADB 截图识别大厅和遮挡弹窗。
5. 默认固定重复 5 次；最后连续两次识别为无遮挡大厅才判定成功。
6. 如果固定轮次结束时设备仍在登录加载，停止重启，再以 15 秒间隔静置观察
   最多 3 次，避免慢网络设备被不断打回登录页。

默认同时处理 V1-4、V1-5、V1-6、V1-7：

```powershell
python tools/adb/clean_lobby.py
```

也可以双击或调用：

```text
tools\adb\清理大厅.bat
```

单机校准：

```powershell
python tools/adb/clean_lobby.py --devices V1-4
```

每次运行的截图和 `summary.json` 保存在
`runtime/lobby_cleanup/<时间>/`。脚本不通过点击关闭弹窗；达到尝试上限仍未
出现稳定干净大厅时返回失败，后续建房流程不得继续。
