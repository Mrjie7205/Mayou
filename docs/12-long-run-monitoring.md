# 长程监控

长程测试使用两层监控：

1. `tools/adb/long_run_watchdog.py` 每 10 秒读取轻量状态，检查五个后台服务、
   状态文件新鲜度、错误页面、持续未处理动作和 120 秒无牌局进展。
2. Codex 心跳每两分钟只读取 `runtime/long_run_watchdog.json`。健康时不分析
   四张截图；只有状态进入 `needs_ai` 才读取守护进程保存的事故截图并接管。

守护进程不会在活跃房间中自动重启游戏或点击未知页面。异常连续出现三次后，
它把四台证据帧和状态文件保存到 `runtime/watchdog/incidents/<时间>/`。

```powershell
python tools/adb/long_run_watchdog.py --seconds 43200 --poll 10
```
