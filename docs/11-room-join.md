# 加入房间脚本

`tools/adb/join_room.py` 将 AI 已确认的六位房间号发送给指定客机。

## 安全边界

- 只接受六位数字，推荐通过建房脚本生成的 `room_handoff.json` 传递。
- 执行前要求每台客机都处于无遮挡的干净大厅。
- 客机同时点击“加入”，随后按位同时输入；每一批点击之间至少间隔 5 秒。
- 每一步都并发截图并做页面识别。前五位必须留在输入页，第六位后必须进入等待房间
  或已经开始首局发牌。
- 任一客机异常时全部停止，不重启、不盲目重试；状态、截图和最后命令写入
  `runtime/room_join/join_state.json`，交给 AI 复盘。

## 调用示例

```powershell
python tools/adb/join_room.py `
  --clients V1-5 V1-6 V1-7 `
  --handoff runtime/room_creation/<run>/room_handoff.json
```
