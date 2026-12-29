"""四宫格云手机窗口截图采集器(save_to_disk 不可用问题的正解)。

不依赖 computer-use 截图,直接用项目技术栈 mss + pygetwindow,在 Max 的
Windows 工作站上按窗口标题(默认前缀 "V1-")定位每台云手机窗口,抓其客户
区高清图,分别存盘。这样 CV 校准/模板采集拿到的是各窗口原生分辨率的清晰图,
而不是被压缩的整屏截图。

用法(在 Windows 上,装好 requirements 后):
    python -m tools.capture_windows --out assets/captures --prefix g1
    python -m tools.capture_windows --title-prefix V1- --once

mss、pygetwindow 仅在实际抓图时惰性导入,故本模块在无这些依赖的环境(如
CI/沙箱)仍可被导入与单测纯函数部分。
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WinRect:
    title: str
    x: int
    y: int
    w: int
    h: int


def safe_title(title: str) -> str:
    """把窗口标题清洗成安全文件名片段。"""
    keep = []
    for ch in title.strip():
        keep.append(ch if (ch.isalnum() or ch in "-_") else "_")
    s = "".join(keep).strip("_")
    return s or "win"


def capture_filename(title: str, prefix: str = "", ts: float | None = None) -> str:
    """生成带时间戳的截图文件名,如 g1__V1-4__20260627-145901.png。"""
    ts = time.time() if ts is None else ts
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts))
    parts = [p for p in (prefix, safe_title(title), stamp) if p]
    return "__".join(parts) + ".png"


def find_cloud_windows(title_prefix: str = "V1-") -> list[WinRect]:
    """用 pygetwindow 找所有标题以 title_prefix 开头的可见窗口。"""
    import pygetwindow as gw  # 惰性导入

    out: list[WinRect] = []
    for w in gw.getAllWindows():
        title = (w.title or "").strip()
        if not title.startswith(title_prefix):
            continue
        if getattr(w, "width", 0) <= 0 or getattr(w, "height", 0) <= 0:
            continue
        out.append(WinRect(title, int(w.left), int(w.top), int(w.width), int(w.height)))
    out.sort(key=lambda r: (r.y, r.x))  # 上→下、左→右,稳定顺序
    return out


def grab_rect(rect: WinRect):
    """用 mss 抓一个矩形,返回 BGR uint8 ndarray。"""
    import mss  # 惰性导入
    import numpy as np

    mon = {"left": rect.x, "top": rect.y, "width": rect.w, "height": rect.h}
    with mss.mss() as sct:
        raw = sct.grab(mon)
        return np.ascontiguousarray(np.array(raw)[:, :, :3])


def capture_all(out_dir: Path, *, title_prefix: str = "V1-", prefix: str = "") -> list[Path]:
    """抓全部云手机窗口,各存一张 PNG,返回写出的路径列表。"""
    import cv2  # 惰性导入

    out_dir.mkdir(parents=True, exist_ok=True)
    wins = find_cloud_windows(title_prefix)
    if not wins:
        print(f"[capture] 未找到标题前缀为 {title_prefix!r} 的窗口")
        return []
    written: list[Path] = []
    for r in wins:
        img = grab_rect(r)
        fp = out_dir / capture_filename(r.title, prefix)
        cv2.imwrite(str(fp), img)
        written.append(fp)
        print(f"[capture] {r.title}  {r.w}x{r.h} -> {fp.name}")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="四宫格云手机窗口截图采集器")
    ap.add_argument("--out", default="assets/captures", help="输出目录")
    ap.add_argument("--title-prefix", default="V1-", help="窗口标题前缀")
    ap.add_argument("--prefix", default="", help="文件名前缀(如 g1)")
    ap.add_argument("--interval", type=float, default=0.0, help="循环抓图间隔秒(0=只抓一次)")
    ap.add_argument("--once", action="store_true", help="只抓一次后退出")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    if args.interval > 0 and not args.once:
        print(f"[capture] 每 {args.interval}s 抓一轮,Ctrl+C 停止")
        try:
            while True:
                capture_all(out_dir, title_prefix=args.title_prefix, prefix=args.prefix)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n[capture] 已停止")
    else:
        capture_all(out_dir, title_prefix=args.title_prefix, prefix=args.prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
