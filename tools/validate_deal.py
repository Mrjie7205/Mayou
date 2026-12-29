"""用真实牌局数据验证引擎(任务#6 的可复用收口)。

读取 data/real_deals/*.json,对每家手牌:
  - 校验张数与"每种牌全局≤4张"一致性
  - 跑 shanten / can_win / is_tenpai / waiting_tiles
  - 对未听的手牌,枚举弃牌后的最优 shanten(模拟"该打哪张")

不依赖截图/CV/UI,纯引擎层,沙箱可直接跑:
    python -m tools.validate_deal data/real_deals/2026-06-27-g1.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from src.engine.tiles import parse_many, Tile
from src.engine.hand import Hand
from src.engine import shanten as sh
from src.engine import win_check as wc


def _best_discards(tiles: list[Tile], top: int = 5):
    """枚举每种弃牌后的 shanten,返回最优若干 (shanten, 牌名)。"""
    out = []
    seen = set()
    for i, t in enumerate(tiles):
        if t.code in seen:
            continue
        seen.add(t.code)
        rest = tiles[:i] + tiles[i + 1:]
        try:
            out.append((sh.shanten(Hand.from_tiles(rest)), str(t)))
        except Exception as e:  # noqa: BLE001
            out.append((99, f"{t}[ERR {e}]"))
    out.sort()
    return out[:top]


def validate_deal(path: Path) -> bool:
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n########## {path.name} ##########")
    print(f"局: {data.get('round')}  庄家: {data.get('dealer_seat')}")

    ok = True
    global_counter: Counter[str] = Counter()

    for seat, info in data["deal"].items():
        codes = info["tiles"]
        tiles = parse_many(codes)
        global_counter.update(t.code for t in tiles)
        complete = info.get("read_complete", False)
        exp = info.get("expected_count")

        print(f"\n=== {seat} ({info.get('role')}, 窗口 {info.get('window')}) ===")
        print("  手牌:", " ".join(str(t) for t in tiles), f"[{len(tiles)}张]")
        if exp is not None and len(tiles) != exp:
            tag = "⚠️读屏未读全" if not complete else "❌张数不符"
            print(f"  张数: {len(tiles)} / 期望 {exp}  {tag}")
            if complete:
                ok = False

        if not complete:
            print("  (read_complete=false,跳过引擎判定,仅计入全局张数校验)")
            continue

        h = Hand.from_tiles(tiles)
        print("  shanten:", sh.shanten(h))
        print("  can_win:", wc.can_win(h), " is_tenpai:", wc.is_tenpai(h))
        wt = wc.waiting_tiles(h)
        print("  waiting:", " ".join(str(t) for t in wt) if wt else "(无)")
        print("  弃后最优shanten:", _best_discards(tiles))

    # 全局一致性:任何牌种不得超过 4 张(含未读全的手牌也算)
    print("\n--- 全局张数一致性(每种≤4) ---")
    overflow = {k: v for k, v in global_counter.items() if v > 4}
    if overflow:
        print("  ❌ 超额:", overflow)
        ok = False
    else:
        print("  ✅ 已读到的牌无任何牌种超过4张")

    print("\n结果:", "✅ 通过" if ok else "❌ 有问题(见上)")
    return ok


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        root = Path(__file__).resolve().parent.parent
        paths = sorted((root / "data" / "real_deals").glob("*.json"))
    else:
        paths = [Path(p) for p in argv[1:]]
    all_ok = True
    for p in paths:
        all_ok &= validate_deal(p)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
