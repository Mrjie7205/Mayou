"""积分计算（按 docs/07 §6）。

胡牌时分数取决于：
- 胡的方式：自摸（每人给）/ 放炮（出牌者给）
- 胡的牌型来源：普通胡 / 碰牌胡 / 偎牌胡 / 跑牌胡 / 提牌胡

特殊胡型（天胡/地胡/五福/小七对/双龙）走独立分数表。
中庄/连中机制由状态机在多局间累计，本模块只给"单局基础分"。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.engine.hand import Hand


WinKind = Literal[
    "normal",      # 普通胡
    "peng_hu",     # 碰牌胡（胡的那张和已碰过的同字号 / 用碰过的牌组成胡型）
    "wei_hu",      # 偎牌胡
    "pao_hu",      # 跑牌胡
    "ti_hu",       # 提牌胡
    "tian_hu",     # 天胡（庄家胡亮张）
    "di_hu",       # 地胡（闲家胡庄家首打）
    "wu_fu",       # 五福
    "xiao_qi_dui", # 小七对
    "shuang_long", # 双龙
]

SOURCE_SELF_DRAW = "self_draw"   # 自摸
SOURCE_DIANPAO = "dianpao"       # 放炮（胡别家打的）


# 胡摸的牌：每人给（× 3 家）
SCORE_DRAW_PER_PLAYER: dict[str, int] = {
    "normal": 4,
    "peng_hu": 5,
    "wei_hu": 6,
    "pao_hu": 8,
    "ti_hu": 12,
}

# 胡打出的牌：放炮者给
SCORE_DIANPAO: dict[str, int] = {
    "normal": 12,
    "peng_hu": 15,
    "pao_hu": 24,
    # 注：截图未列出 wei_hu/ti_hu 放炮分，按线性外推；⚠️ 实战核对
    "wei_hu": 18,
    "ti_hu": 36,
}

# 特殊胡型
SCORE_TIAN_HU_PER_PLAYER = 10
SCORE_DI_HU_FROM_DEALER = 24
SCORE_WU_FU_DRAW_PER_PLAYER = 40
SCORE_WU_FU_DIANPAO = 120
SCORE_XIAO_QI_DUI_PER_PLAYER = 40
SCORE_SHUANG_LONG_PER_PLAYER = 40


@dataclass
class WinScore:
    """单局胡牌的分数明细。"""
    kind: str
    source: str
    base_score: int   # 自摸时是"每人给的分"，放炮时是"放炮者给的分"
    total_received: int  # 胡牌方实际收到的总分（自摸 = base × 3）

    @classmethod
    def for_normal_win(cls, kind: str, source: str) -> "WinScore":
        if source == SOURCE_SELF_DRAW:
            base = SCORE_DRAW_PER_PLAYER.get(kind, 0)
            return cls(kind, source, base, base * 3)
        elif source == SOURCE_DIANPAO:
            base = SCORE_DIANPAO.get(kind, 0)
            return cls(kind, source, base, base)
        raise ValueError(f"未知 source: {source}")

    @classmethod
    def for_special(cls, kind: str, source: str) -> "WinScore":
        if kind == "tian_hu":
            return cls(kind, source, SCORE_TIAN_HU_PER_PLAYER,
                       SCORE_TIAN_HU_PER_PLAYER * 3)
        if kind == "di_hu":
            return cls(kind, source, SCORE_DI_HU_FROM_DEALER,
                       SCORE_DI_HU_FROM_DEALER)
        if kind == "wu_fu":
            if source == SOURCE_SELF_DRAW:
                return cls(kind, source, SCORE_WU_FU_DRAW_PER_PLAYER,
                           SCORE_WU_FU_DRAW_PER_PLAYER * 3)
            return cls(kind, source, SCORE_WU_FU_DIANPAO, SCORE_WU_FU_DIANPAO)
        if kind == "xiao_qi_dui":
            return cls(kind, source, SCORE_XIAO_QI_DUI_PER_PLAYER,
                       SCORE_XIAO_QI_DUI_PER_PLAYER * 3)
        if kind == "shuang_long":
            return cls(kind, source, SCORE_SHUANG_LONG_PER_PLAYER,
                       SCORE_SHUANG_LONG_PER_PLAYER * 3)
        raise ValueError(f"未知特殊胡: {kind}")


def estimate_win_kind(
    hand: Hand,
    winning_meld_type: str | None = None,
) -> str:
    """Return the win kind only when the winning transaction proves it.

    Existing melds describe earlier actions, not how the final winning tile
    completed the hand. Treating any old peng/wei/ti as the winning source
    systematically inflates simulated EV, so an unbound simulation is scored
    as a normal win. Live callers may pass the transaction-bound meld type
    once the controller and ledger have confirmed it.
    """
    del hand  # Kept in the API because callers already have the final hand.
    normalized = (winning_meld_type or "").strip().lower()
    mapping = {
        "peng": "peng_hu",
        "peng_hu": "peng_hu",
        "wei": "wei_hu",
        "kan": "wei_hu",
        "wei_hu": "wei_hu",
        "pao": "pao_hu",
        "pao_hu": "pao_hu",
        "ti": "ti_hu",
        "an_ti": "ti_hu",
        "ti_hu": "ti_hu",
    }
    return mapping.get(normalized, "normal")


def infer_self_draw_win_kind(hand: Hand, winning_tile) -> str:
    """Infer only transaction-visible self-draw upgrades.

    The legacy estimator intentionally returns ``normal`` when the winning
    transaction is not bound to the hand.  A simulated self draw does provide
    one extra verified fact: the exact tile that arrived.  That is enough to
    distinguish a pair completing a wei, a concealed triplet completing a ti,
    or a known peng/wei upgrading on the fourth copy.  Unknown/covered meld
    identities fail closed to ``normal``.
    """
    for meld in hand.melds:
        if not meld.tiles or any(tile != winning_tile for tile in meld.tiles):
            continue
        if meld.type == "peng":
            return "pao_hu"
        if meld.type in {"wei", "an_ke"}:
            return "ti_hu"

    held = int(hand.closed.get(winning_tile, 0))
    if held >= 3:
        return "ti_hu"
    if held >= 2:
        return "wei_hu"
    return "normal"
