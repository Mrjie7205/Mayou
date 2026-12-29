"""牌局分析面板：自己向听 + 三家危险度。"""
from __future__ import annotations

from PySide6.QtWidgets import QGroupBox, QLabel, QVBoxLayout, QWidget

from src.engine.defense import OpponentInfo
from src.engine.tiles import Tile


class AnalysisPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("牌局分析", parent)
        self._has_live_data = False
        self._last_self_text = ""
        self._last_opponent_text: dict[str, str] = {}
        self._self_label = QLabel("自己 - 向听 - / 等待 -")
        self._self_label.setStyleSheet("color: #80cbc4; font-weight: bold;")
        self._opp_labels = {
            "left": QLabel("上家 ⚪"),
            "across": QLabel("对家 ⚪"),
            "right": QLabel("下家 ⚪"),
        }
        layout = QVBoxLayout(self)
        layout.addWidget(self._self_label)
        for lbl in self._opp_labels.values():
            lbl.setWordWrap(True)
            layout.addWidget(lbl)
        layout.addStretch()

    def update_self(
        self,
        shanten: int,
        waiting: list[Tile],
        win_prob: float,
        expected_score: float,
    ) -> None:
        wait_str = (
            "、".join(t.display_name for t in waiting[:6])
            + (" ..." if len(waiting) > 6 else "")
        )
        if shanten == 0:
            head = f"自己 听牌 / 等 {wait_str}"
            tail = f"\n  胡概率 {win_prob*100:.0f}% / 期望 {expected_score:.1f} 分"
        else:
            head = f"自己 {shanten} 向听"
            tail = ""
        self._self_label.setText(head + tail)

    def update_opponents(self, opponents: dict[str, OpponentInfo]) -> None:
        for seat, opp in opponents.items():
            label = self._opp_labels.get(seat)
            if label is None:
                continue
            text, color = self._render_opp(seat, opp)
            label.setText(text)
            label.setStyleSheet(f"color: {color};")

    def update_live_state(self, state: dict) -> None:
        decision = state.get("decision", {})
        quality = decision.get("hand_quality") or {}
        if (
            decision.get("action") == "discard"
            and (
                decision.get("status") != "recommendation"
                or decision.get("strategy_ready") is not True
                or quality.get("strategy_ready") is not True
            )
        ):
            self.show_unavailable()
            return
        viewer = (
            (state.get("multiview") or {}).get("viewers", {}).get(
                state.get("target_device"), {}
            )
        )
        self._has_live_data = True
        options = decision.get("strategy", {}).get("full", {}).get(
            "ranked_options", []
        )
        selected = next(
            (
                option for option in options
                if option.get("code") == decision.get("code")
            ),
            options[0] if options else {},
        )
        attack = selected.get("attack", {})
        if attack:
            waits = ",".join(attack.get("waits", [])) or "-"
            self._self_label.setText(
                f"自己 {attack.get('shanten_after', '-')} 向听"
                f" | 胡率 {float(attack.get('win_probability', 0.0)) * 100:.0f}%"
                f" | 等待 {waits}"
            )
        else:
            self._self_label.setText("自己 | 等待有效决策画面")
        self._self_label.setStyleSheet(
            "color: #80cbc4; font-weight: bold;",
        )
        safety = selected.get("defense", {}).get("per_seat", {})
        seat_map = {"left": "left", "top": "across", "right": "right"}
        seat_names = {"left": "上家", "top": "对家", "right": "下家"}
        danger_types = {
            "kan", "kan_or_wei", "wei", "peng",
            "triplet_occluded", "triplet_unknown",
        }
        for source_seat, label_seat in seat_map.items():
            label = self._opp_labels[label_seat]
            if not viewer:
                label.setText(
                    f"{seat_names[source_seat]}：当前无可验证数据",
                )
                label.setStyleSheet("color: #757575;")
                continue
            opponent = viewer.get("opponents", {}).get(source_seat, {})
            groups = opponent.get("groups", [])
            danger = [
                group.get("code") for group in groups
                if group.get("code") and group.get("type_hint") in danger_types
            ]
            safety_value = safety.get(source_seat)
            safety_text = (
                f" | 出牌安全度 {float(safety_value):.2f}"
                if safety_value is not None else ""
            )
            danger_text = f" | 跑牌风险 {','.join(danger)}" if danger else ""
            label.setText(
                f"{seat_names[source_seat]}：堆牌 {len(groups)} 组"
                f"{safety_text}{danger_text}"
            )
            label.setStyleSheet(
                "color: #ffb74d;" if danger else "color: #81c784;"
            )
        self._last_self_text = self._self_label.text()
        self._last_opponent_text = {
            seat: label.text() for seat, label in self._opp_labels.items()
        }

    def show_unavailable(self) -> None:
        if self._has_live_data:
            self._self_label.setText(
                f"核对中 | {self._last_self_text}",
            )
            self._self_label.setStyleSheet(
                "color: #ffb74d; font-weight: bold;",
            )
            for seat, label in self._opp_labels.items():
                label.setText(self._last_opponent_text.get(seat, label.text()))
                label.setStyleSheet("color: #9e9e9e;")
            return
        self._self_label.setText("自己 | 等待当前有效识别帧")
        self._self_label.setStyleSheet("color: #9e9e9e; font-weight: bold;")
        for seat, label in self._opp_labels.items():
            seat_name = {
                "left": "上家", "across": "对家", "right": "下家",
            }[seat]
            label.setText(f"{seat_name}：当前无可验证数据")
            label.setStyleSheet("color: #757575;")

    def reset_round(self) -> None:
        self._has_live_data = False
        self._last_self_text = ""
        self._last_opponent_text = {}
        self.show_unavailable()

    @staticmethod
    def _render_opp(seat: str, opp: OpponentInfo) -> tuple[str, str]:
        seat_name = {"left": "上家", "across": "对家", "right": "下家"}[seat]
        if opp.is_baojing:
            return (f"{seat_name} 🔴 五福报警！(只能胡五福或跑胡)", "#ef5350")
        if opp.peng_count >= 3:
            return (f"{seat_name} 🟡 已碰 {opp.peng_count} 次（接近报警）", "#ffb74d")
        if len(opp.discards) <= 2:
            return (f"{seat_name} ⚪ 弃牌 {len(opp.discards)} 张（信息不足）", "#9e9e9e")
        return (f"{seat_name} 🟢 弃 {len(opp.discards)}（现物多）", "#81c784")
