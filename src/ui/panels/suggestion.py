"""出牌指引面板：候选牌完整 EV 排行表。

展示每张可打牌的净 EV 及其进攻/防守分项，便于调参时横向对比：
    排名 / 牌 / 净EV / 我胡期望 / 放炮预期 / 胡概率% / 安全度 / 打后向听

数据全来自 recommend() 返回的 Recommendation（已按 EV 降序），
本面板只做展示，不重复计算。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.engine.recommend import Recommendation
from src.engine.tiles import parse


# 列标题（短，适配窄面板）
_DISCARD_COLUMNS = ["#", "牌", "净EV", "我胡", "放炮", "胡率", "安全", "听"]
_CHI_COLUMNS = [
    "#", "界面", "组合", "吃后首打", "打后", "有效进张", "结论",
]

# 配色
_RED = QColor("#e57373")
_DEFAULT = QColor("#e0e0e0")
_EV_POS = QColor("#9ccc65")     # 正 EV 绿
_EV_NEG = QColor("#ef5350")     # 负 EV 红
_SHANTEN_GOOD = QColor("#9ccc65")  # 打后听牌（0）
_SHANTEN_BAD = QColor("#ffb74d")   # 打后向听升高
_ROW_HIGHLIGHT = QColor("#4a3f1e")  # #1 行底色（暗金）


class SuggestionPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("出牌指引", parent)

        self._placeholder = QLabel("（等待我的回合）")
        self._placeholder.setStyleSheet("color: #9e9e9e; padding: 6px;")
        self._live_header = QLabel("")
        self._live_header.setWordWrap(True)
        self._live_header.hide()

        self._table = QTableWidget(0, len(_DISCARD_COLUMNS))
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.NoSelection)
        self._table.setFocusPolicy(Qt.NoFocus)
        self._table.setShowGrid(False)
        self._table.setAlternatingRowColors(True)
        self._table.setStyleSheet("font-size: 11px;")
        self._configure_table(_DISCARD_COLUMNS)
        self._table.verticalHeader().setDefaultSectionSize(20)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self._live_header)
        layout.addWidget(self._placeholder)
        layout.addWidget(self._table)

    def update_recommendations(self, recs: list[Recommendation]) -> None:
        self._live_header.hide()
        self._configure_table(_DISCARD_COLUMNS)
        if not recs:
            self._placeholder.setText("（手里没牌可打）")
            self._placeholder.show()
            self._table.hide()
            self._table.setRowCount(0)
            return

        self._placeholder.hide()
        self._table.show()
        self._table.setRowCount(len(recs))

        for row, rec in enumerate(recs):
            is_top = row == 0
            self._set_cell(row, 0, str(rec.rank), _DEFAULT, is_top, Qt.AlignCenter)
            self._set_cell(
                row, 1, rec.tile.display_name + (" (红)" if rec.tile.is_red else ""),
                _RED if rec.tile.is_red else _DEFAULT, is_top, Qt.AlignCenter,
            )
            ev_color = _EV_POS if rec.ev >= 0 else _EV_NEG
            self._set_cell(row, 2, f"{rec.ev:+.1f}", ev_color, is_top, Qt.AlignCenter)
            self._set_cell(row, 3, f"{rec.ev_my:.1f}", _DEFAULT, is_top, Qt.AlignCenter)
            self._set_cell(row, 4, f"{rec.ev_loss:.1f}", _DEFAULT, is_top, Qt.AlignCenter)
            self._set_cell(
                row, 5, f"{rec.attack.win_prob * 100:.0f}%",
                _DEFAULT, is_top, Qt.AlignCenter,
            )
            self._set_cell(
                row, 6, f"{rec.defense.safety:.2f}", _DEFAULT, is_top, Qt.AlignCenter,
            )
            # 打后向听：0=听牌（好），越大越差
            sh = rec.attack.shanten_after
            sh_color = _SHANTEN_GOOD if sh == 0 else (
                _SHANTEN_BAD if sh >= 2 else _DEFAULT
            )
            wait_text = (
                f"0/{rec.attack.live_wait_count}"
                if sh == 0 else str(sh)
            )
            self._set_cell(row, 7, wait_text, sh_color, is_top, Qt.AlignCenter)

    def update_live_state(self, state: dict) -> None:
        decision = state.get("decision", {})
        status = decision.get("status", "unavailable")
        action = decision.get("action")
        action_names = {
            "discard": "出牌", "submit": "确认出牌", "hu": "胡",
            "peng": "碰", "chi": "吃", "pass": "过",
            "choose_chi_option": "选择吃牌组合",
            "choose_bi_option": "选择比牌组合",
            "ready": "准备", "confirm": "确认",
            "final_back": "返回大厅",
            "close_player_info": "关闭玩家资料",
            "close_beans": "关闭闲逸豆提示",
            "close_welfare": "关闭福利弹窗",
            "deny_permission": "暂不授权",
            "confirm_permission_guidance": "处理权限提示",
            "close_announcement": "关闭公告",
            "close_promotion": "关闭活动页",
            "launch_game": "重新进入游戏",
        }
        self._live_header.show()

        quality = decision.get("hand_quality") or {}
        if status == "needs_review":
            self._set_live_header("识别待复核，暂不操作", "#ffb74d")
            self._show_live_message(self._localized_reason(
                decision.get("reason", "等待下一帧清晰画面")
            ))
            return
        if (
            action == "discard"
            and (
                decision.get("strategy_ready") is not True
                or quality.get("strategy_ready") is not True
            )
        ):
            self._set_live_header("识别待复核，暂不操作", "#ffb74d")
            self._show_live_message("手牌未通过识别质量门禁")
            return
        if status in {"terminal", "unavailable", "error"}:
            labels = {
                "terminal": "本局已结束",
                "unavailable": "等待本账号完整画面",
                "error": "识别流程异常",
            }
            self._set_live_header(labels[status], "#ef5350")
            self._show_live_message(self._localized_reason(decision.get("reason", "")))
            return
        if status != "recommendation" or not action:
            self._set_live_header("观察中，当前无需操作", "#9e9e9e")
            self._show_live_message("")
            return

        code = decision.get("code")
        if not code:
            response = decision.get("response_decision") or {}
            code = response.get("offered_tile") or response.get("tile")
        suffix = f"  {self._tile_name(code)} ({code})" if code else ""
        strategy = decision.get("strategy", {})
        mode_note = (
            "  [降级识别]"
            if decision.get("decision_mode") == "degraded_complete_hand"
            else ""
        )
        compare = ""
        if action == "discard" and strategy:
            compare = (
                "  快速与完整评分一致"
                if not strategy.get("disagrees")
                else f"  完整评分旁路首选 {strategy.get('full_code')}"
            )
        full = strategy.get("full") or {}
        context = full.get("strategy_context") or {}
        phase_names = {
            "early": "前期", "middle": "中盘", "late": "后盘",
        }
        mode_names = {
            "pressure": "进攻", "balanced": "均衡", "defense": "防守",
        }
        strategy_note = ""
        if context:
            strategy_note = (
                f"  [{phase_names.get(context.get('phase'), '局势待定')}/"
                f"{mode_names.get(context.get('risk_mode'), '均衡')}]"
            )
        advantage = full.get("advantage_over_second")
        if isinstance(advantage, (int, float)):
            strategy_note += f"  领先次选 {float(advantage):+.1f} EV"
        self._set_live_header(
            f"建议：{action_names.get(action, action)}{suffix}"
            f"{compare}{strategy_note}{mode_note}",
            "#9ccc65",
        )
        if (
            action in {"chi", "choose_chi_option", "choose_bi_option"}
            and self._show_chi_options(action, decision)
        ):
            return
        options = strategy.get("full", {}).get("ranked_options", [])
        if action != "discard" or not options:
            self._show_live_message(self._localized_reason(decision.get("reason", "")))
            return
        options = sorted(
            options,
            key=lambda option: option.get("code") != code,
        )

        self._placeholder.hide()
        self._table.show()
        self._configure_table(_DISCARD_COLUMNS)
        self._table.setRowCount(len(options))
        for row, option in enumerate(options):
            selected = option.get("code") == code
            attack = option.get("attack", {})
            defense = option.get("defense", {})
            ev = option.get("ev", {})
            tile_code = option.get("code", "?")
            values = [
                str(row + 1),
                f"{self._tile_name(tile_code)} ({tile_code})",
                f"{float(ev.get('net', 0.0)):+.1f}",
                f"{float(ev.get('my_gain', 0.0)):.1f}",
                f"{float(ev.get('loss', 0.0)):.1f}",
                f"{float(attack.get('win_probability', 0.0)) * 100:.0f}%",
                f"{float(defense.get('safety', 0.0)):.2f}",
                str(attack.get("shanten_after", "-")),
            ]
            for column, value in enumerate(values):
                color = (
                    _EV_POS
                    if column == 2 and float(ev.get("net", 0.0)) >= 0
                    else _DEFAULT
                )
                self._set_cell(
                    row, column, value, color, selected, Qt.AlignCenter,
                )

    def _show_chi_options(self, action: str, decision: dict) -> bool:
        rows: list[dict] = []
        if action == "chi":
            payload = decision.get("response_decision") or {}
            offered_code = payload.get("offered_tile") or decision.get("code")
            selected_support = tuple(sorted(payload.get("support_tiles") or []))
            for position, option in enumerate(
                payload.get("option_evaluations") or [],
                start=1,
            ):
                support = option.get("support_tiles") or []
                row = dict(option)
                row["_screen_label"] = f"方案{position}"
                row["_tiles"] = [offered_code, *support]
                row["_selected"] = tuple(sorted(support)) == selected_support
                rows.append(row)
            title = "吃牌，预计组合"
        else:
            decision_key = (
                "chi_choice_decision"
                if action == "choose_chi_option"
                else "bi_choice_decision"
            )
            payload = decision.get(decision_key) or {}
            selected_index = payload.get(
                "selected_index", decision.get("option_index"),
            )
            for position, option in enumerate(
                payload.get("ranked_options") or [],
                start=1,
            ):
                option_index = option.get("index")
                row = dict(option)
                row["_screen_label"] = (
                    f"第{option_index + 1}组"
                    if isinstance(option_index, int)
                    else f"组合{position}"
                )
                row["_tiles"] = option.get("tiles") or []
                row["_selected"] = option_index == selected_index
                rows.append(row)
            title = (
                "选择吃牌组合"
                if action == "choose_chi_option"
                else "选择比牌组合"
            )

        if not rows:
            return False

        selected_row = next(
            (row for row in rows if row["_selected"]),
            rows[0],
        )
        selected_row["_selected"] = True
        selected_summary = "  ".join(filter(None, (
            selected_row["_screen_label"],
            self._format_tile_codes(selected_row["_tiles"]),
            (
                "首打 "
                + self._format_tile_codes([
                    selected_row.get("post_claim_discard"),
                ])
                if selected_row.get("post_claim_discard") else ""
            ),
            self._shanten_text(
                selected_row.get(
                    "post_discard_shanten",
                    selected_row.get("shanten_after"),
                )
            ),
            self._draw_count_text(selected_row),
        )))
        self._set_live_header(
            f"建议：{title}  {selected_summary}",
            "#9ccc65",
        )

        self._configure_table(_CHI_COLUMNS)
        self._placeholder.hide()
        self._table.show()
        self._table.setRowCount(len(rows))
        for row_index, option in enumerate(rows):
            selected = bool(option["_selected"])
            support = (
                option.get("resolved_hand_support_tiles")
                or option.get("support_tiles")
                or []
            )
            values = [
                str(option.get("rank", row_index + 1)),
                option["_screen_label"],
                self._format_tile_codes(option["_tiles"]),
                self._format_tile_codes([
                    option.get("post_claim_discard"),
                ]),
                self._shanten_text(option.get(
                    "post_discard_shanten",
                    option.get("shanten_after"),
                )),
                self._draw_count_text(option),
                "首选" if selected else "备选",
            ]
            for column, value in enumerate(values):
                if column == 4 and option.get(
                    "post_discard_shanten",
                    option.get("shanten_after"),
                ) == 0:
                    color = _SHANTEN_GOOD
                elif column == 6 and selected:
                    color = _EV_POS
                else:
                    color = _DEFAULT
                alignment = (
                    Qt.AlignVCenter | Qt.AlignLeft
                    if column == 2
                    else Qt.AlignCenter
                )
                self._set_cell(
                    row_index, column, value or "-", color, selected, alignment,
                )
            self._table.item(row_index, 2).setToolTip(
                "完整组合："
                f"{self._format_tile_codes(option['_tiles'])}\n"
                "占用手牌："
                f"{self._format_tile_codes(support) or '-'}"
            )
            self._table.item(row_index, 5).setToolTip(
                "进张牌："
                f"{self._format_tile_codes(option.get('improving_codes') or []) or '-'}"
            )
        return True

    def _configure_table(self, columns: list[str]) -> None:
        self._table.setColumnCount(len(columns))
        self._table.setHorizontalHeaderLabels(columns)
        header = self._table.horizontalHeader()
        if columns == _CHI_COLUMNS:
            stretch_columns = {2}
            for index in range(len(columns)):
                header.setSectionResizeMode(
                    index,
                    QHeaderView.Stretch
                    if index in stretch_columns
                    else QHeaderView.ResizeToContents,
                )
            return
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for index in range(1, len(columns)):
            header.setSectionResizeMode(index, QHeaderView.Stretch)

    @classmethod
    def _format_tile_codes(cls, codes: list[str] | tuple[str, ...]) -> str:
        return " ".join(cls._tile_name(code) for code in codes if code)

    @staticmethod
    def _shanten_text(value: object) -> str:
        try:
            shanten_value = int(value)
        except (TypeError, ValueError):
            return "-"
        if shanten_value < 0:
            return "已胡"
        if shanten_value == 0:
            return "听牌"
        return f"{shanten_value}向听"

    @staticmethod
    def _draw_count_text(option: dict) -> str:
        if option.get("draw_analysis") != "complete":
            return "-"
        kind_count = option.get("improving_kind_count")
        if kind_count is None:
            kind_count = len(option.get("improving_codes") or [])
        return (
            f"{int(kind_count)}种/"
            f"{int(option.get('remaining_improving_draws', 0))}张"
        )

    def _set_live_header(self, text: str, color: str) -> None:
        self._live_header.setText(text)
        self._live_header.setStyleSheet(
            f"color: {color}; font-size: 15px; font-weight: bold; padding: 4px;"
        )

    def _show_live_message(self, text: str) -> None:
        self._placeholder.setText(text)
        self._placeholder.setVisible(bool(text))
        self._table.hide()
        self._table.setRowCount(0)

    @staticmethod
    def _localized_reason(reason: str) -> str:
        if reason.startswith("missing target frame:"):
            device = reason.split(":", 1)[1].strip()
            return f"缺少本账号截图：{device}"
        if reason.startswith("missing synchronized frames:"):
            devices = reason.split(":", 1)[1].strip()
            return f"缺少同步截图：{devices}"
        reasons = {
            "the round transition confirmation is visible": "本局结算已显示，请确认继续",
            "the round-start ready control is visible": "准备按钮已显示，请准备下一局",
            "controller reports idle; no local decision is required": "当前无需操作",
            "controller reports a passive game animation": "正在等待发牌或动画结束",
            "response hand is incomplete or occluded; pass instead of making an unproven claim": "当前牌面不足以可靠判断，建议稳妥选择过",
            "game client exposes a legal hu action": "游戏已显示可胡，建议胡牌",
            "a selected discard is waiting for confirmation": "已选好牌，请确认出牌",
            "the game closed to the cloud-phone launcher": "游戏已退出，正在重新进入",
            "the completed room score is visible; return to lobby": "本轮牌局已结束，返回大厅",
            "player information is covering the table": "玩家资料遮挡牌桌，请关闭",
            "the beans notice is covering the table": "提示弹窗遮挡牌桌，请关闭",
            "the welfare dialog is covering the table": "福利弹窗遮挡牌桌，请关闭",
            "dismiss the optional Android permission request": "暂不授权并返回牌局",
            "return to the game after the system settings detour": "返回游戏牌桌",
            "open app settings to clear the permission guidance": "确认后返回系统设置，再回到游戏大厅",
            "close the game hall announcement": "公告遮挡大厅，请关闭",
            "close the optional game hall promotion": "活动页遮挡大厅，请关闭",
            "select the chi option with the best shanten and draw capacity": "已识别全部吃牌组合，选择向听和后续进张更优的一组",
            "select the required bi group with the best shanten and draw capacity": "吃牌后需要继续比牌，选择向听和后续进张更优的一组",
            "wait for the current response tile animation to settle": "等待当前响应牌完整显示后再判断",
            "waiting for a stable complete remote PNG": "等待完整截图连续稳定后再判断",
        }
        return reasons.get(reason, reason)

    @staticmethod
    def _tile_name(code: str | None) -> str:
        if not code:
            return ""
        try:
            return parse(code).display_name
        except ValueError:
            return code

    def _set_cell(
        self, row: int, col: int, text: str,
        color: QColor, bold: bool, align: Qt.Alignment,
    ) -> None:
        item = QTableWidgetItem(text)
        item.setTextAlignment(align)
        item.setForeground(color)
        if bold:
            f = item.font()
            f.setBold(True)
            item.setFont(f)
            item.setBackground(_ROW_HIGHLIGHT)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        self._table.setItem(row, col, item)
