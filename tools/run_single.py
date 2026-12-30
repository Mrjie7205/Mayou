"""Start the one-phone control panel without loading any room automation."""

from __future__ import annotations

import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
)

from src.main import DARK_STYLESHEET
from src.state.game_state import GameState
from src.ui.main_window import MainWindow
from tools.adb.device_config import SINGLE_DEVICE_NAMES


class ConnectionDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mayou · 单账号连接")
        form = QFormLayout(self)
        self.target = QComboBox()
        self.target.addItems(SINGLE_DEVICE_NAMES)
        self.target.setCurrentText("V1-5")
        self.port = QLineEdit()
        self.port.setValidator(QIntValidator(1, 65535, self))
        self.port.setPlaceholderText("输入本次连接的本地端口")
        form.addRow("目标云手机", self.target)
        form.addRow("127.0.0.1", self.port)
        form.addRow(
            QLabel("请核对红手指当前端口和账号。连接后先观察，所有动作保持冻结。")
        )
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.connect_button = buttons.button(QDialogButtonBox.Ok)
        self.connect_button.setText("连接并观察")
        self.connect_button.setEnabled(False)
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.port.textChanged.connect(
            lambda: self.connect_button.setEnabled(self.endpoint() is not None)
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def endpoint(self):
        if not self.port.hasAcceptableInput():
            return None
        return self.target.currentText(), f"127.0.0.1:{int(self.port.text())}"


class SingleWindow(MainWindow):
    def __init__(self, session):
        self.session = session
        super().__init__(
            GameState.fresh(dealer="self"),
            runtime_dir=session.root,
            target=session.target,
        )
        self.setWindowTitle(f"Mayou · 单账号 · {session.target} · {session.serial}")
        bar = self.addToolBar("单账号控制")
        self.step = QPushButton("确认本次动作")
        self.step.clicked.connect(self._approve)
        bar.addWidget(self.step)
        self.control_status = QLabel()
        bar.addWidget(self.control_status)
        self._session_timer = QTimer(self)
        self._session_timer.timeout.connect(self._refresh_control)
        self._session_timer.start(150)
        self._refresh_control()

    def _approve(self):
        accepted = self.session.control.approve(self._displayed_live_state or {})
        self._set_status(
            "已授权当前动作一次" if accepted else "当前动作已失效，请等下一帧"
        )

    def _refresh_control(self):
        fault = self.session.error
        self.step.setEnabled(not fault and self._operation_mode == "step_confirm")
        self.control_status.setText("  " + (fault or self.session.control.message))
        if fault:
            self._mode_combo.setEnabled(False)
            self._pause_btn.setEnabled(False)

    def _change_operation_mode(self, index):
        self.session.control.cancel_approval()
        super()._change_operation_mode(index)

    def closeEvent(self, event):
        self.session.stop()
        super().closeEvent(event)


def main():
    from tools.adb.single_session import SingleSession

    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    dialog = ConnectionDialog()
    if dialog.exec() != QDialog.Accepted or not dialog.endpoint():
        return 0
    session = SingleSession(*dialog.endpoint())
    try:
        window = SingleWindow(session)
        window.show()
        session.start()
        return app.exec()
    except (OSError, RuntimeError, ValueError) as exc:
        QMessageBox.critical(None, "无法启动", str(exc))
        return 1
    finally:
        session.stop()


if __name__ == "__main__":
    raise SystemExit(main())
