"""屏幕区域适配面板（Sprint 0 占位 + 简易抓帧预览）。

按 docs/05 §左半边：
- 显示一个虚线参考框 + 目标尺寸提示
- 「抓帧预览」按钮 → 调用 mss 截图屏幕左半 → 缩略图显示
- 「保存适配」按钮 → 写 redfinger.json 配置（占位）
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class StablePreviewLabel(QLabel):
    """Aspect-fit a frame without letting its pixmap mutate layout hints."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._source_pixmap = QPixmap()
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

    def sizeHint(self) -> QSize:
        return QSize(640, 360)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 180)

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = QPixmap(pixmap)
        self._render_source()

    def clear_source_pixmap(self) -> None:
        self._source_pixmap = QPixmap()
        super().clear()

    def _render_source(self) -> None:
        if self._source_pixmap.isNull():
            return
        size = self.contentsRect().size()
        if size.width() <= 0 or size.height() <= 0:
            return
        super().setPixmap(self._source_pixmap.scaled(
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_source()


class CapturePanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        self._has_live_frame = False
        super().__init__("屏幕区域适配", parent)

        self._preview = StablePreviewLabel(
            "🎯 把红手指 PC 客户端拖到屏幕左半边\n"
            "    目标尺寸 1280 × 720（Sprint 0 实测后修订）\n\n"
            "（点 [抓帧预览] 测试截屏。\n"
            "  实际识别框叠加将在 Sprint 2 接入。）"
        )
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setFrameStyle(QFrame.Shape.Box | QFrame.Shadow.Plain)
        self._preview.setMinimumHeight(280)
        self._preview.setStyleSheet(
            "color: #888; background: #1e1e1e; border: 2px dashed #555;"
        )
        self._live_status = QLabel("等待实时画面")
        self._live_status.setWordWrap(True)
        self._live_status.setStyleSheet("color: #9e9e9e; padding: 2px 0;")

        self._capture_btn = QPushButton("抓帧预览")
        self._capture_btn.clicked.connect(self._on_capture)
        self._save_btn = QPushButton("保存适配")
        self._save_btn.clicked.connect(self._on_save)

        layout = QVBoxLayout(self)
        layout.addWidget(self._preview, 1)
        layout.addWidget(self._live_status)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self._capture_btn)
        btn_row.addWidget(self._save_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    def _on_capture(self) -> None:
        try:
            from src.capture.screen_grab import grab_primary_screen
            img = grab_primary_screen()
            h, w = img.shape[:2]
            half_w = w // 2
            half = img[:, :half_w]
            qimg = QImage(
                half.data, half_w, h, half.strides[0],
                QImage.Format.Format_BGR888,
            ).copy()
            self._preview.set_source_pixmap(QPixmap.fromImage(qimg))
        except Exception as e:
            self._preview.setText(f"截屏失败：{e}\n（请检查环境/权限）")

    def _on_save(self) -> None:
        # 适配保存待 Sprint 0/1 实做：通过 region_picker 流程 + 多次框选
        self._preview.setText("（保存适配功能待整合 region_picker 流程）")

    def update_live_frame(
        self,
        frame_path: str | None,
        *,
        target: str = "-",
        captured_at: str | None = None,
        status_text: str = "稳定截图",
        trusted: bool = True,
    ) -> None:
        if not frame_path:
            self.show_live_unavailable(target, "当前状态没有可验证截图", captured_at)
            return
        pix = QPixmap(frame_path)
        if pix.isNull():
            self.show_live_unavailable(target, "截图读取失败", captured_at)
            return
        self._preview.set_source_pixmap(pix)
        self._has_live_frame = True
        border = "#4caf50" if trusted else "#ffb74d"
        color = "#81c784" if trusted else "#ffb74d"
        self._preview.setStyleSheet(
            f"background: #1e1e1e; border: 2px solid {border};"
        )
        timestamp = f" | {captured_at}" if captured_at else ""
        self._live_status.setText(f"{target}{timestamp} | {status_text}")
        self._live_status.setStyleSheet(f"color: {color}; padding: 2px 0;")

    def show_live_unavailable(
        self,
        target: str,
        reason: str,
        captured_at: str | None = None,
    ) -> None:
        """Freeze the last complete frame and label it as non-live."""
        if self._has_live_frame:
            self._preview.setStyleSheet(
                "background: #1e1e1e; border: 2px dashed #ef9a9a;",
            )
        else:
            self._preview.clear_source_pixmap()
            self._preview.setText(
                f"{target}\n当前还没有可用的完整画面\n{reason}",
            )
            self._preview.setStyleSheet(
                "color: #bdbdbd; background: #1e1e1e; "
                "border: 2px dashed #666;",
            )
        timestamp = f" | {captured_at}" if captured_at else ""
        suffix = (
            "视频短断，保留最后完整帧，不参与新决策"
            if self._has_live_frame
            else "等待首个完整帧"
        )
        self._live_status.setText(f"{target}{timestamp} | {suffix}")
        self._live_status.setStyleSheet("color: #ef9a9a; padding: 2px 0;")
