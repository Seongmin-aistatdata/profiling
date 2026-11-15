"""Choose a normalized face-only area inside the selected video source."""
from PySide6.QtWidgets import QDialogButtonBox, QMessageBox, QPushButton

from .app import RegionDialog


class FaceRegionDialog(RegionDialog):
    def __init__(self, region, parent=None):
        super().__init__(parent, video_region=region)
        self.setWindowTitle('얼굴 분석 범위 지정')
        self.resize(960, 700)
        self.face_roi = None
        self.instructions.setText('주 피면담자의 머리 전체를 드래그하세요. 턱과 이마에 여백을 남기고 다른 인물과 자막은 제외하세요.')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('저장')
        reset = QPushButton('자동 탐색으로 변경')
        reset.clicked.connect(self.accept)
        self.actions.insertWidget(1, reset)

    def accept_region(self):
        if self._refreshing or self._frame_monitor is None:
            return
        bounds = dict(self._frame_bounds, left=0, top=0)
        try:
            area = self.canvas.physical_rect(bounds)
        except ValueError as exc:
            QMessageBox.information(self, '얼굴 범위', str(exc))
            return
        width, height = bounds['width'], bounds['height']
        self.face_roi = {'x': area['left']/width, 'y': area['top']/height,
                         'width': area['width']/width, 'height': area['height']/height}
        self.accept()

