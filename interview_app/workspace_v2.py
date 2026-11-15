"""Version 2 workspace: observation on the left, bilingual records on the right."""
import math
from PySide6.QtCore import QEvent, QPointF, QRegularExpression, QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QRegularExpressionValidator, QTextDocument, QTextOption, QValidator
from PySide6.QtWidgets import (QWidget,QDialog,QLabel,QLineEdit,QTextEdit,QPushButton,QVBoxLayout,QHBoxLayout,QFrame,
    QFormLayout,QComboBox,QSpinBox,QDoubleSpinBox,QCheckBox,QSplitter,QTabWidget,QHeaderView,
    QProgressBar,QSizePolicy,QDialogButtonBox,QAbstractSpinBox,QScrollArea,QBoxLayout,
    QStyle, QStyledItemDelegate, QStyleOptionViewItem)
from .config import DEFAULT_WHISPER_MODEL, minute_timestamp, parse_timestamp
from .scoring import ZOOM_LINE_COLOR

STYLE='''
QMainWindow,QDialog {background:#E8EDF3;}
QWidget {color:#20334D;font-family:'Malgun Gothic';font-size:12px;}
QFrame#card {background:white;border:1px solid #DDE5EF;border-radius:6px;}
QFrame#masthead {background:#152C46;border-radius:7px;}
QLabel#title {font-size:19px;font-weight:700;color:white;}
QLabel#brandCaption {color:#98B4D3;font-size:10px;}
QFrame#masthead QPushButton {background:#243D59;color:#E3ECF7;border:1px solid #3B526E;padding:6px 10px;}
QFrame#masthead QPushButton:hover {background:#355570;border-color:#7393B4;}
QLabel#muted {color:#6B7C92;}
QLabel#selectionDetail {background:#FFF0D6;color:#52320C;border:1px solid #D9B67D;border-radius:4px;padding:5px 8px;font-weight:bold;}
QLabel#value {font-size:17px;font-weight:700;color:#214B7D;}
QLabel#panelTitle {font-size:13px;font-weight:bold;color:#234562;}
QPushButton {background:white;border:1px solid #BACADC;border-radius:5px;padding:6px 10px;min-height:16px;}
QPushButton:hover {background:#EDF3FB;border-color:#7699C4;}
QPushButton:disabled {color:#98A6B7;background:#EDF1F6;}
QPushButton#primary {background:#234F81;color:white;border:1px solid #234F81;font-weight:bold;}
QPushButton#danger {background:#FFF3F2;color:#AA3232;border-color:#E4C9C5;}
QPushButton:checked {background:#E6EFFA;color:#174777;border-color:#9CB5D4;}
QLineEdit,QComboBox,QTextEdit {background:white;border:1px solid #D3DEEB;border-radius:5px;padding:7px;}
QTableWidget {background:white;alternate-background-color:#F4F7FB;font-size:13px;border:0;gridline-color:#E6ECF3;selection-background-color:#E9F1FC;selection-color:#123A68;}
QTableWidget::item {padding:6px 5px;}
QFrame#recordHeader {background:#DDE8F3;border:1px solid #CBD9E7;border-radius:6px;}
QLabel#captureSource {color:#694210;background:#FFF1D8;border:1px solid #EAC99A;border-radius:5px;padding:3px 8px;}
QFrame#workStatus {background:#FFF7EA;border:1px solid #EAD7B8;border-radius:5px;}
QLabel#workMode {color:#774813;font-weight:bold;}
QProgressBar#workProgress::chunk {background:#C38237;border-radius:3px;}
QFrame#recordActions {background:white;border:1px solid #C9D6E5;border-radius:5px;}
QHeaderView::section {background:#EDF2F8;color:#38516E;padding:8px;border:0;border-bottom:1px solid #DCE5EF;font-weight:bold;}
QTabWidget::pane {background:white;border:1px solid #C9D6E5;border-radius:4px;}
QTabBar::tab {padding:9px 9px;color:#61748D;background:#DFE7F1;border:0;margin-right:2px;}
QTabBar::tab:selected {color:#193F6C;font-weight:bold;background:white;border-top:3px solid #2587A4;padding-top:6px;}
QSplitter::handle {background:#CFD9E5;}
QTextEdit {selection-background-color:#D5E6F8;}
QScrollBar:vertical {background:#F3F6FA;width:11px;margin:0;border:0;}
QScrollBar::handle:vertical {background:#B5C6DA;min-height:35px;border-radius:5px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar:horizontal {background:#F3F6FA;height:11px;margin:0;}
QScrollBar::handle:horizontal {background:#B5C6DA;min-width:35px;border-radius:5px;}
QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal {width:0;}
QProgressBar {background:#E7EDF5;border:0;border-radius:3px;max-height:6px;}
QProgressBar::chunk {background:#408CAC;border-radius:3px;}
'''

SPEAKER_ROW_COLORS = {
    (True, False): QColor('#FCE6CF'),   # Manual role only
    (False, True): QColor('#FFF3BD'),   # Reference missing a manual role
    (True, True): QColor('#FCE8E9'),    # Manual role and reference
}


class TranscriptRowDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        selected = QStyle.StateFlag.State_Selected
        background = index.data(Qt.ItemDataRole.BackgroundRole)
        if option.state & selected and isinstance(background, QBrush):
            view = QStyleOptionViewItem(option)
            self.initStyleOption(view, index)
            view.state &= ~selected
            view.backgroundBrush = QBrush(background.color().darker(108))
            view.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, view, painter, view.widget)
        else:
            super().paint(painter, option, index)


class EventDescriptionDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        hint = super().sizeHint(option, index)
        if not index.data():
            return hint
        view = QStyleOptionViewItem(option)
        self.initStyleOption(view, index)
        # Account for the item's horizontal padding, text margins, and gridline.
        width = max(1, self.parent().columnWidth(index.column()) - 18)
        document = QTextDocument()
        document.setDocumentMargin(0)
        document.setDefaultFont(view.font)
        text_option = document.defaultTextOption()
        text_option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        document.setDefaultTextOption(text_option)
        document.setPlainText(view.text)
        document.setTextWidth(width)
        height = math.ceil(document.size().height()) + 14
        return QSize(hint.width(), max(hint.height(), height))


class MinuteSecondInput(QDoubleSpinBox):
    def __init__(self):
        super().__init__()
        self.time_validator = QRegularExpressionValidator(
            QRegularExpression(r'[0-9]+:[0-5]?[0-9](?:\.[0-9]{1,3})?'), self)
        self.setDecimals(3)
        self.setKeyboardTracking(False)

    def textFromValue(self, value):
        return minute_timestamp(value, decimals=3)

    def valueFromText(self, text):
        try:
            return parse_timestamp(text)
        except ValueError:
            return self.value()

    def validate(self, text, position):
        state, _, _ = self.time_validator.validate(text, position)
        if state == QValidator.State.Acceptable:
            try:
                value = parse_timestamp(text)
            except ValueError:
                return QValidator.State.Invalid, text, position
            if not self.minimum() <= value <= self.maximum():
                state = QValidator.State.Intermediate
        return state, text, position


def stepper(spin):
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
    spin.setMinimumSize(96, 32)
    spin.lineEdit().setStyleSheet('background:transparent;border:0;padding:0')
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    for text, action, name in [('-', spin.stepDown, '값 줄이기'), ('+', spin.stepUp, '값 늘리기')]:
        button = QPushButton(text)
        button.setAccessibleName(name)
        button.setFixedWidth(32)
        button.clicked.connect(action)
        row.addWidget(button)
        if text == '-':
            row.addWidget(spin, 1)
    spin.stepper_holder=holder
    return holder

class Masthead(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName('masthead')
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.brand = QWidget()
        self.commands = QWidget()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 12, 10)
        layout.addWidget(self.brand, 1)
        layout.addWidget(self.commands, 0, Qt.AlignmentFlag.AlignRight)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        layout = self.layout()
        margins = layout.contentsMargins()
        aligned_width = (self.brand.sizeHint().width() + self.commands.sizeHint().width()
                         + margins.left() + margins.right() + layout.spacing())
        direction = QBoxLayout.Direction.LeftToRight if self.width() >= aligned_width else QBoxLayout.Direction.TopToBottom
        if direction != layout.direction():
            layout.setDirection(direction)


def build_workspace(w):
    w.setWindowTitle('수사면담 분석 스튜디오 2.0');w.resize(1680,980);w.setMinimumSize(1100,720)
    central=QWidget();w.setCentralWidget(central);root=QVBoxLayout(central);root.setContentsMargins(10,9,10,6);root.setSpacing(7)
    masthead = Masthead()
    brand = QHBoxLayout(masthead.brand)
    brand.setContentsMargins(0, 0, 0, 0)
    title=QLabel('수사면담 분석 스튜디오');title.setObjectName('title');brand.addWidget(title)
    brand.addSpacing(9);version=QLabel('2.0  /  INTERVIEW ANALYSIS');version.setObjectName('brandCaption');brand.addWidget(version)
    brand.addWidget(w.button('튜토리얼 열기', w.show_tutorial))
    brand.addStretch()
    top = QHBoxLayout(masthead.commands)
    top.setContentsMargins(0, 0, 0, 0)
    w.analysis_browser_button = w.button('분석용 창 열기', w.open_analysis_window)
    top.addWidget(w.analysis_browser_button)
    w.choose_session_button = w.button('다른 세션 열기', w.choose_session)
    w.choose_session_button.setToolTip('저장된 세션을 불러와 전사 검토와 후속 작업을 이어갑니다.')
    top.addWidget(w.choose_session_button)
    w.new_session_button = w.button('새 세션 시작', w.new_session)
    top.addWidget(w.new_session_button)
    for text,action in [('분석 설정',w.show_analysis_settings),('보고서 설정',w.show_report_settings),('AI 모델 사용 설정',w.show_ai_settings)]:top.addWidget(w.button(text,action))
    root.addWidget(masthead)
    bar=QHBoxLayout();w.start_button=w.button('분석 시작',w.start,'primary');w.pause_button=w.button('일시정지',w.pause);w.resume_button=w.button('분석 재개',w.resume_analysis);w.stop_button=w.button('분석 종료',w.stop,'danger')
    w.pause_button.setEnabled(False);w.resume_button.setEnabled(False);w.stop_button.setEnabled(False)
    w.region_button=w.button('영상 영역 선택',w.choose_region);w.face_check_button=w.button('측정 점검',w.check_face)
    w.restart_button = w.button('분석 초기화', w.reset_analysis)
    w.restart_button.setEnabled(False)
    w.restart_button.setToolTip('현재 분석을 중단하고 시작 화면으로 돌아갑니다. PDF를 생성하지 않습니다.')
    for b in (w.start_button,w.pause_button,w.resume_button,w.stop_button,w.restart_button,w.region_button,w.face_check_button):bar.addWidget(b)
    w.video_model_button = w.button('영상·음성 모델 준비', w.prepare_models)
    bar.addWidget(w.video_model_button)
    bar.addStretch()
    w.continue_asr_button = w.button('전사 계속', w.resume_transcription)
    w.continue_asr_button.hide()
    bar.addWidget(w.continue_asr_button)
    w.kill_button = w.button('작업 중단', w.cancel_active_work, 'danger')
    w.kill_button.setEnabled(False)
    bar.addWidget(w.kill_button)
    w.reset_button = w.button('기준선 재수집', w.reset_baseline)
    w.reset_button.setToolTip('지금부터 새 기준선을 수집합니다. 이후 점수는 새 기준선으로 계산되며 이전 기록은 보존됩니다.')
    w.reset_button.setEnabled(False)
    bar.addWidget(w.reset_button)
    source_time = w.button('원본 시간 매핑', w.set_source_time)
    source_time.setToolTip('원본 재생 위치를 옮겼다면 분석을 일시정지한 뒤 현재 원본 시각을 입력하세요. '
                           '이 시각을 현재 캡처 시간과 연결하고 새 기준선을 수집합니다.')
    bar.addWidget(source_time)
    root.addLayout(bar)
    w.playback_guide = QLabel()
    w.playback_guide.setWordWrap(True)
    w.playback_guide.setStyleSheet('background:#E0EDF9;color:#194574;padding:7px 10px;font-weight:700;')
    w.playback_guide.hide()
    root.addWidget(w.playback_guide)
    cards=QHBoxLayout();w.stats={}
    for key,name,value in [('elapsed','분석 경과시간','00:00:00'),('quality','얼굴 검출 상태','대기'),('speech','전사 / 한국어 번역','0 / 0')]:
        card=w.card();box=QHBoxLayout(card);box.setContentsMargins(12,5,12,5);label=QLabel(name);label.setObjectName('muted');box.addWidget(label);box.addStretch()
        label=QLabel(value);label.setObjectName('value');box.addWidget(label);cards.addWidget(card);w.stats[key]=label
    root.addLayout(cards)
    # Input settings are reachable in a dialog and do not take record space.
    w.input_panel=QWidget();side=QVBoxLayout(w.input_panel);form=QFormLayout();form.setSpacing(12)
    w.source = QLineEdit()
    w.region_label=QLabel('선택된 영역 없음');w.region_label.setWordWrap(True);form.addRow('영상 출처',w.source);form.addRow('캡처 범위',w.region_label)
    w.with_audio=QCheckBox('재생음 녹음 · 분석 종료 후 전사');w.with_audio.setChecked(True);form.addRow('',w.with_audio)
    w.audio_source = QComboBox()
    w.audio_source.addItem('선택한 앱의 재생음 우선', 'process')
    w.audio_source.addItem('재생 장치의 전체 소리', 'endpoint')
    w.audio_source.setToolTip('앱 모드는 선택한 창의 Windows 프로세스와 자식 프로세스의 소리를 녹음합니다. 같은 앱에서 공유하는 탭은 함께 들릴 수 있습니다.')
    form.addRow('녹음 소스', w.audio_source)
    w.audio_devices = QComboBox()
    w.audio_devices.addItem('Windows 기본 재생 장치 · 자동', {'default': True})
    form.addRow('재생음 장치', w.audio_devices)
    form.addRow('', w.button('장치 새로고침', w.refresh_audio))
    w.language=QComboBox();w.language.addItem('영어','en');w.language.addItem('한국어','ko');w.language.addItem('자동 감지','')
    w.model=QComboBox();w.model.addItems([DEFAULT_WHISPER_MODEL, 'base', 'tiny']);w.device=QComboBox();w.device.addItem('CPU · INT8','cpu');w.device.addItem('NVIDIA GPU · INT8','cuda');w.device.addItem('자동 · GPU 우선','auto')
    w.fps = QComboBox()
    for fps in range(4, 31):
        w.fps.addItem(f'{fps} FPS', fps)
    w.fps.setCurrentIndex(w.fps.findData(8))
    w.fps.setAccessibleName('목표 분석 FPS')
    w.baseline_seconds=QSpinBox();w.baseline_seconds.setRange(15,300);w.baseline_seconds.setValue(30);w.baseline_seconds.setSuffix(' 초')
    w.threshold=QDoubleSpinBox();w.threshold.setRange(.5,15);w.threshold.setSingleStep(.25);w.threshold.setValue(2.5)
    w.source_offset=QLineEdit('00:00:00')
    for label, field in [('전사 언어', w.language), ('종료 후 Whisper 모델', w.model),
                         ('전사 장치', w.device), ('목표 분석 FPS', w.fps)]:
        form.addRow(label, field)
    settings_with_help = [
        ('기준 구간', stepper(w.baseline_seconds),
         '유효 표본이 들어오기 시작한 시점부터 개인 기준선을 만들기 위해 수집하는 최소 시간입니다. '
         '표본이 부족한 항목은 더 수집합니다.'),
        ('변화 임계값', stepper(w.threshold),
         '지속적인 변화를 주요 변화 후보로 잡는 점수 기준입니다. 값을 높이면 더 큰 변화 위주로 표시됩니다.'),
        ('원본 시작 위치', w.source_offset,
         '캡처 00:00:00에 해당하는 원본 재생 시각입니다. 원본 5분 지점에서 분석을 시작한다면 00:05:00을 입력하세요.'),
    ]
    for label, field, help_text in settings_with_help:
        name = QLabel(label)
        name.setToolTip(help_text)
        field.setToolTip(help_text)
        form.addRow(name, field)
    side.addLayout(form)
    hint=QLabel('영상은 1배속으로 재생하세요. 캡처할 창을 열어 두고 영상 탭을 유지하세요.\n영상 탐색 시 분석도 일시정지하고 원본 시간을 다시 지정하세요.');hint.setWordWrap(True);hint.setObjectName('muted');side.addWidget(hint);side.addStretch()
    w.analysis_dialog=QDialog(w);w.analysis_dialog.setWindowTitle('입력 및 분석 설정');w.analysis_dialog.resize(550,710)
    layout=QVBoxLayout(w.analysis_dialog);scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(w.input_panel);layout.addWidget(scroll)
    close=QPushButton('닫기');close.clicked.connect(w.analysis_dialog.accept);layout.addWidget(close)
    body=QSplitter(Qt.Orientation.Horizontal);body.setHandleWidth(5);body.setChildrenCollapsible(False);w.workspace_splitter=body;root.addWidget(body,1)
    left=QWidget();mid=QVBoxLayout(left);mid.setContentsMargins(0,0,0,0);mid.setSpacing(5)
    observation_header=QHBoxLayout();label=QLabel('영상 관측');label.setObjectName('panelTitle');observation_header.addWidget(label)
    w.capture_source = QLabel('분석 소스 미선택')
    w.capture_source.setTextFormat(Qt.TextFormat.PlainText)
    w.capture_source.setObjectName('captureSource')
    w.capture_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    observation_header.addWidget(w.capture_source, 1)
    mid.addLayout(observation_header)
    visual=QSplitter(Qt.Orientation.Vertical);visual.setChildrenCollapsible(False);visual.setHandleWidth(5);w.visual_splitter=visual;mid.addWidget(visual,1)
    w.preview=QLabel('영상 영역을 선택하고 측정 점검을 실행하세요.');w.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);w.preview.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
    w.preview.setMinimumHeight(240);w.preview.installEventFilter(w);w.preview.setStyleSheet('background:#101E30;color:#9AB2CE;border:1px solid #243E5C;border-radius:5px;');visual.addWidget(w.preview)
    graph_panel=QWidget();graph_layout=QVBoxLayout(graph_panel);graph_layout.setContentsMargins(0,0,0,0);graph_layout.setSpacing(3)
    graph_row=QHBoxLayout();graph_row.setSpacing(5)
    w.graph_metric=QComboBox()
    for label,key in [('기준선 대비 변화','score'),('고개 좌우 방향 (세부점)','head_yaw'),('고개 상하 방향 (세부점)','head_pitch'),('고개 좌우 방향 (부분 검출)','yunet_yaw'),('고개 상하 방향 (부분 검출)','yunet_pitch'),('입 벌림 계수','jaw'),('상체 중심 위치','torso_x')]:w.graph_metric.addItem(label,key)
    graph_row.addWidget(w.graph_metric)
    w.graph_live = QCheckBox('최신 구간 추적')
    w.graph_live.setToolTip('확대 폭을 유지하면서 최신 분석 시각을 따라갑니다. 끄면 마우스로 구간을 이동할 수 있습니다.')
    graph_row.addWidget(w.graph_live)
    w.graph_live.toggled.connect(w.graph_live_changed)
    gap_legend = QLabel('━ 미측정 연결')
    gap_legend.setStyleSheet('color:#AB3849;')
    gap_legend.setToolTip('양쪽 측정값을 잇는 직선입니다. 미측정 시간의 값은 기록되지 않습니다.')
    graph_row.addWidget(gap_legend)
    zoom_legend = QLabel('━ 줌 인/줌 아웃')
    zoom_legend.setStyleSheet(f'color:{ZOOM_LINE_COLOR};')
    zoom_legend.setToolTip('줌으로 제외한 구간입니다. 선은 양쪽 측정값을 연결합니다.')
    graph_row.addWidget(zoom_legend)
    graph_row.addStretch();w.capture_rate=QLabel('');graph_row.addWidget(w.capture_rate);graph_row.addWidget(w.button('전체 보기',w.fit_graph));graph_layout.addLayout(graph_row)
    w.graph_placeholder = QLabel('그래프 준비 중…', alignment=Qt.AlignmentFlag.AlignCenter)
    w.graph_placeholder.setMinimumHeight(160)
    w.graph_placeholder.setStyleSheet('background:#FAFCFF;')
    w.graph_layout = graph_layout
    w.baseline_indicator = QLabel()
    w.baseline_indicator.setObjectName('captureSource')
    w.baseline_indicator.hide()
    graph_layout.addWidget(w.baseline_indicator)
    graph_layout.addWidget(w.graph_placeholder, 1)
    w.graph_metric.currentIndexChanged.connect(w.graph_changed)
    visual.addWidget(graph_panel);visual.setSizes([445,285])
    body.addWidget(left)
    right=QWidget();rl=QVBoxLayout(right);rl.setContentsMargins(3,0,0,0);rl.setSpacing(5)
    record_island = QFrame()
    record_island.setObjectName('recordHeader')
    island_layout = QVBoxLayout(record_island)
    island_layout.setContentsMargins(7, 5, 7, 5)
    activity = QFrame()
    activity.setObjectName('workStatus')
    status_layout = QVBoxLayout(activity)
    status_layout.setContentsMargins(8, 4, 8, 4)
    status_layout.setSpacing(2)
    w.work_mode = QLabel('대기')
    w.work_mode.setObjectName('workMode')
    w.work_detail = QLabel()
    w.work_detail.setObjectName('muted')
    w.work_detail.setWordWrap(True)
    w.status_label = QLabel('준비')
    w.status_label.setTextFormat(Qt.TextFormat.PlainText)
    w.status_label.setWordWrap(True)
    w.status_label.setStyleSheet('color:#754517;')
    w.work_progress = QProgressBar()
    w.work_progress.setObjectName('workProgress')
    w.work_progress.setTextVisible(False)
    w.work_progress.setAccessibleName('현재 작업 진행률')
    w.audio_status_label = QLabel('오디오 입력 · 대기\n오디오 저장 · 대기')
    w.audio_status_label.setWordWrap(True)
    for widget in (w.work_mode, w.work_detail, w.work_progress, w.audio_status_label, w.status_label):
        status_layout.addWidget(widget)
    status_scroll = QScrollArea()
    status_scroll.setWidgetResizable(True)
    status_scroll.setFrameShape(QFrame.Shape.NoFrame)
    status_scroll.setFixedHeight(130)
    status_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    status_scroll.setWidget(activity)
    island_layout.addWidget(status_scroll)
    row_title = QLabel('행 이동')
    row_title.setObjectName('panelTitle')
    island_layout.addWidget(row_title)
    nav=QHBoxLayout();nav.setSpacing(4)
    w.record_navigation = []
    for text, direction in [('처음', 'first'), ('이전', -1), ('다음', 1)]:
        button = w.button(text, lambda checked=False, d=direction: w.navigate_transcript(d))
        w.record_navigation.append(button)
        nav.addWidget(button)
    nav.addStretch()
    island_layout.addLayout(nav)
    w.reference_input = QLineEdit()
    w.reference_input.setPlaceholderText('대화 #12 또는 행동 #3')
    w.reference_input.setAccessibleName('주석 번호 검색')
    w.reference_input.setMaxLength(32)
    w.reference_input.returnPressed.connect(w.jump_to_reference)
    reference_timer = QTimer(w.reference_input)
    reference_timer.setSingleShot(True)
    reference_timer.setInterval(450)
    def schedule_reference(text):
        if QRegularExpression(r'^\s*(대화|행동)\s*#\s*[0-9]+\s*$').match(text).hasMatch():
            reference_timer.start()
        else:
            reference_timer.stop()
    w.reference_input.textEdited.connect(schedule_reference)
    w.reference_input.returnPressed.connect(reference_timer.stop)
    reference_timer.timeout.connect(w.jump_to_reference)
    search = QHBoxLayout()
    search.addWidget(w.reference_input, 1)
    jump_button = w.button('이동', w.jump_to_reference)
    w.record_navigation.extend((w.reference_input, jump_button))
    search.addWidget(jump_button)
    island_layout.addLayout(search)
    rl.addWidget(record_island)
    w.tabs=QTabWidget();rl.addWidget(w.tabs,1)
    w.transcript_table = w.table(['대화 / 캡처 구간', '화자 / 원문 / 번역 / 확인 사항'])
    w.transcript_table.setItemDelegate(TranscriptRowDelegate(w.transcript_table))
    header = w.transcript_table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
    header.setMinimumSectionSize(85)
    w.transcript_table.setColumnWidth(0, 186)
    header.setToolTip('대화 / 캡처 구간 열의 오른쪽 경계를 드래그하여 너비를 조정합니다.')
    row_resize = QTimer(w.transcript_table)
    row_resize.setSingleShot(True)
    row_resize.setInterval(150)
    header.sectionResized.connect(lambda *_: row_resize.start())
    row_resize.timeout.connect(w.transcript_table.resizeRowsToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    w.tabs.addTab(w.transcript_table, '시간대별 전사')
    w.transcript_table.itemSelectionChanged.connect(w.select_transcript)
    w.transcript_table.cellDoubleClicked.connect(w.edit_transcript)
    w.speaker_review_table = w.table(['대화 / 캡처 구간', '화자 / 원문 / 확인 사항'])
    w.speaker_review_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    w.speaker_review_table.cellDoubleClicked.connect(lambda *_: w.assign_manual_speaker())
    w.tabs.addTab(w.speaker_review_table, '역할 확인 필요')
    w.events_table = w.table(['변화 구간', '최고점', '변화 설명'])
    w.events_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
    w.events_table.setItemDelegateForColumn(2, EventDescriptionDelegate(w.events_table))
    w.events_table.itemSelectionChanged.connect(w.select_event)
    w.tabs.addTab(w.events_table, '주요 변화')
    w.gpt_box=QTextEdit();w.gpt_box.setReadOnly(True);w.gpt_box.setPlainText('분석 종료 후 AI 검토의견 작성을 실행하세요.\n전사·관찰 근거를 포함한 의견을 보고서 양식에 반영합니다.');w.tabs.addTab(w.gpt_box,'AI 의견')
    w.voice_table = w.table(['캡처 구간', '음량 RMS', '음높이 Hz', '변동 Hz'])
    w.voice_table.cellClicked.connect(w.select_voice)
    w.tabs.addTab(w.voice_table, '음성')
    w.log_box=QTextEdit();w.log_box.setReadOnly(True);w.tabs.addTab(w.log_box,'로그')
    w.detail=QLabel('분석 종료 후 자동 전사 · 원본과 대조 후 확정하세요.');w.detail.setObjectName('selectionDetail');w.detail.setMinimumHeight(26);rl.addWidget(w.detail)
    actions=QFrame();actions.setObjectName('recordActions');al=QVBoxLayout(actions);al.setContentsMargins(9,8,9,8);al.setSpacing(6)
    w.speaker_denoise_input = QCheckBox('화자 분리 전 잡음 제거')
    w.speaker_denoise_input.setChecked(True)
    w.speaker_denoise_input.setToolTip('끄면 저장된 원음으로 화자 분리를 다시 비교할 수 있습니다.')
    options_row = QHBoxLayout()
    options_row.addWidget(w.speaker_denoise_input)
    w.speaker_options_button = w.button('화자 분리 설정', w.edit_speaker_options)
    options_row.addWidget(w.speaker_options_button)
    options_row.addStretch()
    w.speaker_correction_button = w.button('AI 화자 분리 교정', w.run_speaker_correction)
    w.speaker_correction_button.setToolTip('저장된 화자 분리 결과를 전사 문맥으로 검토합니다.')
    options_row.addWidget(w.speaker_correction_button)
    options_row.addStretch()
    w.current_session_folder_button = w.button('현재 세션 폴더 열기', w.open_folder)
    options_row.addWidget(w.current_session_folder_button)
    al.addLayout(options_row)
    row = QHBoxLayout()
    row.setSpacing(6)
    w.translate_button = w.button('한국어 번역 실행', w.run_translation)
    row.addWidget(w.translate_button, 1)
    w.gpt_button = w.button('AI 검토의견 작성', w.run_ai, 'primary')
    row.addWidget(w.gpt_button, 1)
    al.addLayout(row)
    w.speaker_button = w.button('화자 분리 실행', w.run_speaker_diarization)
    w.speaker_button.setEnabled(False)
    from .diarization import MAX_SPEAKERS

    w.speaker_count_input = QLineEdit()
    w.speaker_count_input.setPlaceholderText('자동')
    w.speaker_count_input.setAccessibleName('화자 수')
    w.speaker_count_input.setFixedWidth(66)
    w.speaker_count_input.setAlignment(Qt.AlignmentFlag.AlignCenter)
    digits = len(str(MAX_SPEAKERS))
    w.speaker_count_input.setValidator(QRegularExpressionValidator(
        QRegularExpression(f'[0-9]{{0,{digits}}}'), w.speaker_count_input))
    w.speaker_count_input.setToolTip(f'1~{MAX_SPEAKERS}명을 입력하세요. 빈칸 또는 0은 자동 추정입니다.')
    label = QLabel('화자 수')
    label.setBuddy(w.speaker_count_input)
    row.insertWidget(0, label)
    speaker_count = QWidget()
    counter = QHBoxLayout(speaker_count)
    counter.setContentsMargins(0, 0, 0, 0)
    counter.setSpacing(2)
    counter.addWidget(w.speaker_count_input)
    steps = QVBoxLayout()
    steps.setSpacing(1)
    def step_speaker_count(delta):
        value = int(w.speaker_count_input.text() or '0')
        value = max(0, min(MAX_SPEAKERS, value + delta))
        w.speaker_count_input.setText(str(value) if value else '')

    for sign, delta, name in (('+', 1, '화자 수 늘리기'), ('-', -1, '화자 수 줄이기')):
        button = w.button(sign, lambda checked=False, step=delta: step_speaker_count(step))
        button.setAccessibleName(name)
        button.setFixedSize(28, 20)
        button.setStyleSheet('padding:0;min-height:0;')
        steps.addWidget(button)
    counter.addLayout(steps)
    w.speaker_count_control = speaker_count
    row.insertWidget(1, speaker_count)
    row.insertWidget(2, w.speaker_button, 1)
    row=QHBoxLayout();row.setSpacing(6);w.speaker_manual_button=w.button('화자 수동 지정',w.assign_manual_speaker);row.addWidget(w.speaker_manual_button,1);w.report_button=w.button('PDF 작성',w.make_report);row.addWidget(w.report_button,1);w.open_pdf_button=w.button('PDF 열기',w.open_pdf);row.addWidget(w.open_pdf_button,1)
    al.addLayout(row)
    rl.addWidget(actions)
    right.setMinimumWidth(max(410, actions.sizeHint().width() + rl.contentsMargins().left()))
    body.addWidget(right);body.setSizes([1010,620]);body.setStretchFactor(0,3);body.setStretchFactor(1,2)
    # Legacy bookmarks remain stored, but no memo/role/export controls are exposed.
    w.bookmarks_table=w.table(['시간','유형','메모']);w.bookmarks_table.hide()


def build_plot(w, pg):
    pg.setConfigOptions(antialias=True)
    class AnalysisPlot(pg.PlotWidget):
        def __init__(self):
            super().__init__(background='#FAFCFF')
            self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents)
            self.viewport().grabGesture(Qt.GestureType.PinchGesture)
            self.getViewBox().sigRangeChangedManually.connect(w.graph_pan_started)
            self.setToolTip('Ctrl + 휠 또는 터치패드 핀치로 확대·축소')

        def zoom(self, position, scale):
            view = self.getViewBox()
            scene = self.mapToScene(position.toPoint())
            if not view.sceneBoundingRect().contains(scene):
                return False
            if not math.isfinite(scale) or scale <= 0.:
                return False
            zoom = min(2., max(.5, scale))
            center = view.mapSceneToView(scene)
            current = view.viewRange()[0]
            if .05 <= (current[1] - current[0]) / zoom <= max(100., 4 * w.duration):
                w.graph_full_range = False
                view.scaleBy((1. / zoom, 1.), center=center)
            return True

        def viewportEvent(self, event):
            kind = event.type()
            if kind == QEvent.Type.Wheel:
                if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    event.ignore()
                    return False
                delta = event.angleDelta().y() or event.pixelDelta().y()
                if delta and self.zoom(event.position(), math.exp(max(-4., min(4., delta / 600)))):
                    event.accept()
                    return True
            elif kind == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                if self.zoom(event.position(), 1. + event.value()):
                    event.accept()
                    return True
            elif kind == QEvent.Type.Gesture:
                pinch = event.gesture(Qt.GestureType.PinchGesture)
                if pinch is not None:
                    position = self.viewport().mapFromGlobal(pinch.centerPoint().toPoint())
                    scale = pinch.scaleFactor() / (pinch.lastScaleFactor() or 1.)
                    if self.zoom(QPointF(position), scale):
                        event.accept(pinch)
                        return True
            return super().viewportEvent(event)

    w.plot = AnalysisPlot()
    w.plot.setMinimumHeight(160)
    w.plot.showGrid(x=True, y=True, alpha=.13)
    w.plot.setLabel('bottom', '캡처 활성 경과시간', units='s')
    w.missing_line = pg.PlotDataItem(pen=pg.mkPen('#C43448', width=2), connect='pairs')
    w.plot.addItem(w.missing_line, ignoreBounds=True)
    w.zoom_line = pg.PlotDataItem(pen=pg.mkPen(ZOOM_LINE_COLOR, width=2), connect='pairs')
    w.plot.addItem(w.zoom_line, ignoreBounds=True)
    w.plot.getViewBox().sigYRangeChanged.connect(w.update_missing_line)
    w.plot.getViewBox().sigXRangeChanged.connect(w.graph_x_changed)
    w.curve = w.plot.plot(pen=pg.mkPen('#285B90', width=2), connect='finite')
    w.graph_points = w.plot.plot(pen=None, symbol='o', symbolSize=5, symbolPen=None, symbolBrush='#285B90')
    w.limit_line = pg.InfiniteLine(pos=w.graph_threshold, angle=0, pen=pg.mkPen('#AF7B37', width=1, style=Qt.PenStyle.DashLine))
    w.plot.addItem(w.limit_line)
    w.cursor = pg.InfiniteLine(pos=w.graph_cursor, angle=90, pen=pg.mkPen('#358B93', width=1))
    w.plot.addItem(w.cursor)
    w.graph_empty = pg.TextItem(color='#627389', anchor=(.5,.5))
    w.plot.addItem(w.graph_empty)
    w.graph_placeholder.hide()
    w.graph_layout.removeWidget(w.graph_placeholder)
    w.graph_placeholder.deleteLater()
    w.graph_layout.insertWidget(1, w.plot, 1)
    w.update_graph()


def edit_report_fields(w):
    dialog=QDialog(w);dialog.setWindowTitle('보고서 작성 정보');dialog.resize(570,440);layout=QVBoxLayout(dialog);form=QFormLayout();fields={}
    current=w.session.meta().get('report_fields',w.report_fields) if w.session else w.report_fields
    entries=[('case_name','사건명(죄명)','',60),('case_number','사건번호','',60),
             ('agency','담당관서','',60),('requested_at','의뢰일시','',32),
             ('case_overview','사건개요','',180),('request_details','의뢰사항','',180),
             ('organization','작성 소속','수사분석지원시스템',60),('classification','보안','내부검토',16)]
    for key,label,default,limit in entries:
        field=QLineEdit(current.get(key,default));field.setMaxLength(limit);fields[key]=field;form.addRow(label,field)
    fields['case_name'].setPlaceholderText('비워 두면 미입력으로 표시합니다.')
    fields['request_details'].setPlaceholderText('비워 두면 자료수집으로 표시합니다.')
    layout.addLayout(form);layout.addWidget(QLabel('검토 담당자란은 출력 시 비워 둡니다.'))
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
    if dialog.exec()==QDialog.DialogCode.Accepted:
        w.report_fields={**current, **{key:field.text().strip() for key,field in fields.items()}}
        if w.session:w.session.set_meta('report_fields',w.report_fields)
        w.save_settings();w.status('보고서 작성 정보 저장 · 보고서 갱신 시 반영합니다.')
    dialog.deleteLater()
