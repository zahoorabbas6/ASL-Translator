import sys
from PySide6.QtCore import Qt, Slot, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QProgressBar,
    QSizePolicy,
    QGraphicsDropShadowEffect,
)

from maingui3 import CameraThread


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("ASL VoiceBridge")
        self.resize(1500, 900)
        self.setMinimumSize(1050, 680)

        self._last_image = None
        self._last_data = {}
        self._accent_timer = 0

        self.setStyleSheet(self.stylesheet())
        self.build_ui()

        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self.update_frame)
        self.camera_thread.camera_error.connect(self.show_camera_error)
        self.camera_thread.start()

        # Keeps the UI feeling alive even when the camera temporarily
        # stops producing frames.
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.refresh_clock)
        self.ui_timer.start(1000)

    # ============================================================
    # UI BUILD
    # ============================================================

    def build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        outer.addWidget(self.build_header())

        workspace = QHBoxLayout()
        workspace.setSpacing(12)

        workspace.addWidget(self.build_sidebar())
        workspace.addWidget(self.build_camera_panel(), 7)
        workspace.addWidget(self.build_intelligence_panel(), 3)

        outer.addLayout(workspace, 1)
        outer.addWidget(self.build_footer())

    # ============================================================
    # HEADER
    # ============================================================

    def build_header(self):
        frame = QFrame()
        frame.setObjectName("header")

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        logo = QLabel("V")
        logo.setObjectName("logo")
        logo.setAlignment(Qt.AlignCenter)
        layout.addWidget(logo)

        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)

        brand = QLabel("VOICEBRIDGE")
        brand.setObjectName("brand")

        subtitle = QLabel("AI SIGN LANGUAGE • REAL-TIME INTERFACE")
        subtitle.setObjectName("brandSub")

        brand_box.addWidget(brand)
        brand_box.addWidget(subtitle)
        layout.addLayout(brand_box)

        layout.addSpacing(20)

        for text, active in (
            ("01  VISION", True),
            ("02  TRANSLATE", False),
            ("03  VOICE", False),
        ):
            item = QLabel(text)
            item.setObjectName("navItem")
            item.setProperty("active", active)
            layout.addWidget(item)

        layout.addStretch()

        self.header_fps = QLabel("00 FPS")
        self.header_fps.setObjectName("headerMetric")
        layout.addWidget(self.header_fps)

        self.camera_status = QLabel("●  CAMERA ONLINE")
        self.camera_status.setObjectName("onlineBadge")
        layout.addWidget(self.camera_status)

        self.engine_status = QLabel("●  AI ENGINE ONLINE")
        self.engine_status.setObjectName("engineBadge")
        layout.addWidget(self.engine_status)

        return frame

    # ============================================================
    # SIDEBAR
    # ============================================================

    def build_sidebar(self):
        rail = QFrame()
        rail.setObjectName("sidebar")
        rail.setMinimumWidth(58)
        rail.setMaximumWidth(58)

        layout = QVBoxLayout(rail)
        layout.setContentsMargins(7, 10, 7, 10)
        layout.setSpacing(8)

 #       buttons = [
 #           ("⌂", "Home"),
  #          ("◉", "Vision"),
   #         ("✦", "AI Engine"),
    #        ("▣", "Translation"),
     #       ("♬", "Voice"),
      #  ]

#        for icon, tip in buttons:
#            b = QPushButton(icon)
#            b.setToolTip(tip)
#            b.setObjectName("railButton")
#            layout.addWidget(b)

        layout.addStretch()

        info = QPushButton("i")
        info.setToolTip("About VoiceBridge")
        info.setObjectName("railButton")
        layout.addWidget(info)

        settings = QPushButton("⚙")
        settings.setToolTip("Settings")
        settings.setObjectName("railButton")
        layout.addWidget(settings)

        return rail

    # ============================================================
    # CAMERA PANEL
    # ============================================================

    def build_camera_panel(self):
        panel = QFrame()
        panel.setObjectName("cameraPanel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(9)

        header = QHBoxLayout()

        title_box = QVBoxLayout()
        title_box.setSpacing(0)

        title = QLabel("VISION STUDIO")
        title.setObjectName("sectionTitle")

        sub = QLabel("LIVE CAMERA • HAND LANDMARK ANALYSIS")
        sub.setObjectName("sectionSub")

        title_box.addWidget(title)
        title_box.addWidget(sub)

        header.addLayout(title_box)
        header.addStretch()

        self.tracking_badge = QLabel("● WAITING")
        self.tracking_badge.setObjectName("trackingBadge")
        header.addWidget(self.tracking_badge)

        layout.addLayout(header)

        stage = QFrame()
        stage.setObjectName("cameraStage")

        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(2, 2, 2, 2)

        self.video_label = QLabel()
        self.video_label.setObjectName("video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(0, 0)
        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )
        self.video_label.setText("INITIALIZING CAMERA…")

        stage_layout.addWidget(self.video_label)

        layout.addWidget(stage, 1)

        hud = QHBoxLayout()
        hud.setContentsMargins(4, 0, 4, 0)

        self.hud_left = QLabel("● TRACKING STANDBY")
        self.hud_left.setObjectName("hudAccent")

        self.hud_hands = QLabel("HANDS  0")
        self.hud_hands.setObjectName("hudText")

        self.hud_fps = QLabel("FPS  00")
        self.hud_fps.setObjectName("hudText")

        self.hud_resolution = QLabel("LIVE")
        self.hud_resolution.setObjectName("hudText")

        hud.addWidget(self.hud_left)
        hud.addSpacing(14)
        hud.addWidget(self.hud_hands)
        hud.addStretch()
        hud.addWidget(self.hud_resolution)
        hud.addSpacing(14)
        hud.addWidget(self.hud_fps)

        layout.addLayout(hud)

        metrics = QGridLayout()
        metrics.setSpacing(7)

        self.metric_widgets = {}

        metric_data = [
            ("MODEL", "MLP-ASL"),
            ("TRACKER", "MEDIAPIPE"),
            ("RUNTIME", "ONNX"),
            ("MODE", "REAL-TIME"),
        ]

        for i, (name, value) in enumerate(metric_data):
            card = QFrame()
            card.setObjectName("metricCard")

            box = QVBoxLayout(card)
            box.setContentsMargins(10, 7, 10, 7)
            box.setSpacing(1)

            name_label = QLabel(name)
            name_label.setObjectName("metricName")

            value_label = QLabel(value)
            value_label.setObjectName("metricValue")

            box.addWidget(name_label)
            box.addWidget(value_label)

            metrics.addWidget(card, 0, i)
            self.metric_widgets[name] = value_label

        layout.addLayout(metrics)

        hint = QLabel(
            "ONE HAND  •  LETTER      ONE HAND 🤚 •  SPACE      "
            "TWO PALMS  •  CLEAR      TWO HANDS✊✊  •  SPEAK"
        )
        hint.setObjectName("gestureHint")
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)

        return panel

    # ============================================================
    # INTELLIGENCE PANEL
    # ============================================================

    def build_intelligence_panel(self):
        panel = QFrame()
        panel.setObjectName("intelligence")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(13, 13, 13, 13)
        layout.setSpacing(10)

        # Recognition header
        row = QHBoxLayout()

        title = QLabel("RECOGNITION")
        title.setObjectName("sectionTitle")

        row.addWidget(title)
        row.addStretch()

        self.confidence_label = QLabel("0%")
        self.confidence_label.setObjectName("confidence")
        row.addWidget(self.confidence_label)

        layout.addLayout(row)

        # Big sign
        display = QFrame()
        display.setObjectName("signDisplay")

        display_layout = QVBoxLayout(display)
        display_layout.setContentsMargins(10, 15, 10, 14)
        display_layout.setSpacing(2)

        self.sign_label = QLabel("—")
        self.sign_label.setObjectName("giantSign")
        self.sign_label.setAlignment(Qt.AlignCenter)

        self.status_label = QLabel("WAITING FOR GESTURE")
        self.status_label.setObjectName("recognitionStatus")
        self.status_label.setAlignment(Qt.AlignCenter)

        display_layout.addWidget(self.sign_label)
        display_layout.addWidget(self.status_label)

        layout.addWidget(display)

        # Confidence
        conf_header = QHBoxLayout()

        conf_title = QLabel("MODEL CONFIDENCE")
        conf_title.setObjectName("miniTitle")

        self.confidence_detail = QLabel("Awaiting input")
        self.confidence_detail.setObjectName("miniValue")

        conf_header.addWidget(conf_title)
        conf_header.addStretch()
        conf_header.addWidget(self.confidence_detail)

        layout.addLayout(conf_header)

        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(False)
        self.confidence_bar.setObjectName("confidenceBar")

        layout.addWidget(self.confidence_bar)

        # Translation
        trans_header = QHBoxLayout()

        trans_title = QLabel("TRANSLATION OUTPUT")
        trans_title.setObjectName("miniTitle")

        live = QLabel("● LIVE")
        live.setObjectName("liveBadge")

        trans_header.addWidget(trans_title)
        trans_header.addStretch()
        trans_header.addWidget(live)

        layout.addLayout(trans_header)

        self.sentence_label = QLabel("Start signing…")
        self.sentence_label.setObjectName("translation")
        self.sentence_label.setAlignment(
            Qt.AlignLeft | Qt.AlignTop
        )
        self.sentence_label.setWordWrap(True)
        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )

        layout.addWidget(self.sentence_label, 1)

        # Action buttons
        actions = QHBoxLayout()
        actions.setSpacing(7)

        self.speak_button = QPushButton("▶  SPEAK")
        self.speak_button.setObjectName("speakButton")
        self.speak_button.clicked.connect(self.speak_clicked)

        self.clear_button = QPushButton("⌫  CLEAR")
        self.clear_button.setObjectName("clearButton")
        self.clear_button.clicked.connect(self.clear_clicked)

        actions.addWidget(self.speak_button, 2)
        actions.addWidget(self.clear_button, 1)

        layout.addLayout(actions)

        # Commands
        command_title = QLabel("GESTURE COMMANDS")
        command_title.setObjectName("miniTitle")
        layout.addWidget(command_title)

        grid = QGridLayout()
        grid.setSpacing(6)

        commands = [
            ("01", "LETTER", "A–Z / 0–9"),
            ("02", "SPACE", "🤚 one palm"),
            ("03", "CLEAR", "🤚🤚Two palms"),
            ("04", "SPEAK", "✊✊Two fists"),
        ]

        for i, (num, name, desc) in enumerate(commands):
            card = QFrame()
            card.setObjectName("commandCard")

            box = QVBoxLayout(card)
            box.setContentsMargins(8, 6, 8, 6)
            box.setSpacing(1)

            n = QLabel(num)
            n.setObjectName("commandNumber")

            nm = QLabel(name)
            nm.setObjectName("commandName")

            ds = QLabel(desc)
            ds.setObjectName("commandDesc")

            box.addWidget(n)
            box.addWidget(nm)
            box.addWidget(ds)

            grid.addWidget(card, i // 2, i % 2)

        layout.addLayout(grid)

        return panel

    # ============================================================
    # FOOTER
    # ============================================================

    def build_footer(self):
        footer = QFrame()
        footer.setObjectName("footer")

        layout = QHBoxLayout(footer)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(8)

        self.system_label = QLabel("● SYSTEM READY")
        self.system_label.setObjectName("systemReady")
        layout.addWidget(self.system_label)

        layout.addSpacing(10)

        text = QLabel(
            "MEDIAPIPE  /  ONNX RUNTIME  /  PYTTSX3"
        )
        text.setObjectName("footerText")
        layout.addWidget(text)

        layout.addStretch()

        shortcuts = QLabel(
            "SPACE  ADD SPACE     C  CLEAR     S  SPEAK     Q  EXIT"
        )
        shortcuts.setObjectName("shortcuts")
        layout.addWidget(shortcuts)

        layout.addSpacing(8)

        self.pause_button = QPushButton("Ⅱ  PAUSE")
        self.pause_button.setObjectName("pauseButton")
        self.pause_button.clicked.connect(self.pause_camera)
        layout.addWidget(self.pause_button)

        return footer

    # ============================================================
    # FRAME UPDATE
    # ============================================================

    @Slot(QImage, dict)
    def update_frame(self, image, data):
        self._last_image = image
        self._last_data = data or {}

        if image is not None:
            pixmap = QPixmap.fromImage(image)
            size = self.video_label.size()

            if size.width() > 10 and size.height() > 10:
                pixmap = pixmap.scaled(
                    size,
                    Qt.KeepAspectRatio,
                    Qt.FastTransformation,
                )

            self.video_label.setPixmap(pixmap)

        sign = str(data.get("sign", "—"))
        confidence = self.safe_float(data.get("confidence", 0.0))
        percentage = max(0, min(100, int(confidence * 100)))

        self.sign_label.setText(sign)
        self.confidence_label.setText(f"{percentage}%")
        self.confidence_bar.setValue(percentage)

        if percentage >= 80:
            self.confidence_detail.setText("HIGH CONFIDENCE")
        elif percentage >= 50:
            self.confidence_detail.setText("MEDIUM CONFIDENCE")
        else:
            self.confidence_detail.setText("LOW CONFIDENCE")

        status = str(data.get("status", "SHOW YOUR HAND"))

        status_map = {
            "SHOW YOUR HAND": "WAITING FOR GESTURE",
            "RECOGNIZING": "ANALYZING SIGN",
            "LETTER ADDED": "CHARACTER ACCEPTED",
            "SPACE GESTURE": "ADDING SPACE",
            "CLEAR GESTURE": "CLEAR COMMAND",
            "SPEAK GESTURE": "GENERATING VOICE",
        }

        self.status_label.setText(
            status_map.get(status, status)
        )

        sentence = str(data.get("sentence", "")).strip()
        self.sentence_label.setText(
            sentence if sentence else "Start signing…"
        )

        fps = self.safe_float(data.get("fps", 0))
        hands = self.safe_int(data.get("hands", 0))

        self.header_fps.setText(f"{fps:.0f} FPS")
        self.hud_fps.setText(f"FPS  {fps:.0f}")
        self.hud_hands.setText(f"HANDS  {hands}")

        if hands > 0:
            self.tracking_badge.setText("● TRACKING ACTIVE")
            self.hud_left.setText("● TRACKING ACTIVE")
            self.system_label.setText("● AI PROCESSING")
            self.engine_status.setText("● AI ENGINE PROCESSING")
        else:
            self.tracking_badge.setText("● WAITING")
            self.hud_left.setText("● TRACKING STANDBY")
            self.system_label.setText("● SYSTEM READY")
            self.engine_status.setText("● AI ENGINE ONLINE")

        # Optional runtime information from the engine.
        self.metric_widgets["MODE"].setText(
            str(data.get("mode", "REAL-TIME"))
        )

    # ============================================================
    # ACTIONS
    # ============================================================

    def speak_clicked(self):
        try:
            self.camera_thread.engine.speak_sentence()
            self.status_label.setText("VOICE OUTPUT")
            self.system_label.setText("● SPEAKING")
        except Exception as exc:
            self.status_label.setText("VOICE ERROR")
            print("Speech error:", exc)

    def clear_clicked(self):
        try:
            self.camera_thread.engine.clear_sentence()
        except Exception as exc:
            print("Clear error:", exc)

        self.sentence_label.setText("Start signing…")
        self.sign_label.setText("—")
        self.confidence_label.setText("0%")
        self.confidence_detail.setText("Awaiting input")
        self.confidence_bar.setValue(0)
        self.status_label.setText("WAITING FOR GESTURE")

    def pause_camera(self):
        try:
            self.camera_thread.paused = not self.camera_thread.paused
            paused = bool(self.camera_thread.paused)
        except Exception:
            paused = False

        if paused:
            self.pause_button.setText("▶  RESUME")
            self.camera_status.setText("●  CAMERA PAUSED")
            self.tracking_badge.setText("● PAUSED")
            self.hud_left.setText("● CAMERA PAUSED")
            self.system_label.setText("● SYSTEM PAUSED")
        else:
            self.pause_button.setText("Ⅱ  PAUSE")
            self.camera_status.setText("●  CAMERA ONLINE")
            self.tracking_badge.setText("● WAITING")
            self.hud_left.setText("● TRACKING STANDBY")
            self.system_label.setText("● SYSTEM READY")

    def show_camera_error(self, message):
        self.camera_status.setText("●  CAMERA ERROR")
        self.tracking_badge.setText("● ERROR")
        self.hud_left.setText("● CAMERA ERROR")
        self.engine_status.setText("● AI ENGINE OFFLINE")
        self.system_label.setText("● CAMERA FAILURE")
        self.status_label.setText(str(message))
        self.video_label.setText(
            "CAMERA ERROR\n\n" + str(message)
        )

    # ============================================================
    # KEYBOARD
    # ============================================================

    def keyPressEvent(self, event):
        key = event.key()

        if key == Qt.Key_Q:
            self.close()
            return

        if key == Qt.Key_C:
            self.clear_clicked()
            return

        if key == Qt.Key_S:
            self.speak_clicked()
            return

        if key == Qt.Key_Space:
            try:
                engine = self.camera_thread.engine
                if hasattr(engine, "text_buffer"):
                    if (
                        engine.text_buffer
                        and not engine.text_buffer.endswith(" ")
                    ):
                        engine.text_buffer += " "
                        self.sentence_label.setText(
                            engine.text_buffer
                        )
            except Exception as exc:
                print("Space error:", exc)

    # ============================================================
    # HELPERS
    # ============================================================

    @staticmethod
    def safe_float(value):
        try:
            return float(value)
        except Exception:
            return 0.0

    @staticmethod
    def safe_int(value):
        try:
            return int(value)
        except Exception:
            return 0

    def refresh_clock(self):
        # Deliberately lightweight. No expensive repaint loop here.
        if self._last_data:
            fps = self.safe_float(
                self._last_data.get("fps", 0)
            )
            self.header_fps.setText(f"{fps:.0f} FPS")

    # ============================================================
    # CLOSE
    # ============================================================

    def closeEvent(self, event):
        try:
            self.camera_thread.stop()
        except Exception as exc:
            print("Camera shutdown error:", exc)

        event.accept()

    # ============================================================
    # PREMIUM STYLE
    # ============================================================

    def stylesheet(self):
        return r"""
        * {
            font-family: "Segoe UI", "Inter", sans-serif;
        }

        QMainWindow {
            background: #05070A;
        }

        QWidget {
            color: #EAF2F5;
        }

        #root {
            background:
                qlineargradient(
                    x1: 0, y1: 0,
                    x2: 1, y2: 1,
                    stop: 0 #05070A,
                    stop: 0.5 #070B10,
                    stop: 1 #05080D
                );
        }

        /* ================= HEADER ================= */

        #header {
            background: #090D13;
            border: 1px solid #17222C;
            border-radius: 16px;
        }

        #logo {
            min-width: 38px;
            max-width: 38px;
            min-height: 38px;
            max-height: 38px;
            border-radius: 11px;
            background: #00D9FF;
            color: #031116;
            font-size: 19px;
            font-weight: 900;
        }

        #brand {
            color: #F4FAFC;
            font-size: 14px;
            font-weight: 900;
            letter-spacing: 2.5px;
        }

        #brandSub {
            color: #536671;
            font-size: 7px;
            font-weight: 700;
            letter-spacing: 1.3px;
        }

        #navItem {
            color: #52636E;
            padding: 8px 10px;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #navItem[active="true"] {
            color: #00D9FF;
        }

        #headerMetric {
            background: #07151D;
            color: #00D9FF;
            border: 1px solid #173743;
            border-radius: 9px;
            padding: 7px 10px;
            font-size: 9px;
            font-weight: 900;
        }

        #onlineBadge {
            background: #071A16;
            color: #54E0B0;
            border: 1px solid #185143;
            border-radius: 9px;
            padding: 7px 10px;
            font-size: 8px;
            font-weight: 850;
        }

        #engineBadge {
            background: #111025;
            color: #A997FF;
            border: 1px solid #302A62;
            border-radius: 9px;
            padding: 7px 10px;
            font-size: 8px;
            font-weight: 850;
        }

        /* ================= SIDEBAR ================= */

        #sidebar {
            background: #080C11;
            border: 1px solid #16212A;
            border-radius: 14px;
        }

        #railButton {
            min-width: 40px;
            max-width: 40px;
            min-height: 40px;
            max-height: 40px;
            background: transparent;
            color: #5A6A75;
            border: 1px solid transparent;
            border-radius: 10px;
            font-size: 16px;
        }

        #railButton:hover {
            color: #00D9FF;
            background: #0B1A22;
            border-color: #1B3B48;
        }

        /* ================= CAMERA ================= */

        #cameraPanel {
            background: #080C11;
            border: 1px solid #17232C;
            border-radius: 16px;
        }

        #sectionTitle {
            color: #B5C3CA;
            font-size: 10px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #sectionSub {
            color: #4B5D68;
            font-size: 7px;
            font-weight: 700;
            letter-spacing: 1px;
        }

        #trackingBadge {
            background: #0A1817;
            color: #53DDB0;
            border: 1px solid #185043;
            border-radius: 8px;
            padding: 6px 9px;
            font-size: 8px;
            font-weight: 850;
        }

        #cameraStage {
            background: #020407;
            border: 1px solid #1A2B35;
            border-radius: 13px;
        }

        #video {
            background: #010204;
            border-radius: 11px;
            color: #42535D;
            font-size: 10px;
            font-weight: 800;
        }

        #hudAccent {
            color: #42DFAB;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #hudText {
            color: #627580;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #metricCard {
            background: #0A1016;
            border: 1px solid #172630;
            border-radius: 9px;
        }

        #metricName {
            color: #4C5D68;
            font-size: 7px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #metricValue {
            color: #B7C6CE;
            font-size: 9px;
            font-weight: 850;
        }

        #gestureHint {
            color: #465A65;
            font-size: 7px;
            font-weight: 700;
            padding: 2px;
        }

        /* ================= INTELLIGENCE ================= */

        #intelligence {
            background: #090D13;
            border: 1px solid #17232C;
            border-radius: 16px;
        }

        #confidence {
            color: #00D9FF;
            font-size: 12px;
            font-weight: 900;
        }

        #signDisplay {
            background:
                qlineargradient(
                    x1: 0, y1: 0,
                    x2: 1, y2: 1,
                    stop: 0 #07131B,
                    stop: 1 #0B101A
                );
            border: 1px solid #1B3541;
            border-radius: 13px;
        }

        #giantSign {
            color: #00D9FF;
            font-size: 76px;
            font-weight: 900;
            padding: 2px;
        }

        #recognitionStatus {
            color: #708691;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1.3px;
        }

        #miniTitle {
            color: #647681;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1.4px;
        }

        #miniValue {
            color: #A7B9C2;
            font-size: 8px;
            font-weight: 800;
        }

        #confidenceBar {
            background: #050A0E;
            border: 1px solid #172A34;
            border-radius: 4px;
            height: 7px;
        }

        #confidenceBar::chunk {
            background:
                qlineargradient(
                    x1: 0, y1: 0,
                    x2: 1, y2: 0,
                    stop: 0 #00AFCB,
                    stop: 1 #00E7FF
                );
            border-radius: 4px;
        }

        #liveBadge {
            color: #4DE0AC;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        #translation {
            background: #05090E;
            border: 1px solid #162630;
            border-radius: 12px;
            color: #EFF8FB;
            font-size: 17px;
            font-weight: 650;
            padding: 13px;
        }

        /* ================= BUTTONS ================= */

        QPushButton {
            background: #101820;
            color: #DCE8ED;
            border: 1px solid #243742;
            border-radius: 10px;
            padding: 9px 11px;
            font-size: 9px;
            font-weight: 900;
        }

        QPushButton:hover {
            background: #152732;
            border-color: #00D9FF;
        }

        QPushButton:pressed {
            background: #071117;
        }

        #speakButton {
            background: #07363C;
            color: #55E9FF;
            border: 1px solid #1B6F7A;
        }

        #speakButton:hover {
            background: #0A4850;
            border-color: #55E9FF;
        }

        #clearButton {
            background: #251217;
            color: #FF8797;
            border: 1px solid #5C3039;
        }

        #clearButton:hover {
            background: #381920;
            border-color: #FF8797;
        }

        /* ================= COMMAND CARDS ================= */

        #commandCard {
            background: #0A1117;
            border: 1px solid #172832;
            border-radius: 9px;
        }

        #commandCard:hover {
            background: #0D1921;
            border-color: #423A75;
        }

        #commandNumber {
            color: #4A5F6B;
            font-size: 7px;
            font-weight: 850;
        }

        #commandName {
            color: #E4EEF2;
            font-size: 9px;
            font-weight: 900;
        }

        #commandDesc {
            color: #5B6F7A;
            font-size: 7px;
        }

        /* ================= FOOTER ================= */

        #footer {
            background: #080C11;
            border: 1px solid #16212A;
            border-radius: 12px;
        }

        #systemReady {
            color: #4EDDB0;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        #footerText,
        #shortcuts {
            color: #4E626D;
            font-size: 7px;
            font-weight: 750;
            letter-spacing: .7px;
        }

        #pauseButton {
            background: #101820;
            color: #AFC0C8;
            border: 1px solid #263A45;
            padding: 7px 11px;
        }

        #pauseButton:hover {
            color: #00D9FF;
            border-color: #00D9FF;
        }

        QToolTip {
            background: #101820;
            color: #EAF5F8;
            border: 1px solid #2A4A58;
            padding: 5px;
        }

        QScrollBar:vertical {
            background: #060A0E;
            width: 6px;
            margin: 2px;
        }

        QScrollBar::handle:vertical {
            background: #1D3946;
            border-radius: 3px;
            min-height: 25px;
        }

        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {
            height: 0;
        }
        """


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)

    app.setApplicationName("ASL VoiceBridge")
    app.setApplicationDisplayName("ASL VoiceBridge")

    # Better default rendering for modern high-DPI displays.
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
