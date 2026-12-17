'''\
I’ve got the context. The previous response stopped halfway through the actual implementation, which is rather inconveniently useless for a code request.

The key thing is: you want a complete working replacement, not just a MainWindow snippet, and you want the ASL recognition speed improved + a completely new GUI.

I can build it around your existing stack:

PySide6
OpenCV
MediaPipe
ONNX Runtime
mlp_asl.onnx
mlp_classes.json
Real-time A–Z + 0–9 recognition
Sentence builder
Space / clear / speak gestures
pyttsx3
CPU optimization for your i5 laptop
Modern dark AI Vision Studio interface
Smooth camera rendering without freezing the GUI
FPS display
Confidence meter
Live transcription
Recognition history
Keyboard controls
Proper resizing without clipping

The important part is that I shouldn't invent your existing CameraThread, model inference logic, and gesture-state logic because that could break the working ASL recognizer you already have.

Paste the current Pasted code(3).py here, and I’ll return one complete replacement .py file, not another architectural sketch pretending to be a finished application.

# ============================================================
# MODERN AI VISION STUDIO GUI
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("ASL VoiceBridge | AI Vision Studio")
        self.resize(1450, 880)
        self.setMinimumSize(1050, 650)

        self.setStyleSheet(self.get_stylesheet())

        self.build_ui()

        # ----------------------------------------------------
        # CAMERA THREAD
        # ----------------------------------------------------

        self.camera_thread = CameraThread()

        self.camera_thread.frame_ready.connect(
            self.update_frame
        )

        self.camera_thread.camera_error.connect(
            self.show_camera_error
        )

        self.camera_thread.start()

    # ========================================================
    # BUILD UI
    # ========================================================

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(14)

        # ====================================================
        # TOP NAVIGATION
        # ====================================================

        top = QHBoxLayout()
        top.setSpacing(12)

        # Brand
        brand = QVBoxLayout()
        brand.setSpacing(0)

        title = QLabel("ASL")
        title.setObjectName("brandTitle")

        subtitle = QLabel("VOICEBRIDGE")
        subtitle.setObjectName("brandSubtitle")

        brand.addWidget(title)
        brand.addWidget(subtitle)

        top.addLayout(brand)
        top.addSpacing(28)

        # System status
        system = QLabel("AI VISION ENGINE")
        system.setObjectName("systemLabel")
        top.addWidget(system)

        top.addStretch()

        # FPS
        self.fps_label = QLabel("00 FPS")
        self.fps_label.setObjectName("topMetric")
        top.addWidget(self.fps_label)

        # Divider
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        divider.setObjectName("topDivider")
        top.addWidget(divider)

        # Camera status
        self.camera_status = QLabel("●  CAMERA ONLINE")
        self.camera_status.setObjectName("onlineBadge")
        top.addWidget(self.camera_status)

        root.addLayout(top)

        # ====================================================
        # MAIN AREA
        # ====================================================

        main = QHBoxLayout()
        main.setSpacing(14)

        # ====================================================
        # CAMERA SECTION
        # ====================================================

        camera_panel = QFrame()
        camera_panel.setObjectName("cameraPanel")

        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(14, 14, 14, 14)
        camera_layout.setSpacing(10)

        # Camera toolbar
        toolbar = QHBoxLayout()

        live_label = QLabel("LIVE FEED")
        live_label.setObjectName("panelTitle")

        toolbar.addWidget(live_label)
        toolbar.addStretch()

        tracking = QLabel("● HAND TRACKING")
        tracking.setObjectName("trackingBadge")

        toolbar.addWidget(tracking)

        camera_layout.addLayout(toolbar)

        # Camera
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(0, 0)
        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )
        self.video_label.setObjectName("video")

        camera_layout.addWidget(
            self.video_label,
            1
        )

        # Camera information bar
        info = QHBoxLayout()

        self.hand_label = QLabel(
            "HANDS  0"
        )
        self.hand_label.setObjectName("cameraMetric")

        self.engine_label = QLabel(
            "ENGINE  READY"
        )
        self.engine_label.setObjectName("cameraMetric")

        self.mode_label = QLabel(
            "MODE  ASL"
        )
        self.mode_label.setObjectName("cameraMetric")

        info.addWidget(self.hand_label)
        info.addStretch()
        info.addWidget(self.engine_label)
        info.addStretch()
        info.addWidget(self.mode_label)

        camera_layout.addLayout(info)

        # Hint
        hint = QLabel(
            "ONE HAND → LETTER     •     THUMBS UP → SPACE     •     TWO HANDS → COMMAND"
        )
        hint.setObjectName("cameraHint")
        hint.setAlignment(Qt.AlignCenter)

        camera_layout.addWidget(hint)

        main.addWidget(
            camera_panel,
            3
        )

        # ====================================================
        # RIGHT CONTROL PANEL
        # ====================================================

        right = QVBoxLayout()
        right.setSpacing(12)

        # ====================================================
        # RECOGNITION
        # ====================================================

        recognition = QFrame()
        recognition.setObjectName("controlPanel")

        recognition_layout = QVBoxLayout(recognition)
        recognition_layout.setContentsMargins(
            18, 16, 18, 16
        )
        recognition_layout.setSpacing(8)

        label = QLabel("RECOGNITION")
        label.setObjectName("panelTitle")

        recognition_layout.addWidget(label)

        recognition_layout.addSpacing(4)

        self.sign_label = QLabel("—")
        self.sign_label.setObjectName("recognitionLetter")
        self.sign_label.setAlignment(Qt.AlignCenter)

        recognition_layout.addWidget(
            self.sign_label
        )

        self.status_label = QLabel(
            "SHOW YOUR HAND"
        )
        self.status_label.setObjectName(
            "recognitionState"
        )
        self.status_label.setAlignment(
            Qt.AlignCenter
        )

        recognition_layout.addWidget(
            self.status_label
        )

        confidence_row = QHBoxLayout()

        confidence_title = QLabel(
            "CONFIDENCE"
        )
        confidence_title.setObjectName(
            "smallLabel"
        )

        self.confidence_label = QLabel(
            "0%"
        )
        self.confidence_label.setObjectName(
            "confidenceValue"
        )

        confidence_row.addWidget(
            confidence_title
        )

        confidence_row.addStretch()

        confidence_row.addWidget(
            self.confidence_label
        )

        recognition_layout.addLayout(
            confidence_row
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0,
            100
        )

        self.confidence_bar.setValue(
            0
        )

        self.confidence_bar.setTextVisible(
            False
        )

        recognition_layout.addWidget(
            self.confidence_bar
        )

        right.addWidget(
            recognition,
            4
        )

        # ====================================================
        # TRANSCRIPTION
        # ====================================================

        transcript = QFrame()
        transcript.setObjectName("controlPanel")

        transcript_layout = QVBoxLayout(
            transcript
        )

        transcript_layout.setContentsMargins(
            18, 16, 18, 16
        )

        transcript_layout.setSpacing(10)

        transcript_header = QHBoxLayout()

        transcript_title = QLabel(
            "LIVE TRANSCRIPTION"
        )

        transcript_title.setObjectName(
            "panelTitle"
        )

        transcript_header.addWidget(
            transcript_title
        )

        transcript_header.addStretch()

        live_dot = QLabel("● LIVE")
        live_dot.setObjectName(
            "liveText"
        )

        transcript_header.addWidget(
            live_dot
        )

        transcript_layout.addLayout(
            transcript_header
        )

        self.sentence_label = QLabel(
            "Start signing..."
        )

        self.sentence_label.setObjectName(
            "transcription"
        )

        self.sentence_label.setAlignment(
            Qt.AlignLeft |
            Qt.AlignTop
        )

        self.sentence_label.setWordWrap(
            True
        )

        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        transcript_layout.addWidget(
            self.sentence_label,
            1
        )

        # Buttons
        buttons = QHBoxLayout()
        buttons.setSpacing(8)

        self.speak_button = QPushButton(
            "▶  SPEAK"
        )

        self.speak_button.setObjectName(
            "primaryButton"
        )

        self.speak_button.clicked.connect(
            self.speak_clicked
        )

        self.clear_button = QPushButton(
            "CLEAR"
        )

        self.clear_button.setObjectName(
            "dangerButton"
        )

        self.clear_button.clicked.connect(
            self.clear_clicked
        )

        buttons.addWidget(
            self.speak_button,
            2
        )

        buttons.addWidget(
            self.clear_button,
            1
        )

        transcript_layout.addLayout(
            buttons
        )

        right.addWidget(
            transcript,
            4
        )

        # ====================================================
        # COMMANDS
        # ====================================================

        commands_panel = QFrame()
        commands_panel.setObjectName(
            "controlPanel"
        )

        commands_layout = QVBoxLayout(
            commands_panel
        )

        commands_layout.setContentsMargins(
            18, 14, 18, 14
        )

        commands_layout.setSpacing(9)

        commands_title = QLabel(
            "GESTURE COMMANDS"
        )

        commands_title.setObjectName(
            "panelTitle"
        )

        commands_layout.addWidget(
            commands_title
        )

        command_grid = QGridLayout()
        command_grid.setSpacing(7)

        command_data = [
            ("01", "LETTER", "ASL character"),
            ("02", "SPACE", "Thumbs up"),
            ("03", "CLEAR", "Two palms"),
            ("04", "SPEAK", "Two hands"),
        ]

        for index, (number, name, desc) in enumerate(
            command_data
        ):

            box = QFrame()
            box.setObjectName("commandBox")

            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(
                9, 7, 9, 7
            )
            box_layout.setSpacing(2)

            num = QLabel(number)
            num.setObjectName("commandNumber")

            command_name = QLabel(name)
            command_name.setObjectName(
                "commandName"
            )

            command_desc = QLabel(desc)
            command_desc.setObjectName(
                "commandDescription"
            )

            box_layout.addWidget(num)
            box_layout.addWidget(command_name)
            box_layout.addWidget(command_desc)

            command_grid.addWidget(
                box,
                index // 2,
                index % 2
            )

        commands_layout.addLayout(
            command_grid
        )

        right.addWidget(
            commands_panel,
            3
        )

        main.addLayout(
            right,
            1
        )

        root.addLayout(
            main,
            1
        )

        # ====================================================
        # BOTTOM BAR
        # ====================================================

        bottom = QHBoxLayout()

        footer = QLabel(
            "ASL VOICEBRIDGE   /   MEDIAPIPE   /   ONNX RUNTIME"
        )

        footer.setObjectName("footer")

        bottom.addWidget(
            footer
        )

        bottom.addStretch()

        shortcut = QLabel(
            "Q  EXIT     C  CLEAR     S  SPEAK     SPACE  ADD SPACE"
        )

        shortcut.setObjectName(
            "shortcuts"
        )

        bottom.addWidget(
            shortcut
        )

        bottom.addSpacing(15)

        self.pause_button = QPushButton(
            "Ⅱ  PAUSE"
        )

        self.pause_button.setObjectName(
            "pauseButton"
        )

        self.pause_button.clicked.connect(
            self.pause_camera
        )

        bottom.addWidget(
            self.pause_button
        )

        root.addLayout(
            bottom
        )

    # ========================================================
    # UPDATE FRAME
    # ========================================================

    @Slot(QImage, dict)
    def update_frame(self, image, data):

        pixmap = QPixmap.fromImage(image)

        pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation
        )

        self.video_label.setPixmap(
            pixmap
        )

        # ----------------------------------------------------
        # Recognition
        # ----------------------------------------------------

        sign = data.get(
            "sign",
            "—"
        )

        confidence = float(
            data.get(
                "confidence",
                0.0
            )
        )

        self.sign_label.setText(
            sign
        )

        percentage = int(
            confidence * 100
        )

        self.confidence_label.setText(
            f"{percentage}%"
        )

        self.confidence_bar.setValue(
            percentage
        )

        # ----------------------------------------------------
        # Status
        # ----------------------------------------------------

        status = data.get(
            "status",
            "SHOW YOUR HAND"
        )

        status_map = {
            "SHOW YOUR HAND":
                "WAITING FOR INPUT",

            "RECOGNIZING":
                "ANALYZING GESTURE",

            "LETTER ADDED":
                "✓ CHARACTER ADDED",

            "SPACE GESTURE":
                "ADDING SPACE",

            "CLEAR GESTURE":
                "CLEAR COMMAND",

            "SPEAK GESTURE":
                "VOICE OUTPUT",

        }

        self.status_label.setText(
            status_map.get(
                status,
                status
            )
        )

        # ----------------------------------------------------
        # Sentence
        # ----------------------------------------------------

        sentence = data.get(
            "sentence",
            ""
        )

        if sentence:
            self.sentence_label.setText(
                sentence
            )
        else:
            self.sentence_label.setText(
                "Start signing..."
            )

        # ----------------------------------------------------
        # Camera metrics
        # ----------------------------------------------------

        fps = float(
            data.get(
                "fps",
                0
            )
        )

        hands = int(
            data.get(
                "hands",
                0
            )
        )

        self.fps_label.setText(
            f"{fps:.0f} FPS"
        )

        self.hand_label.setText(
            f"HANDS  {hands}"
        )

        if hands:
            self.engine_label.setText(
                "ENGINE  TRACKING"
            )
        else:
            self.engine_label.setText(
                "ENGINE  READY"
            )

    # ========================================================
    # SPEAK
    # ========================================================

    def speak_clicked(self):

        self.camera_thread.engine.speak_sentence()

    # ========================================================
    # CLEAR
    # ========================================================

    def clear_clicked(self):

        self.camera_thread.engine.clear_sentence()

        self.sentence_label.setText(
            "Start signing..."
        )

    # ========================================================
    # PAUSE
    # ========================================================

    def pause_camera(self):

        self.camera_thread.paused = (
            not self.camera_thread.paused
        )

        if self.camera_thread.paused:

            self.pause_button.setText(
                "▶  RESUME"
            )

            self.camera_status.setText(
                "●  CAMERA PAUSED"
            )

        else:

            self.pause_button.setText(
                "Ⅱ  PAUSE"
            )

            self.camera_status.setText(
                "●  CAMERA ONLINE"
            )

    # ========================================================
    # CAMERA ERROR
    # ========================================================

    def show_camera_error(self, message):

        self.camera_status.setText(
            "●  CAMERA ERROR"
        )

        self.status_label.setText(
            message
        )

    # ========================================================
    # KEYBOARD
    # ========================================================

    def keyPressEvent(self, event):

        key = event.key()

        engine = (
            self.camera_thread.engine
        )

        if key == Qt.Key_Q:

            self.close()

        elif key == Qt.Key_C:

            self.clear_clicked()

        elif key == Qt.Key_S:

            self.speak_clicked()

        elif key == Qt.Key_Space:

            if (
                engine.text_buffer
                and
                not engine.text_buffer.endswith(" ")
            ):

                engine.text_buffer += " "

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):

        if self.camera_thread:

            self.camera_thread.stop()

        event.accept()

    # ========================================================
    # NEW STYLE
    # ========================================================

    def get_stylesheet(self):

        return f"""
        /* ==================================================
           GLOBAL
        ================================================== */

        * {{
            font-family:
                "Segoe UI",
                "Inter",
                sans-serif;
        }}

        QMainWindow {{
            background: #060B11;
        }}

        QWidget {{
            color: #E8F0F5;
        }}

        /* ==================================================
           BRAND
        ================================================== */

        #brandTitle {{
            font-size: 30px;
            font-weight: 900;
            color: #42DFFF;
            letter-spacing: 3px;
        }}

        #brandSubtitle {{
            font-size: 10px;
            font-weight: 800;
            color: #708391;
            letter-spacing: 4px;
        }}

        #systemLabel {{
            color: #718695;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2px;
        }}

        #topMetric {{
            background: #0B1720;
            color: #42DFFF;
            border: 1px solid #193544;
            border-radius: 10px;
            padding: 8px 12px;
            font-size: 10px;
            font-weight: 800;
        }}

        #topDivider {{
            color: #20313D;
        }}

        #onlineBadge {{
            background: #09221C;
            color: #49E3A5;
            border: 1px solid #1D5A49;
            border-radius: 10px;
            padding: 8px 13px;
            font-size: 10px;
            font-weight: 800;
        }}

        /* ==================================================
           CAMERA
        ================================================== */

        #cameraPanel {{
            background: #0A121A;
            border: 1px solid #182934;
            border-radius: 20px;
        }}

        #panelTitle {{
            color: #8196A5;
            font-size: 10px;
            font-weight: 850;
            letter-spacing: 2px;
        }}

        #video {{
            background: #010509;
            border: 1px solid #213743;
            border-radius: 15px;
        }}

        #trackingBadge {{
            background: #09221C;
            color: #49E3A5;
            border: 1px solid #1D5A49;
            border-radius: 8px;
            padding: 6px 9px;
            font-size: 8px;
            font-weight: 800;
        }}

        #cameraMetric {{
            color: #607583;
            font-size: 9px;
            font-weight: 800;
            letter-spacing: 1px;
        }}

        #cameraHint {{
            color: #506774;
            font-size: 8px;
            padding: 3px;
        }}

        /* ==================================================
           RIGHT PANELS
        ================================================== */

        #controlPanel {{
            background: #0A121A;
            border: 1px solid #182934;
            border-radius: 18px;
        }}

        /* ==================================================
           RECOGNITION
        ================================================== */

        #recognitionLetter {{
            background: #07151D;
            border: 1px solid #163744;
            border-radius: 16px;
            color: #42DFFF;
            font-size: 74px;
            font-weight: 900;
            padding: 12px;
        }}

        #recognitionState {{
            background: #0B2029;
            border: 1px solid #174251;
            border-radius: 9px;
            color: #42DFFF;
            padding: 8px;
            font-size: 9px;
            font-weight: 850;
            letter-spacing: 1px;
        }}

        #smallLabel {{
            color: #607583;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1.5px;
        }}

        #confidenceValue {{
            color: #49E3A5;
            font-size: 12px;
            font-weight: 850;
        }}

        QProgressBar {{
            background: #071017;
            border: 1px solid #182C37;
            border-radius: 4px;
            height: 6px;
        }}

        QProgressBar::chunk {{
            background: #42DFFF;
            border-radius: 4px;
        }}

        /* ==================================================
           TRANSCRIPTION
        ================================================== */

        #liveText {{
            color: #49E3A5;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }}

        #transcription {{
            background: #050C12;
            border: 1px solid #172832;
            border-radius: 13px;
            color: #EFF8FC;
            font-size: 19px;
            font-weight: 650;
            padding: 14px;
        }}

        /* ==================================================
           BUTTONS
        ================================================== */

        QPushButton {{
            background: #111F29;
            color: #DCEAF0;
            border: 1px solid #263C48;
            border-radius: 10px;
            padding: 10px;
            font-size: 9px;
            font-weight: 850;
        }}

        QPushButton:hover {{
            background: #17303C;
            border-color: #42DFFF;
        }}

        QPushButton:pressed {{
            background: #081119;
        }}

        #primaryButton {{
            background: #0A343B;
            color: #52E7FF;
            border: 1px solid #1B6B77;
        }}

        #primaryButton:hover {{
            background: #0E4A53;
            border-color: #52E7FF;
        }}

        #dangerButton {{
            background: #2A141A;
            color: #FF7485;
            border: 1px solid #63303A;
        }}

        #dangerButton:hover {{
            background: #431D25;
            border-color: #FF7485;
        }}

        /* ==================================================
           COMMANDS
        ================================================== */

        #commandBox {{
            background: #08131B;
            border: 1px solid #182B36;
            border-radius: 10px;
        }}

        #commandBox:hover {{
            background: #0E202A;
            border-color: #A78BFA;
        }}

        #commandNumber {{
            color: #4C6574;
            font-size: 7px;
            font-weight: 800;
        }}

        #commandName {{
            color: #E4EFF4;
            font-size: 9px;
            font-weight: 850;
        }}

        #commandDescription {{
            color: #617784;
            font-size: 7px;
        }}

        /* ==================================================
           FOOTER
        ================================================== */

        #footer {{
            color: #405662;
            font-size: 8px;
            font-weight: 700;
            letter-spacing: 1px;
        }}

        #shortcuts {{
            color: #526A77;
            font-size: 8px;
        }}

        #pauseButton {{
            background: #101C25;
            color: #A9BBC5;
            border: 1px solid #243742;
            padding: 7px 12px;
        }}
        """


Change the GUI, UI/UX completely and give it a new Look

Absolutely. The current UI is polished, but it still screams “Qt application with expensive CSS”. Let’s actually change the UX instead of repainting the same boxes.

This version uses a futuristic AI command-center layout: large camera workspace, floating recognition HUD, compact side rail, transcription timeline, model telemetry, and a proper bottom control dock.

Replace your current MainWindow class with this entire class. It keeps the same methods/interfaces you already have: CameraThread, frame_ready, camera_error, engine, speak_sentence(), clear_sentence(), etc.

# ============================================================
# ASL VOICEBRIDGE
# FUTURISTIC AI COMMAND CENTER UI
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("ASL VoiceBridge")
        self.resize(1500, 900)
        self.setMinimumSize(1100, 680)

        self.setStyleSheet(self.get_stylesheet())

        self.build_ui()

        # ----------------------------------------------------
        # CAMERA THREAD
        # ----------------------------------------------------

        self.camera_thread = CameraThread()

        self.camera_thread.frame_ready.connect(
            self.update_frame
        )

        self.camera_thread.camera_error.connect(
            self.show_camera_error
        )

        self.camera_thread.start()

    # ========================================================
    # MAIN UI
    # ========================================================

    def build_ui(self):

        central = QWidget()
        central.setObjectName("root")

        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)

        # ====================================================
        # TOP BAR
        # ====================================================

        top = QFrame()
        top.setObjectName("topBar")

        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(16, 10, 16, 10)
        top_layout.setSpacing(12)

        # Logo mark
        logo = QLabel("V")
        logo.setObjectName("logoMark")
        logo.setAlignment(Qt.AlignCenter)

        top_layout.addWidget(logo)

        # Brand
        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)

        brand = QLabel("VOICEBRIDGE")
        brand.setObjectName("brand")

        brand_sub = QLabel("REAL-TIME SIGN LANGUAGE INTERFACE")
        brand_sub.setObjectName("brandSub")

        brand_box.addWidget(brand)
        brand_box.addWidget(brand_sub)

        top_layout.addLayout(brand_box)

        top_layout.addSpacing(20)

        # Navigation
        nav_items = [
            ("01", "VISION", True),
            ("02", "TRANSLATE", False),
            ("03", "VOICE", False),
        ]

        for number, text, active in nav_items:

            nav = QLabel(
                f"{number}   {text}"
            )

            nav.setProperty(
                "active",
                active
            )

            nav.setObjectName("navItem")

            top_layout.addWidget(nav)

        top_layout.addStretch()

        # Engine
        engine_box = QFrame()
        engine_box.setObjectName("engineStatus")

        engine_layout = QHBoxLayout(engine_box)
        engine_layout.setContentsMargins(
            10, 5, 10, 5
        )
        engine_layout.setSpacing(7)

        engine_dot = QLabel("●")
        engine_dot.setObjectName("statusDot")

        engine_text = QLabel(
            "AI ENGINE  ONLINE"
        )

        engine_text.setObjectName(
            "engineText"
        )

        engine_layout.addWidget(engine_dot)
        engine_layout.addWidget(engine_text)

        top_layout.addWidget(engine_box)

        root.addWidget(top)

        # ====================================================
        # WORKSPACE
        # ====================================================

        workspace = QHBoxLayout()
        workspace.setSpacing(10)

        # ====================================================
        # LEFT MINI TOOLBAR
        # ====================================================

        rail = QFrame()
        rail.setObjectName("sideRail")

        rail_layout = QVBoxLayout(rail)

        rail_layout.setContentsMargins(
            7, 10, 7, 10
        )

        rail_layout.setSpacing(8)

        tools = [
            ("⌂", "HOME"),
            ("◉", "VISION"),
            ("✦", "AI"),
            ("▣", "WORDS"),
            ("♬", "VOICE"),
        ]

        for icon, name in tools:

            tool = QPushButton(icon)
            tool.setToolTip(name)
            tool.setObjectName("railButton")

            rail_layout.addWidget(tool)

        rail_layout.addStretch()

        settings = QPushButton("⚙")
        settings.setToolTip("Settings")
        settings.setObjectName("railButton")

        rail_layout.addWidget(settings)

        workspace.addWidget(rail)

        # ====================================================
        # CAMERA WORKSPACE
        # ====================================================

        camera_area = QFrame()
        camera_area.setObjectName("cameraWorkspace")

        camera_layout = QVBoxLayout(camera_area)

        camera_layout.setContentsMargins(
            10, 10, 10, 10
        )

        camera_layout.setSpacing(8)

        # Camera header
        camera_header = QHBoxLayout()

        feed_title = QLabel(
            "VISION / LIVE CAPTURE"
        )

        feed_title.setObjectName(
            "sectionTitle"
        )

        camera_header.addWidget(
            feed_title
        )

        camera_header.addStretch()

        self.camera_status = QLabel(
            "●  CAMERA ONLINE"
        )

        self.camera_status.setObjectName(
            "cameraOnline"
        )

        camera_header.addWidget(
            self.camera_status
        )

        camera_layout.addLayout(
            camera_header
        )

        # ----------------------------------------------------
        # VIDEO CONTAINER
        # ----------------------------------------------------

        video_container = QFrame()
        video_container.setObjectName(
            "videoContainer"
        )

        video_layout = QVBoxLayout(
            video_container
        )

        video_layout.setContentsMargins(
            2, 2, 2, 2
        )

        # Camera
        self.video_label = QLabel()

        self.video_label.setAlignment(
            Qt.AlignCenter
        )

        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.video_label.setObjectName(
            "video"
        )

        video_layout.addWidget(
            self.video_label
        )

        # ----------------------------------------------------
        # HUD OVERLAY INFORMATION
        # ----------------------------------------------------

        hud = QHBoxLayout()

        self.track_status = QLabel(
            "● TRACKING"
        )

        self.track_status.setObjectName(
            "hudGreen"
        )

        self.hands_status = QLabel(
            "HANDS  0"
        )

        self.hands_status.setObjectName(
            "hudText"
        )

        self.fps_label = QLabel(
            "00 FPS"
        )

        self.fps_label.setObjectName(
            "hudText"
        )

        hud.addWidget(
            self.track_status
        )

        hud.addSpacing(15)

        hud.addWidget(
            self.hands_status
        )

        hud.addStretch()

        hud.addWidget(
            self.fps_label
        )

        video_layout.addLayout(
            hud
        )

        camera_layout.addWidget(
            video_container,
            1
        )

        # ====================================================
        # CAMERA BOTTOM METRICS
        # ====================================================

        metrics = QHBoxLayout()

        metric_data = [
            ("MODEL", "MLP-ASL"),
            ("TRACKER", "MEDIAPIPE"),
            ("RUNTIME", "ONNX"),
            ("MODE", "REAL-TIME"),
        ]

        self.metric_labels = {}

        for title, value in metric_data:

            box = QFrame()
            box.setObjectName(
                "metricBox"
            )

            box_layout = QVBoxLayout(box)

            box_layout.setContentsMargins(
                10, 7, 10, 7
            )

            box_layout.setSpacing(1)

            t = QLabel(title)
            t.setObjectName(
                "metricTitle"
            )

            v = QLabel(value)
            v.setObjectName(
                "metricValue"
            )

            box_layout.addWidget(t)
            box_layout.addWidget(v)

            metrics.addWidget(box)

            self.metric_labels[
                title
            ] = v

        camera_layout.addLayout(
            metrics
        )

        workspace.addWidget(
            camera_area,
            5
        )

        # ====================================================
        # RIGHT INTELLIGENCE PANEL
        # ====================================================

        intelligence = QFrame()
        intelligence.setObjectName(
            "intelligencePanel"
        )

        intelligence_layout = QVBoxLayout(
            intelligence
        )

        intelligence_layout.setContentsMargins(
            12, 12, 12, 12
        )

        intelligence_layout.setSpacing(10)

        # ----------------------------------------------------
        # RECOGNITION HEADER
        # ----------------------------------------------------

        recognition_header = QHBoxLayout()

        recognition_title = QLabel(
            "RECOGNITION"
        )

        recognition_title.setObjectName(
            "sectionTitle"
        )

        recognition_header.addWidget(
            recognition_title
        )

        recognition_header.addStretch()

        self.confidence_label = QLabel(
            "0%"
        )

        self.confidence_label.setObjectName(
            "confidence"
        )

        recognition_header.addWidget(
            self.confidence_label
        )

        intelligence_layout.addLayout(
            recognition_header
        )

        # ----------------------------------------------------
        # GIANT LETTER DISPLAY
        # ----------------------------------------------------

        recognition_display = QFrame()

        recognition_display.setObjectName(
            "recognitionDisplay"
        )

        display_layout = QVBoxLayout(
            recognition_display
        )

        display_layout.setContentsMargins(
            10, 16, 10, 16
        )

        display_layout.setSpacing(2)

        self.sign_label = QLabel("—")

        self.sign_label.setObjectName(
            "giantLetter"
        )

        self.sign_label.setAlignment(
            Qt.AlignCenter
        )

        display_layout.addWidget(
            self.sign_label
        )

        self.status_label = QLabel(
            "WAITING FOR GESTURE"
        )

        self.status_label.setObjectName(
            "recognitionStatus"
        )

        self.status_label.setAlignment(
            Qt.AlignCenter
        )

        display_layout.addWidget(
            self.status_label
        )

        intelligence_layout.addWidget(
            recognition_display
        )

        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence_title = QLabel(
            "MODEL CONFIDENCE"
        )

        confidence_title.setObjectName(
            "miniTitle"
        )

        intelligence_layout.addWidget(
            confidence_title
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0,
            100
        )

        self.confidence_bar.setValue(
            0
        )

        self.confidence_bar.setTextVisible(
            False
        )

        self.confidence_bar.setObjectName(
            "confidenceBar"
        )

        intelligence_layout.addWidget(
            self.confidence_bar
        )

        # ----------------------------------------------------
        # TRANSCRIPTION
        # ----------------------------------------------------

        transcription_header = QHBoxLayout()

        transcription_title = QLabel(
            "TRANSLATION OUTPUT"
        )

        transcription_title.setObjectName(
            "miniTitle"
        )

        transcription_header.addWidget(
            transcription_title
        )

        transcription_header.addStretch()

        live = QLabel("LIVE")
        live.setObjectName(
            "liveIndicator"
        )

        transcription_header.addWidget(
            live
        )

        intelligence_layout.addLayout(
            transcription_header
        )

        self.sentence_label = QLabel(
            "Start signing..."
        )

        self.sentence_label.setWordWrap(
            True
        )

        self.sentence_label.setAlignment(
            Qt.AlignLeft |
            Qt.AlignTop
        )

        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.sentence_label.setObjectName(
            "translationOutput"
        )

        intelligence_layout.addWidget(
            self.sentence_label,
            1
        )

        # ----------------------------------------------------
        # ACTION BUTTONS
        # ----------------------------------------------------

        action_row = QHBoxLayout()
        action_row.setSpacing(7)

        self.speak_button = QPushButton(
            "▶  SPEAK"
        )

        self.speak_button.setObjectName(
            "speakButton"
        )

        self.speak_button.clicked.connect(
            self.speak_clicked
        )

        self.clear_button = QPushButton(
            "CLEAR"
        )

        self.clear_button.setObjectName(
            "clearButton"
        )

        self.clear_button.clicked.connect(
            self.clear_clicked
        )

        action_row.addWidget(
            self.speak_button,
            2
        )

        action_row.addWidget(
            self.clear_button,
            1
        )

        intelligence_layout.addLayout(
            action_row
        )

        # ----------------------------------------------------
        # GESTURE COMMANDS
        # ----------------------------------------------------

        commands_title = QLabel(
            "GESTURE COMMANDS"
        )

        commands_title.setObjectName(
            "miniTitle"
        )

        intelligence_layout.addWidget(
            commands_title
        )

        commands = [
            ("01", "LETTER", "ASL alphabet"),
            ("02", "SPACE", "Thumbs up"),
            ("03", "CLEAR", "Clear sentence"),
            ("04", "SPEAK", "Voice output"),
        ]

        command_grid = QGridLayout()
        command_grid.setSpacing(6)

        for i, (num, name, desc) in enumerate(
            commands
        ):

            command = QFrame()

            command.setObjectName(
                "commandCard"
            )

            command_layout = QVBoxLayout(
                command
            )

            command_layout.setContentsMargins(
                8, 6, 8, 6
            )

            command_layout.setSpacing(1)

            number = QLabel(num)
            number.setObjectName(
                "commandNumber"
            )

            command_name = QLabel(name)
            command_name.setObjectName(
                "commandName"
            )

            command_desc = QLabel(desc)
            command_desc.setObjectName(
                "commandDesc"
            )

            command_layout.addWidget(
                number
            )

            command_layout.addWidget(
                command_name
            )

            command_layout.addWidget(
                command_desc
            )

            command_grid.addWidget(
                command,
                i // 2,
                i % 2
            )

        intelligence_layout.addLayout(
            command_grid
        )

        workspace.addWidget(
            intelligence,
            2
        )

        root.addLayout(
            workspace,
            1
        )

        # ====================================================
        # BOTTOM CONTROL DOCK
        # ====================================================

        dock = QFrame()
        dock.setObjectName(
            "bottomDock"
        )

        dock_layout = QHBoxLayout(dock)

        dock_layout.setContentsMargins(
            12, 8, 12, 8
        )

        dock_layout.setSpacing(10)

        # Status
        self.engine_label = QLabel(
            "●  SYSTEM READY"
        )

        self.engine_label.setObjectName(
            "systemReady"
        )

        dock_layout.addWidget(
            self.engine_label
        )

        dock_layout.addSpacing(15)

        separator = QFrame()
        separator.setFrameShape(
            QFrame.VLine
        )

        separator.setObjectName(
            "separator"
        )

        dock_layout.addWidget(
            separator
        )

        # Shortcut indicators
        shortcuts = [
            ("SPACE", "ADD SPACE"),
            ("C", "CLEAR"),
            ("S", "SPEAK"),
            ("Q", "EXIT"),
        ]

        for key, action in shortcuts:

            shortcut_box = QFrame()

            shortcut_box.setObjectName(
                "shortcutBox"
            )

            shortcut_layout = QHBoxLayout(
                shortcut_box
            )

            shortcut_layout.setContentsMargins(
                6, 3, 6, 3
            )

            shortcut_layout.setSpacing(5)

            key_label = QLabel(key)
            key_label.setObjectName(
                "keyLabel"
            )

            action_label = QLabel(action)
            action_label.setObjectName(
                "actionLabel"
            )

            shortcut_layout.addWidget(
                key_label
            )

            shortcut_layout.addWidget(
                action_label
            )

            dock_layout.addWidget(
                shortcut_box
            )

        dock_layout.addStretch()

        # Pause
        self.pause_button = QPushButton(
            "Ⅱ  PAUSE"
        )

        self.pause_button.setObjectName(
            "pauseButton"
        )

        self.pause_button.clicked.connect(
            self.pause_camera
        )

        dock_layout.addWidget(
            self.pause_button
        )

        root.addWidget(
            dock
        )

    # ========================================================
    # FRAME UPDATE
    # ========================================================

    @Slot(QImage, dict)
    def update_frame(self, image, data):

        if image is not None:

            pixmap = QPixmap.fromImage(
                image
            )

            target_size = (
                self.video_label.size()
            )

            if (
                target_size.width() > 10
                and
                target_size.height() > 10
            ):

                pixmap = pixmap.scaled(
                    target_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )

            self.video_label.setPixmap(
                pixmap
            )

        # ====================================================
        # RECOGNITION
        # ====================================================

        sign = data.get(
            "sign",
            "—"
        )

        confidence = float(
            data.get(
                "confidence",
                0
            )
        )

        percentage = max(
            0,
            min(
                100,
                int(confidence * 100)
            )
        )

        self.sign_label.setText(
            str(sign)
        )

        self.confidence_label.setText(
            f"{percentage}%"
        )

        self.confidence_bar.setValue(
            percentage
        )

        # ====================================================
        # STATUS
        # ====================================================

        status = data.get(
            "status",
            "SHOW YOUR HAND"
        )

        status_map = {

            "SHOW YOUR HAND":
                "WAITING FOR GESTURE",

            "RECOGNIZING":
                "ANALYZING SIGN",

            "LETTER ADDED":
                "CHARACTER ACCEPTED",

            "SPACE GESTURE":
                "ADDING SPACE",

            "CLEAR GESTURE":
                "CLEAR COMMAND",

            "SPEAK GESTURE":
                "GENERATING VOICE",
        }

        self.status_label.setText(
            status_map.get(
                status,
                status
            )
        )

        # ====================================================
        # SENTENCE
        # ====================================================

        sentence = data.get(
            "sentence",
            ""
        )

        if sentence:

            self.sentence_label.setText(
                sentence
            )

        else:

            self.sentence_label.setText(
                "Start signing..."
            )

        # ====================================================
        # FPS
        # ====================================================

        fps = float(
            data.get(
                "fps",
                0
            )
        )

        self.fps_label.setText(
            f"{fps:.0f} FPS"
        )

        # ====================================================
        # HAND COUNT
        # ====================================================

        hands = int(
            data.get(
                "hands",
                0
            )
        )

        self.hands_status.setText(
            f"HANDS  {hands}"
        )

        # ====================================================
        # TRACKING STATUS
        # ====================================================

        if hands > 0:

            self.track_status.setText(
                "● TRACKING ACTIVE"
            )

        else:

            self.track_status.setText(
                "● WAITING"
            )

        # ====================================================
        # ENGINE STATUS
        # ====================================================

        if hands > 0:

            self.engine_label.setText(
                "●  AI PROCESSING"
            )

        else:

            self.engine_label.setText(
                "●  SYSTEM READY"
            )

    # ========================================================
    # SPEAK
    # ========================================================

    def speak_clicked(self):

        try:

            self.camera_thread.engine.speak_sentence()

        except Exception as e:

            print(
                "Speech error:",
                e
            )

    # ========================================================
    # CLEAR
    # ========================================================

    def clear_clicked(self):

        try:

            self.camera_thread.engine.clear_sentence()

        except Exception as e:

            print(
                "Clear error:",
                e
            )

        self.sentence_label.setText(
            "Start signing..."
        )

    # ========================================================
    # PAUSE
    # ========================================================

    def pause_camera(self):

        self.camera_thread.paused = (
            not self.camera_thread.paused
        )

        if self.camera_thread.paused:

            self.pause_button.setText(
                "▶  RESUME"
            )

            self.camera_status.setText(
                "●  CAMERA PAUSED"
            )

            self.track_status.setText(
                "●  PAUSED"
            )

        else:

            self.pause_button.setText(
                "Ⅱ  PAUSE"
            )

            self.camera_status.setText(
                "●  CAMERA ONLINE"
            )

            self.track_status.setText(
                "●  TRACKING"
            )

    # ========================================================
    # CAMERA ERROR
    # ========================================================

    def show_camera_error(self, message):

        self.camera_status.setText(
            "●  CAMERA ERROR"
        )

        self.engine_label.setText(
            "●  CAMERA FAILURE"
        )

        self.status_label.setText(
            str(message)
        )

    # ========================================================
    # KEYBOARD
    # ========================================================

    def keyPressEvent(self, event):

        key = event.key()

        try:

            engine = (
                self.camera_thread.engine
            )

        except Exception:

            engine = None

        # EXIT
        if key == Qt.Key_Q:

            self.close()

        # CLEAR
        elif key == Qt.Key_C:

            self.clear_clicked()

        # SPEAK
        elif key == Qt.Key_S:

            self.speak_clicked()

        # SPACE
        elif key == Qt.Key_Space:

            if engine is not None:

                if hasattr(
                    engine,
                    "text_buffer"
                ):

                    if (
                        engine.text_buffer
                        and
                        not engine.text_buffer.endswith(
                            " "
                        )
                    ):

                        engine.text_buffer += " "

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):

        try:

            if self.camera_thread:

                self.camera_thread.stop()

        except Exception:

            pass

        event.accept()

    # ========================================================
    # STYLE
    # ========================================================

    def get_stylesheet(self):

        return """

        /* ====================================================
           GLOBAL
        ==================================================== */

        * {
            font-family:
                "Segoe UI",
                "Inter",
                sans-serif;
        }

        QMainWindow {
            background: #05070B;
        }

        QWidget {
            color: #E7EDF2;
        }

        #root {
            background: #05070B;
        }


        /* ====================================================
           TOP BAR
        ==================================================== */

        #topBar {
            background: #090D13;
            border: 1px solid #151E27;
            border-radius: 14px;
        }

        #logoMark {
            background: #00D9FF;
            color: #041016;
            border-radius: 8px;
            min-width: 32px;
            max-width: 32px;
            min-height: 32px;
            max-height: 32px;
            font-size: 17px;
            font-weight: 900;
        }

        #brand {
            color: #F0F7FA;
            font-size: 13px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #brandSub {
            color: #536572;
            font-size: 7px;
            font-weight: 700;
            letter-spacing: 1.4px;
        }

        #navItem {
            color: #465762;
            padding: 8px 10px;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #navItem[active="true"] {
            color: #00D9FF;
        }

        #engineStatus {
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 8px;
        }

        #statusDot {
            color: #35E0A4;
            font-size: 9px;
        }

        #engineText {
            color: #64DDB9;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }


        /* ====================================================
           SIDE RAIL
        ==================================================== */

        #sideRail {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 12px;
            min-width: 52px;
            max-width: 52px;
        }

        #railButton {
            background: transparent;
            border: 1px solid transparent;
            color: #50616C;
            border-radius: 8px;
            min-width: 34px;
            max-width: 34px;
            min-height: 38px;
            max-height: 38px;
            font-size: 15px;
            font-weight: 700;
        }

        #railButton:hover {
            background: #0D1B23;
            color: #00D9FF;
            border: 1px solid #173542;
        }


        /* ====================================================
           CAMERA WORKSPACE
        ==================================================== */

        #cameraWorkspace {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 14px;
        }

        #sectionTitle {
            color: #8B9AA4;
            font-size: 9px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #cameraOnline {
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 7px;
            color: #4EDCB1;
            padding: 5px 9px;
            font-size: 8px;
            font-weight: 800;
        }

        #videoContainer {
            background: #020407;
            border: 1px solid #1A2A34;
            border-radius: 11px;
        }

        #video {
            background: #010204;
            border-radius: 9px;
        }


        /* ====================================================
           CAMERA HUD
        ==================================================== */

        #hudGreen {
            color: #42E2A8;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #hudText {
            color: #657783;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }


        /* ====================================================
           METRICS
        ==================================================== */

        #metricBox {
            background: #090F15;
            border: 1px solid #17232C;
            border-radius: 8px;
        }

        #metricTitle {
            color: #4C5E69;
            font-size: 7px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #metricValue {
            color: #B5C4CC;
            font-size: 9px;
            font-weight: 850;
        }


        /* ====================================================
           INTELLIGENCE PANEL
        ==================================================== */

        #intelligencePanel {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 14px;
            min-width: 285px;
        }

        #confidence {
            color: #36DFA5;
            font-size: 13px;
            font-weight: 900;
        }


        /* ====================================================
           GIANT RECOGNITION
        ==================================================== */

        #recognitionDisplay {
            background: #060D13;
            border: 1px solid #18313D;
            border-radius: 12px;
        }

        #giantLetter {
            color: #00D9FF;
            font-size: 82px;
            font-weight: 900;
        }

        #recognitionStatus {
            color: #66808C;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1.5px;
        }


        /* ====================================================
           CONFIDENCE
        ==================================================== */

        #miniTitle {
            color: #61727D;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1.5px;
        }

        #confidenceBar {
            background: #070C11;
            border: 1px solid #182A34;
            border-radius: 3px;
            height: 5px;
        }

        #confidenceBar::chunk {
            background: #00D9FF;
            border-radius: 3px;
        }


        /* ====================================================
           LIVE INDICATOR
        ==================================================== */

        #liveIndicator {
            color: #43DDA8;
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 5px;
            padding: 3px 6px;
            font-size: 7px;
            font-weight: 900;
        }


        /* ====================================================
           TRANSLATION
        ==================================================== */

        #translationOutput {
            background: #05090D;
            border: 1px solid #17242D;
            border-radius: 10px;
            color: #ECF7FA;
            font-size: 17px;
            font-weight: 650;
            padding: 13px;
        }


        /* ====================================================
           BUTTONS
        ==================================================== */

        QPushButton {
            background: #0C141B;
            color: #AFC0C9;
            border: 1px solid #1B2B35;
            border-radius: 8px;
            padding: 9px;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        QPushButton:hover {
            background: #10212A;
            border-color: #00D9FF;
            color: #E9FBFF;
        }

        QPushButton:pressed {
            background: #071017;
        }

        #speakButton {
            background: #07333B;
            border: 1px solid #147083;
            color: #55E8FF;
        }

        #speakButton:hover {
            background: #0A4650;
            border-color: #55E8FF;
        }

        #clearButton {
            background: #211117;
            border: 1px solid #4A2630;
            color: #E8788B;
        }

        #clearButton:hover {
            background: #341820;
            border-color: #E8788B;
        }


        /* ====================================================
           COMMAND CARDS
        ==================================================== */

        #commandCard {
            background: #090F15;
            border: 1px solid #16252E;
            border-radius: 8px;
        }

        #commandCard:hover {
            background: #0C1B23;
            border-color: #215060;
        }

        #commandNumber {
            color: #3C515C;
            font-size: 7px;
            font-weight: 800;
        }

        #commandName {
            color: #C6D4DA;
            font-size: 8px;
            font-weight: 900;
        }

        #commandDesc {
            color: #536873;
            font-size: 7px;
        }


        /* ====================================================
           BOTTOM DOCK
        ==================================================== */

        #bottomDock {
            background: #090D13;
            border: 1px solid #151E27;
            border-radius: 10px;
        }

        #systemReady {
            color: #45DCA7;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #separator {
            color: #1C2932;
        }

        #shortcutBox {
            background: #070B10;
            border: 1px solid #151F27;
            border-radius: 6px;
        }

        #keyLabel {
            background: #15232C;
            color: #B8D0DA;
            border-radius: 4px;
            padding: 3px 5px;
            font-size: 7px;
            font-weight: 900;
        }

        #actionLabel {
            color: #51636E;
            font-size: 7px;
            font-weight: 700;
        }

        #pauseButton {
            background: #0D151C;
            color: #8EA2AD;
            border: 1px solid #20303A;
            padding: 7px 12px;
        }

        #pauseButton:hover {
            color: #00D9FF;
            border-color: #00D9FF;
        }


        /* ====================================================
           SCROLLBARS
        ==================================================== */

        QScrollBar:vertical {
            background: #070B10;
            width: 5px;
        }

        QScrollBar::handle:vertical {
            background: #1B3541;
            border-radius: 2px;
            min-height: 20px;
        }

        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {
            height: 0px;
        }

        """
The new UX structure

This is substantially different from the previous version:

┌──────────────────────────────────────────────────────────────────────┐
│ V  VOICEBRIDGE     01 VISION   02 TRANSLATE   03 VOICE    ● ONLINE  │
├───┬──────────────────────────────────────────────┬───────────────────┤
│   │                                              │                   │
│ ◉ │                                              │   RECOGNITION     │
│   │                                              │                   │
│ ✦ │              LIVE CAMERA                    │        A          │
│   │                                              │   ANALYZING SIGN  │
│ ▣ │                                              │                   │
│   │                                              │   CONFIDENCE 97%  │
│ ♬ │                                              │   █████████████   │
│   │                                              │                   │
│   │                                              │   TRANSLATION     │
│   │                                              │   HELLO WORLD     │
│   │                                              │                   │
│   │                                              │ [ SPEAK ] [CLEAR] │
├───┴──────────────────────────────────────────────┴───────────────────┤
│ ● AI PROCESSING   [SPACE] [C] [S] [Q]                 [Ⅱ PAUSE]      │
└──────────────────────────────────────────────────────────────────────┘

The important improvement is that the camera is now the primary workspace, while recognition and translation are secondary intelligence panels. That is much closer to how a professional computer-vision application should behave.

One small correction from the previous version: Qt.SmoothTransformation is visually nicer but can cost CPU while continuously scaling camera frames. For your i5 CPU setup, if FPS drops, change:

Qt.SmoothTransformation

to:

Qt.FastTransformation

That single change can matter more than humans would like to admit, because apparently even displaying a rectangle 30 times per second requires negotiating with physics.

# ============================================================
# ASL VOICEBRIDGE
# FUTURISTIC AI COMMAND CENTER UI
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("ASL VoiceBridge")
        self.resize(1500, 900)
        self.setMinimumSize(1100, 680)

        self.setStyleSheet(self.get_stylesheet())

        self.build_ui()

        # ----------------------------------------------------
        # CAMERA THREAD
        # ----------------------------------------------------

        self.camera_thread = CameraThread()

        self.camera_thread.frame_ready.connect(
            self.update_frame
        )

        self.camera_thread.camera_error.connect(
            self.show_camera_error
        )

        self.camera_thread.start()

    # ========================================================
    # MAIN UI
    # ========================================================

    def build_ui(self):

        central = QWidget()
        central.setObjectName("root")

        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)

        # ====================================================
        # TOP BAR
        # ====================================================

        top = QFrame()
        top.setObjectName("topBar")

        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(16, 10, 16, 10)
        top_layout.setSpacing(12)

        # Logo mark
        logo = QLabel("V")
        logo.setObjectName("logoMark")
        logo.setAlignment(Qt.AlignCenter)

        top_layout.addWidget(logo)

        # Brand
        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)

        brand = QLabel("VOICEBRIDGE")
        brand.setObjectName("brand")

        brand_sub = QLabel("REAL-TIME SIGN LANGUAGE INTERFACE")
        brand_sub.setObjectName("brandSub")

        brand_box.addWidget(brand)
        brand_box.addWidget(brand_sub)

        top_layout.addLayout(brand_box)

        top_layout.addSpacing(20)

        # Navigation
        nav_items = [
            ("01", "VISION", True),
            ("02", "TRANSLATE", False),
            ("03", "VOICE", False),
        ]

        for number, text, active in nav_items:

            nav = QLabel(
                f"{number}   {text}"
            )

            nav.setProperty(
                "active",
                active
            )

            nav.setObjectName("navItem")

            top_layout.addWidget(nav)

        top_layout.addStretch()

        # Engine
        engine_box = QFrame()
        engine_box.setObjectName("engineStatus")

        engine_layout = QHBoxLayout(engine_box)
        engine_layout.setContentsMargins(
            10, 5, 10, 5
        )
        engine_layout.setSpacing(7)

        engine_dot = QLabel("●")
        engine_dot.setObjectName("statusDot")

        engine_text = QLabel(
            "AI ENGINE  ONLINE"
        )

        engine_text.setObjectName(
            "engineText"
        )

        engine_layout.addWidget(engine_dot)
        engine_layout.addWidget(engine_text)

        top_layout.addWidget(engine_box)

        root.addWidget(top)

        # ====================================================
        # WORKSPACE
        # ====================================================

        workspace = QHBoxLayout()
        workspace.setSpacing(10)

        # ====================================================
        # LEFT MINI TOOLBAR
        # ====================================================

        rail = QFrame()
        rail.setObjectName("sideRail")

        rail_layout = QVBoxLayout(rail)

        rail_layout.setContentsMargins(
            7, 10, 7, 10
        )

        rail_layout.setSpacing(8)

        tools = [
            ("⌂", "HOME"),
            ("◉", "VISION"),
            ("✦", "AI"),
            ("▣", "WORDS"),
            ("♬", "VOICE"),
        ]

        for icon, name in tools:

            tool = QPushButton(icon)
            tool.setToolTip(name)
            tool.setObjectName("railButton")

            rail_layout.addWidget(tool)

        rail_layout.addStretch()

        settings = QPushButton("⚙")
        settings.setToolTip("Settings")
        settings.setObjectName("railButton")

        rail_layout.addWidget(settings)

        workspace.addWidget(rail)

        # ====================================================
        # CAMERA WORKSPACE
        # ====================================================

        camera_area = QFrame()
        camera_area.setObjectName("cameraWorkspace")

        camera_layout = QVBoxLayout(camera_area)

        camera_layout.setContentsMargins(
            10, 10, 10, 10
        )

        camera_layout.setSpacing(8)

        # Camera header
        camera_header = QHBoxLayout()

        feed_title = QLabel(
            "VISION / LIVE CAPTURE"
        )

        feed_title.setObjectName(
            "sectionTitle"
        )

        camera_header.addWidget(
            feed_title
        )

        camera_header.addStretch()

        self.camera_status = QLabel(
            "●  CAMERA ONLINE"
        )

        self.camera_status.setObjectName(
            "cameraOnline"
        )

        camera_header.addWidget(
            self.camera_status
        )

        camera_layout.addLayout(
            camera_header
        )

        # ----------------------------------------------------
        # VIDEO CONTAINER
        # ----------------------------------------------------

        video_container = QFrame()
        video_container.setObjectName(
            "videoContainer"
        )

        video_layout = QVBoxLayout(
            video_container
        )

        video_layout.setContentsMargins(
            2, 2, 2, 2
        )

        # Camera
        self.video_label = QLabel()

        self.video_label.setAlignment(
            Qt.AlignCenter
        )

        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.video_label.setObjectName(
            "video"
        )

        video_layout.addWidget(
            self.video_label
        )

        # ----------------------------------------------------
        # HUD OVERLAY INFORMATION
        # ----------------------------------------------------

        hud = QHBoxLayout()

        self.track_status = QLabel(
            "● TRACKING"
        )

        self.track_status.setObjectName(
            "hudGreen"
        )

        self.hands_status = QLabel(
            "HANDS  0"
        )

        self.hands_status.setObjectName(
            "hudText"
        )

        self.fps_label = QLabel(
            "00 FPS"
        )

        self.fps_label.setObjectName(
            "hudText"
        )

        hud.addWidget(
            self.track_status
        )

        hud.addSpacing(15)

        hud.addWidget(
            self.hands_status
        )

        hud.addStretch()

        hud.addWidget(
            self.fps_label
        )

        video_layout.addLayout(
            hud
        )

        camera_layout.addWidget(
            video_container,
            1
        )

        # ====================================================
        # CAMERA BOTTOM METRICS
        # ====================================================

        metrics = QHBoxLayout()

        metric_data = [
            ("MODEL", "MLP-ASL"),
            ("TRACKER", "MEDIAPIPE"),
            ("RUNTIME", "ONNX"),
            ("MODE", "REAL-TIME"),
        ]

        self.metric_labels = {}

        for title, value in metric_data:

            box = QFrame()
            box.setObjectName(
                "metricBox"
            )

            box_layout = QVBoxLayout(box)

            box_layout.setContentsMargins(
                10, 7, 10, 7
            )

            box_layout.setSpacing(1)

            t = QLabel(title)
            t.setObjectName(
                "metricTitle"
            )

            v = QLabel(value)
            v.setObjectName(
                "metricValue"
            )

            box_layout.addWidget(t)
            box_layout.addWidget(v)

            metrics.addWidget(box)

            self.metric_labels[
                title
            ] = v

        camera_layout.addLayout(
            metrics
        )

        workspace.addWidget(
            camera_area,
            5
        )

        # ====================================================
        # RIGHT INTELLIGENCE PANEL
        # ====================================================

        intelligence = QFrame()
        intelligence.setObjectName(
            "intelligencePanel"
        )

        intelligence_layout = QVBoxLayout(
            intelligence
        )

        intelligence_layout.setContentsMargins(
            12, 12, 12, 12
        )

        intelligence_layout.setSpacing(10)

        # ----------------------------------------------------
        # RECOGNITION HEADER
        # ----------------------------------------------------

        recognition_header = QHBoxLayout()

        recognition_title = QLabel(
            "RECOGNITION"
        )

        recognition_title.setObjectName(
            "sectionTitle"
        )

        recognition_header.addWidget(
            recognition_title
        )

        recognition_header.addStretch()

        self.confidence_label = QLabel(
            "0%"
        )

        self.confidence_label.setObjectName(
            "confidence"
        )

        recognition_header.addWidget(
            self.confidence_label
        )

        intelligence_layout.addLayout(
            recognition_header
        )

        # ----------------------------------------------------
        # GIANT LETTER DISPLAY
        # ----------------------------------------------------

        recognition_display = QFrame()

        recognition_display.setObjectName(
            "recognitionDisplay"
        )

        display_layout = QVBoxLayout(
            recognition_display
        )

        display_layout.setContentsMargins(
            10, 16, 10, 16
        )

        display_layout.setSpacing(2)

        self.sign_label = QLabel("—")

        self.sign_label.setObjectName(
            "giantLetter"
        )

        self.sign_label.setAlignment(
            Qt.AlignCenter
        )

        display_layout.addWidget(
            self.sign_label
        )

        self.status_label = QLabel(
            "WAITING FOR GESTURE"
        )

        self.status_label.setObjectName(
            "recognitionStatus"
        )

        self.status_label.setAlignment(
            Qt.AlignCenter
        )

        display_layout.addWidget(
            self.status_label
        )

        intelligence_layout.addWidget(
            recognition_display
        )

        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence_title = QLabel(
            "MODEL CONFIDENCE"
        )

        confidence_title.setObjectName(
            "miniTitle"
        )

        intelligence_layout.addWidget(
            confidence_title
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0,
            100
        )

        self.confidence_bar.setValue(
            0
        )

        self.confidence_bar.setTextVisible(
            False
        )

        self.confidence_bar.setObjectName(
            "confidenceBar"
        )

        intelligence_layout.addWidget(
            self.confidence_bar
        )

        # ----------------------------------------------------
        # TRANSCRIPTION
        # ----------------------------------------------------

        transcription_header = QHBoxLayout()

        transcription_title = QLabel(
            "TRANSLATION OUTPUT"
        )

        transcription_title.setObjectName(
            "miniTitle"
        )

        transcription_header.addWidget(
            transcription_title
        )

        transcription_header.addStretch()

        live = QLabel("LIVE")
        live.setObjectName(
            "liveIndicator"
        )

        transcription_header.addWidget(
            live
        )

        intelligence_layout.addLayout(
            transcription_header
        )

        self.sentence_label = QLabel(
            "Start signing..."
        )

        self.sentence_label.setWordWrap(
            True
        )

        self.sentence_label.setAlignment(
            Qt.AlignLeft |
            Qt.AlignTop
        )

        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.sentence_label.setObjectName(
            "translationOutput"
        )

        intelligence_layout.addWidget(
            self.sentence_label,
            1
        )

        # ----------------------------------------------------
        # ACTION BUTTONS
        # ----------------------------------------------------

        action_row = QHBoxLayout()
        action_row.setSpacing(7)

        self.speak_button = QPushButton(
            "▶  SPEAK"
        )

        self.speak_button.setObjectName(
            "speakButton"
        )

        self.speak_button.clicked.connect(
            self.speak_clicked
        )

        self.clear_button = QPushButton(
            "CLEAR"
        )

        self.clear_button.setObjectName(
            "clearButton"
        )

        self.clear_button.clicked.connect(
            self.clear_clicked
        )

        action_row.addWidget(
            self.speak_button,
            2
        )

        action_row.addWidget(
            self.clear_button,
            1
        )

        intelligence_layout.addLayout(
            action_row
        )

        # ----------------------------------------------------
        # GESTURE COMMANDS
        # ----------------------------------------------------

        commands_title = QLabel(
            "GESTURE COMMANDS"
        )

        commands_title.setObjectName(
            "miniTitle"
        )

        intelligence_layout.addWidget(
            commands_title
        )

        commands = [
            ("01", "LETTER", "ASL alphabet"),
            ("02", "SPACE", "Thumbs up"),
            ("03", "CLEAR", "Clear sentence"),
            ("04", "SPEAK", "Voice output"),
        ]

        command_grid = QGridLayout()
        command_grid.setSpacing(6)

        for i, (num, name, desc) in enumerate(
            commands
        ):

            command = QFrame()

            command.setObjectName(
                "commandCard"
            )

            command_layout = QVBoxLayout(
                command
            )

            command_layout.setContentsMargins(
                8, 6, 8, 6
            )

            command_layout.setSpacing(1)

            number = QLabel(num)
            number.setObjectName(
                "commandNumber"
            )

            command_name = QLabel(name)
            command_name.setObjectName(
                "commandName"
            )

            command_desc = QLabel(desc)
            command_desc.setObjectName(
                "commandDesc"
            )

            command_layout.addWidget(
                number
            )

            command_layout.addWidget(
                command_name
            )

            command_layout.addWidget(
                command_desc
            )

            command_grid.addWidget(
                command,
                i // 2,
                i % 2
            )

        intelligence_layout.addLayout(
            command_grid
        )

        workspace.addWidget(
            intelligence,
            2
        )

        root.addLayout(
            workspace,
            1
        )

        # ====================================================
        # BOTTOM CONTROL DOCK
        # ====================================================

        dock = QFrame()
        dock.setObjectName(
            "bottomDock"
        )

        dock_layout = QHBoxLayout(dock)

        dock_layout.setContentsMargins(
            12, 8, 12, 8
        )

        dock_layout.setSpacing(10)

        # Status
        self.engine_label = QLabel(
            "●  SYSTEM READY"
        )

        self.engine_label.setObjectName(
            "systemReady"
        )

        dock_layout.addWidget(
            self.engine_label
        )

        dock_layout.addSpacing(15)

        separator = QFrame()
        separator.setFrameShape(
            QFrame.VLine
        )

        separator.setObjectName(
            "separator"
        )

        dock_layout.addWidget(
            separator
        )

        # Shortcut indicators
        shortcuts = [
            ("SPACE", "ADD SPACE"),
            ("C", "CLEAR"),
            ("S", "SPEAK"),
            ("Q", "EXIT"),
        ]

        for key, action in shortcuts:

            shortcut_box = QFrame()

            shortcut_box.setObjectName(
                "shortcutBox"
            )

            shortcut_layout = QHBoxLayout(
                shortcut_box
            )

            shortcut_layout.setContentsMargins(
                6, 3, 6, 3
            )

            shortcut_layout.setSpacing(5)

            key_label = QLabel(key)
            key_label.setObjectName(
                "keyLabel"
            )

            action_label = QLabel(action)
            action_label.setObjectName(
                "actionLabel"
            )

            shortcut_layout.addWidget(
                key_label
            )

            shortcut_layout.addWidget(
                action_label
            )

            dock_layout.addWidget(
                shortcut_box
            )

        dock_layout.addStretch()

        # Pause
        self.pause_button = QPushButton(
            "Ⅱ  PAUSE"
        )

        self.pause_button.setObjectName(
            "pauseButton"
        )

        self.pause_button.clicked.connect(
            self.pause_camera
        )

        dock_layout.addWidget(
            self.pause_button
        )

        root.addWidget(
            dock
        )

    # ========================================================
    # FRAME UPDATE
    # ========================================================

    @Slot(QImage, dict)
    def update_frame(self, image, data):

        if image is not None:

            pixmap = QPixmap.fromImage(
                image
            )

            target_size = (
                self.video_label.size()
            )

            if (
                target_size.width() > 10
                and
                target_size.height() > 10
            ):

                pixmap = pixmap.scaled(
                    target_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )

            self.video_label.setPixmap(
                pixmap
            )

        # ====================================================
        # RECOGNITION
        # ====================================================

        sign = data.get(
            "sign",
            "—"
        )

        confidence = float(
            data.get(
                "confidence",
                0
            )
        )

        percentage = max(
            0,
            min(
                100,
                int(confidence * 100)
            )
        )

        self.sign_label.setText(
            str(sign)
        )

        self.confidence_label.setText(
            f"{percentage}%"
        )

        self.confidence_bar.setValue(
            percentage
        )

        # ====================================================
        # STATUS
        # ====================================================

        status = data.get(
            "status",
            "SHOW YOUR HAND"
        )

        status_map = {

            "SHOW YOUR HAND":
                "WAITING FOR GESTURE",

            "RECOGNIZING":
                "ANALYZING SIGN",

            "LETTER ADDED":
                "CHARACTER ACCEPTED",

            "SPACE GESTURE":
                "ADDING SPACE",

            "CLEAR GESTURE":
                "CLEAR COMMAND",

            "SPEAK GESTURE":
                "GENERATING VOICE",
        }

        self.status_label.setText(
            status_map.get(
                status,
                status
            )
        )

        # ====================================================
        # SENTENCE
        # ====================================================

        sentence = data.get(
            "sentence",
            ""
        )

        if sentence:

            self.sentence_label.setText(
                sentence
            )

        else:

            self.sentence_label.setText(
                "Start signing..."
            )

        # ====================================================
        # FPS
        # ====================================================

        fps = float(
            data.get(
                "fps",
                0
            )
        )

        self.fps_label.setText(
            f"{fps:.0f} FPS"
        )

        # ====================================================
        # HAND COUNT
        # ====================================================

        hands = int(
            data.get(
                "hands",
                0
            )
        )

        self.hands_status.setText(
            f"HANDS  {hands}"
        )

        # ====================================================
        # TRACKING STATUS
        # ====================================================

        if hands > 0:

            self.track_status.setText(
                "● TRACKING ACTIVE"
            )

        else:

            self.track_status.setText(
                "● WAITING"
            )

        # ====================================================
        # ENGINE STATUS
        # ====================================================

        if hands > 0:

            self.engine_label.setText(
                "●  AI PROCESSING"
            )

        else:

            self.engine_label.setText(
                "●  SYSTEM READY"
            )

    # ========================================================
    # SPEAK
    # ========================================================

    def speak_clicked(self):

        try:

            self.camera_thread.engine.speak_sentence()

        except Exception as e:

            print(
                "Speech error:",
                e
            )

    # ========================================================
    # CLEAR
    # ========================================================

    def clear_clicked(self):

        try:

            self.camera_thread.engine.clear_sentence()

        except Exception as e:

            print(
                "Clear error:",
                e
            )

        self.sentence_label.setText(
            "Start signing..."
        )

    # ========================================================
    # PAUSE
    # ========================================================

    def pause_camera(self):

        self.camera_thread.paused = (
            not self.camera_thread.paused
        )

        if self.camera_thread.paused:

            self.pause_button.setText(
                "▶  RESUME"
            )

            self.camera_status.setText(
                "●  CAMERA PAUSED"
            )

            self.track_status.setText(
                "●  PAUSED"
            )

        else:

            self.pause_button.setText(
                "Ⅱ  PAUSE"
            )

            self.camera_status.setText(
                "●  CAMERA ONLINE"
            )

            self.track_status.setText(
                "●  TRACKING"
            )

    # ========================================================
    # CAMERA ERROR
    # ========================================================

    def show_camera_error(self, message):

        self.camera_status.setText(
            "●  CAMERA ERROR"
        )

        self.engine_label.setText(
            "●  CAMERA FAILURE"
        )

        self.status_label.setText(
            str(message)
        )

    # ========================================================
    # KEYBOARD
    # ========================================================

    def keyPressEvent(self, event):

        key = event.key()

        try:

            engine = (
                self.camera_thread.engine
            )

        except Exception:

            engine = None

        # EXIT
        if key == Qt.Key_Q:

            self.close()

        # CLEAR
        elif key == Qt.Key_C:

            self.clear_clicked()

        # SPEAK
        elif key == Qt.Key_S:

            self.speak_clicked()

        # SPACE
        elif key == Qt.Key_Space:

            if engine is not None:

                if hasattr(
                    engine,
                    "text_buffer"
                ):

                    if (
                        engine.text_buffer
                        and
                        not engine.text_buffer.endswith(
                            " "
                        )
                    ):

                        engine.text_buffer += " "

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):

        try:

            if self.camera_thread:

                self.camera_thread.stop()

        except Exception:

            pass

        event.accept()

    # ========================================================
    # STYLE
    # ========================================================

    def get_stylesheet(self):

        return """

        /* ====================================================
           GLOBAL
        ==================================================== */

        * {
            font-family:
                "Segoe UI",
                "Inter",
                sans-serif;
        }

        QMainWindow {
            background: #05070B;
        }

        QWidget {
            color: #E7EDF2;
        }

        #root {
            background: #05070B;
        }


        /* ====================================================
           TOP BAR
        ==================================================== */

        #topBar {
            background: #090D13;
            border: 1px solid #151E27;
            border-radius: 14px;
        }

        #logoMark {
            background: #00D9FF;
            color: #041016;
            border-radius: 8px;
            min-width: 32px;
            max-width: 32px;
            min-height: 32px;
            max-height: 32px;
            font-size: 17px;
            font-weight: 900;
        }

        #brand {
            color: #F0F7FA;
            font-size: 13px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #brandSub {
            color: #536572;
            font-size: 7px;
            font-weight: 700;
            letter-spacing: 1.4px;
        }

        #navItem {
            color: #465762;
            padding: 8px 10px;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #navItem[active="true"] {
            color: #00D9FF;
        }

        #engineStatus {
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 8px;
        }

        #statusDot {
            color: #35E0A4;
            font-size: 9px;
        }

        #engineText {
            color: #64DDB9;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }


        /* ====================================================
           SIDE RAIL
        ==================================================== */

        #sideRail {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 12px;
            min-width: 52px;
            max-width: 52px;
        }

        #railButton {
            background: transparent;
            border: 1px solid transparent;
            color: #50616C;
            border-radius: 8px;
            min-width: 34px;
            max-width: 34px;
            min-height: 38px;
            max-height: 38px;
            font-size: 15px;
            font-weight: 700;
        }

        #railButton:hover {
            background: #0D1B23;
            color: #00D9FF;
            border: 1px solid #173542;
        }


        /* ====================================================
           CAMERA WORKSPACE
        ==================================================== */

        #cameraWorkspace {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 14px;
        }

        #sectionTitle {
            color: #8B9AA4;
            font-size: 9px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #cameraOnline {
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 7px;
            color: #4EDCB1;
            padding: 5px 9px;
            font-size: 8px;
            font-weight: 800;
        }

        #videoContainer {
            background: #020407;
            border: 1px solid #1A2A34;
            border-radius: 11px;
        }

        #video {
            background: #010204;
            border-radius: 9px;
        }


        /* ====================================================
           CAMERA HUD
        ==================================================== */

        #hudGreen {
            color: #42E2A8;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #hudText {
            color: #657783;
            font-size: 8px;
            font-weight: 800;
            letter-spacing: 1px;
        }


        /* ====================================================
           METRICS
        ==================================================== */

        #metricBox {
            background: #090F15;
            border: 1px solid #17232C;
            border-radius: 8px;
        }

        #metricTitle {
            color: #4C5E69;
            font-size: 7px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        #metricValue {
            color: #B5C4CC;
            font-size: 9px;
            font-weight: 850;
        }


        /* ====================================================
           INTELLIGENCE PANEL
        ==================================================== */

        #intelligencePanel {
            background: #080C11;
            border: 1px solid #151E27;
            border-radius: 14px;
            min-width: 285px;
        }

        #confidence {
            color: #36DFA5;
            font-size: 13px;
            font-weight: 900;
        }


        /* ====================================================
           GIANT RECOGNITION
        ==================================================== */

        #recognitionDisplay {
            background: #060D13;
            border: 1px solid #18313D;
            border-radius: 12px;
        }

        #giantLetter {
            color: #00D9FF;
            font-size: 82px;
            font-weight: 900;
        }

        #recognitionStatus {
            color: #66808C;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1.5px;
        }


        /* ====================================================
           CONFIDENCE
        ==================================================== */

        #miniTitle {
            color: #61727D;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1.5px;
        }

        #confidenceBar {
            background: #070C11;
            border: 1px solid #182A34;
            border-radius: 3px;
            height: 5px;
        }

        #confidenceBar::chunk {
            background: #00D9FF;
            border-radius: 3px;
        }


        /* ====================================================
           LIVE INDICATOR
        ==================================================== */

        #liveIndicator {
            color: #43DDA8;
            background: #071A17;
            border: 1px solid #164B41;
            border-radius: 5px;
            padding: 3px 6px;
            font-size: 7px;
            font-weight: 900;
        }


        /* ====================================================
           TRANSLATION
        ==================================================== */

        #translationOutput {
            background: #05090D;
            border: 1px solid #17242D;
            border-radius: 10px;
            color: #ECF7FA;
            font-size: 17px;
            font-weight: 650;
            padding: 13px;
        }


        /* ====================================================
           BUTTONS
        ==================================================== */

        QPushButton {
            background: #0C141B;
            color: #AFC0C9;
            border: 1px solid #1B2B35;
            border-radius: 8px;
            padding: 9px;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        QPushButton:hover {
            background: #10212A;
            border-color: #00D9FF;
            color: #E9FBFF;
        }

        QPushButton:pressed {
            background: #071017;
        }

        #speakButton {
            background: #07333B;
            border: 1px solid #147083;
            color: #55E8FF;
        }

        #speakButton:hover {
            background: #0A4650;
            border-color: #55E8FF;
        }

        #clearButton {
            background: #211117;
            border: 1px solid #4A2630;
            color: #E8788B;
        }

        #clearButton:hover {
            background: #341820;
            border-color: #E8788B;
        }


        /* ====================================================
           COMMAND CARDS
        ==================================================== */

        #commandCard {
            background: #090F15;
            border: 1px solid #16252E;
            border-radius: 8px;
        }

        #commandCard:hover {
            background: #0C1B23;
            border-color: #215060;
        }

        #commandNumber {
            color: #3C515C;
            font-size: 7px;
            font-weight: 800;
        }

        #commandName {
            color: #C6D4DA;
            font-size: 8px;
            font-weight: 900;
        }

        #commandDesc {
            color: #536873;
            font-size: 7px;
        }


        /* ====================================================
           BOTTOM DOCK
        ==================================================== */

        #bottomDock {
            background: #090D13;
            border: 1px solid #151E27;
            border-radius: 10px;
        }

        #systemReady {
            color: #45DCA7;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #separator {
            color: #1C2932;
        }

        #shortcutBox {
            background: #070B10;
            border: 1px solid #151F27;
            border-radius: 6px;
        }

        #keyLabel {
            background: #15232C;
            color: #B8D0DA;
            border-radius: 4px;
            padding: 3px 5px;
            font-size: 7px;
            font-weight: 900;
        }

        #actionLabel {
            color: #51636E;
            font-size: 7px;
            font-weight: 700;
        }

        #pauseButton {
            background: #0D151C;
            color: #8EA2AD;
            border: 1px solid #20303A;
            padding: 7px 12px;
        }

        #pauseButton:hover {
            color: #00D9FF;
            border-color: #00D9FF;
        }


        /* ====================================================
           SCROLLBARS
        ==================================================== */

        QScrollBar:vertical {
            background: #070B10;
            width: 5px;
        }

        QScrollBar::handle:vertical {
            background: #1B3541;
            border-radius: 2px;
            min-height: 20px;
        }

        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {
            height: 0px;
        }

        """



remove all error and give me full code

Your current GUI is structurally decent, but it has a few Qt gremlins lurking around it, and some layout choices make the interface more cramped than it needs to be. Humanity invented responsive design and then proceeded to ignore it.

Below is a cleaned, error-resistant, complete MainWindow class that keeps your existing CameraThread, engine, frame_ready, camera_error, speak_sentence(), clear_sentence(), and stop() interfaces intact.

It also gives the app a completely different UI direction: a polished dark command-center interface with a large camera stage, floating recognition card, live transcription workspace, system telemetry, and responsive sizing.

Important: This is the complete GUI portion. Your existing CameraThread and ASL recognition engine should remain above this class.

# ============================================================
# ASL VOICEBRIDGE
# NEXT-GEN AI SIGN LANGUAGE COMMAND CENTER
# ============================================================

'''
import sys

from PySide6.QtCore import (
    Qt,
    QThread,
    Signal,
    Slot,
    QSize,
)

from PySide6.QtGui import (
    QImage,
    QPixmap,
    QFont,
)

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
)

from maingui3 import CameraThread


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # WINDOW
        # ----------------------------------------------------

        self.setWindowTitle(
            "ASL VoiceBridge | AI Sign Language Command Center"
        )

        self.resize(1500, 900)
        self.setMinimumSize(1100, 680)

        self.setStyleSheet(
            self.get_stylesheet()
        )

        # ----------------------------------------------------
        # UI
        # ----------------------------------------------------

        self.build_ui()

        # ----------------------------------------------------
        # CAMERA THREAD
        # ----------------------------------------------------

        self.camera_thread = CameraThread()

        self.camera_thread.frame_ready.connect(
            self.update_frame
        )

        self.camera_thread.camera_error.connect(
            self.show_camera_error
        )

        self.camera_thread.start()

    # ========================================================
    # BUILD UI
    # ========================================================

    def build_ui(self):

        central = QWidget()
        central.setObjectName("root")

        self.setCentralWidget(central)

        root = QVBoxLayout(central)

        root.setContentsMargins(
            18,
            16,
            18,
            14
        )

        root.setSpacing(12)

        # ====================================================
        # HEADER
        # ====================================================

        header = QFrame()
        header.setObjectName("header")

        header_layout = QHBoxLayout(header)

        header_layout.setContentsMargins(
            16,
            11,
            16,
            11
        )

        header_layout.setSpacing(12)

        # ----------------------------------------------------
        # BRAND MARK
        # ----------------------------------------------------

        logo = QLabel("VB")

        logo.setObjectName(
            "logo"
        )

        logo.setAlignment(
            Qt.AlignCenter
        )

        logo.setFixedSize(
            42,
            42
        )

        header_layout.addWidget(
            logo
        )

        # ----------------------------------------------------
        # BRAND
        # ----------------------------------------------------

        brand_layout = QVBoxLayout()

        brand_layout.setSpacing(1)

        brand = QLabel(
            "VOICEBRIDGE"
        )

        brand.setObjectName(
            "brand"
        )

        brand_subtitle = QLabel(
            "AI SIGN LANGUAGE TRANSLATION"
        )

        brand_subtitle.setObjectName(
            "brandSubtitle"
        )

        brand_layout.addWidget(
            brand
        )

        brand_layout.addWidget(
            brand_subtitle
        )

        header_layout.addLayout(
            brand_layout
        )

        # ----------------------------------------------------
        # NAV
        # ----------------------------------------------------

        header_layout.addSpacing(30)

        nav_items = [
            ("01", "VISION", True),
            ("02", "TRANSLATE", False),
            ("03", "VOICE", False),
        ]

        for number, text, active in nav_items:

            nav = QLabel(
                f"{number}  {text}"
            )

            nav.setObjectName(
                "nav"
            )

            nav.setProperty(
                "active",
                "true" if active else "false"
            )

            header_layout.addWidget(
                nav
            )

        header_layout.addStretch()

        # ----------------------------------------------------
        # ENGINE STATUS
        # ----------------------------------------------------

        engine_status = QFrame()

        engine_status.setObjectName(
            "engineStatus"
        )

        engine_status_layout = QHBoxLayout(
            engine_status
        )

        engine_status_layout.setContentsMargins(
            10,
            6,
            12,
            6
        )

        engine_status_layout.setSpacing(7)

        self.engine_dot = QLabel(
            "●"
        )

        self.engine_dot.setObjectName(
            "engineDot"
        )

        self.engine_status_text = QLabel(
            "AI ENGINE  ONLINE"
        )

        self.engine_status_text.setObjectName(
            "engineStatusText"
        )

        engine_status_layout.addWidget(
            self.engine_dot
        )

        engine_status_layout.addWidget(
            self.engine_status_text
        )

        header_layout.addWidget(
            engine_status
        )

        root.addWidget(
            header
        )

        # ====================================================
        # MAIN WORKSPACE
        # ====================================================

        workspace = QHBoxLayout()

        workspace.setSpacing(12)

        # ====================================================
        # LEFT SIDEBAR
        # ====================================================

        sidebar = QFrame()

        sidebar.setObjectName(
            "sidebar"
        )

        sidebar.setFixedWidth(
            64
        )

        sidebar_layout = QVBoxLayout(
            sidebar
        )

        sidebar_layout.setContentsMargins(
            8,
            10,
            8,
            10
        )

        sidebar_layout.setSpacing(
            8
        )

        # ----------------------------------------------------
        # SIDEBAR BUTTONS
        # ----------------------------------------------------

        sidebar_items = [
            ("⌂", "HOME"),
            ("◉", "VISION"),
            ("✦", "AI ENGINE"),
            ("▣", "TRANSLATION"),
            ("♫", "VOICE"),
        ]

        for icon, tooltip in sidebar_items:

            button = QPushButton(
                icon
            )

            button.setObjectName(
                "sidebarButton"
            )

            button.setToolTip(
                tooltip
            )

            button.setFixedSize(
                46,
                46
            )

            sidebar_layout.addWidget(
                button
            )

        sidebar_layout.addStretch()

        settings = QPushButton(
            "⚙"
        )

        settings.setObjectName(
            "sidebarButton"
        )

        settings.setToolTip(
            "Settings"
        )

        settings.setFixedSize(
            46,
            46
        )

        sidebar_layout.addWidget(
            settings
        )

        workspace.addWidget(
            sidebar
        )

        # ====================================================
        # CAMERA AREA
        # ====================================================

        camera_panel = QFrame()

        camera_panel.setObjectName(
            "cameraPanel"
        )

        camera_layout = QVBoxLayout(
            camera_panel
        )

        camera_layout.setContentsMargins(
            12,
            12,
            12,
            12
        )

        camera_layout.setSpacing(
            10
        )

        # ----------------------------------------------------
        # CAMERA HEADER
        # ----------------------------------------------------

        camera_header = QHBoxLayout()

        camera_title_layout = QVBoxLayout()

        camera_title_layout.setSpacing(
            1
        )

        camera_title = QLabel(
            "LIVE VISION"
        )

        camera_title.setObjectName(
            "cameraTitle"
        )

        camera_subtitle = QLabel(
            "REAL-TIME HAND LANDMARK ANALYSIS"
        )

        camera_subtitle.setObjectName(
            "cameraSubtitle"
        )

        camera_title_layout.addWidget(
            camera_title
        )

        camera_title_layout.addWidget(
            camera_subtitle
        )

        camera_header.addLayout(
            camera_title_layout
        )

        camera_header.addStretch()

        # ----------------------------------------------------
        # CAMERA STATUS
        # ----------------------------------------------------

        self.camera_status = QLabel(
            "●  CAMERA ONLINE"
        )

        self.camera_status.setObjectName(
            "cameraStatus"
        )

        camera_header.addWidget(
            self.camera_status
        )

        camera_layout.addLayout(
            camera_header
        )

        # ====================================================
        # VIDEO STAGE
        # ====================================================

        video_stage = QFrame()

        video_stage.setObjectName(
            "videoStage"
        )

        video_layout = QVBoxLayout(
            video_stage
        )

        video_layout.setContentsMargins(
            2,
            2,
            2,
            2
        )

        video_layout.setSpacing(
            0
        )

        # ----------------------------------------------------
        # VIDEO
        # ----------------------------------------------------

        self.video_label = QLabel()

        self.video_label.setAlignment(
            Qt.AlignCenter
        )

        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.video_label.setMinimumSize(
            200,
            200
        )

        self.video_label.setObjectName(
            "video"
        )

        video_layout.addWidget(
            self.video_label,
            1
        )

        # ----------------------------------------------------
        # VIDEO HUD
        # ----------------------------------------------------

        hud = QFrame()

        hud.setObjectName(
            "videoHud"
        )

        hud_layout = QHBoxLayout(
            hud
        )

        hud_layout.setContentsMargins(
            12,
            7,
            12,
            7
        )

        hud_layout.setSpacing(
            14
        )

        self.tracking_label = QLabel(
            "●  TRACKING"
        )

        self.tracking_label.setObjectName(
            "trackingLabel"
        )

        self.hands_label = QLabel(
            "HANDS  0"
        )

        self.hands_label.setObjectName(
            "hudLabel"
        )

        self.fps_label = QLabel(
            "00 FPS"
        )

        self.fps_label.setObjectName(
            "hudLabel"
        )

        self.resolution_label = QLabel(
            "VISION ACTIVE"
        )

        self.resolution_label.setObjectName(
            "hudLabel"
        )

        hud_layout.addWidget(
            self.tracking_label
        )

        hud_layout.addWidget(
            self.hands_label
        )

        hud_layout.addStretch()

        hud_layout.addWidget(
            self.resolution_label
        )

        hud_layout.addWidget(
            self.fps_label
        )

        video_layout.addWidget(
            hud
        )

        camera_layout.addWidget(
            video_stage,
            1
        )

        # ====================================================
        # SYSTEM TELEMETRY
        # ====================================================

        telemetry = QHBoxLayout()

        telemetry.setSpacing(
            8
        )

        telemetry_data = [
            ("MODEL", "MLP-ASL"),
            ("TRACKER", "MEDIAPIPE"),
            ("RUNTIME", "ONNX"),
            ("MODE", "REAL-TIME"),
        ]

        self.telemetry_values = {}

        for title, value in telemetry_data:

            card = QFrame()

            card.setObjectName(
                "telemetryCard"
            )

            card_layout = QVBoxLayout(
                card
            )

            card_layout.setContentsMargins(
                10,
                8,
                10,
                8
            )

            card_layout.setSpacing(
                2
            )

            title_label = QLabel(
                title
            )

            title_label.setObjectName(
                "telemetryTitle"
            )

            value_label = QLabel(
                value
            )

            value_label.setObjectName(
                "telemetryValue"
            )

            card_layout.addWidget(
                title_label
            )

            card_layout.addWidget(
                value_label
            )

            telemetry.addWidget(
                card
            )

            self.telemetry_values[
                title
            ] = value_label

        camera_layout.addLayout(
            telemetry
        )

        # ----------------------------------------------------
        # CAMERA HINT
        # ----------------------------------------------------

        hint = QLabel(
            "ONE HAND  •  SIGN LETTERS     "
            "THUMBS UP  •  SPACE     "
            "TWO HANDS  •  COMMAND"
        )

        hint.setObjectName(
            "cameraHint"
        )

        hint.setAlignment(
            Qt.AlignCenter
        )

        camera_layout.addWidget(
            hint
        )

        workspace.addWidget(
            camera_panel,
            7
        )

        # ====================================================
        # RIGHT INTELLIGENCE PANEL
        # ====================================================

        intelligence = QFrame()

        intelligence.setObjectName(
            "intelligence"
        )

        intelligence.setMinimumWidth(
            320
        )

        intelligence_layout = QVBoxLayout(
            intelligence
        )

        intelligence_layout.setContentsMargins(
            14,
            14,
            14,
            14
        )

        intelligence_layout.setSpacing(
            11
        )

        # ====================================================
        # RECOGNITION HEADER
        # ====================================================

        recognition_header = QHBoxLayout()

        recognition_title = QLabel(
            "RECOGNITION"
        )

        recognition_title.setObjectName(
            "panelTitle"
        )

        recognition_header.addWidget(
            recognition_title
        )

        recognition_header.addStretch()

        self.confidence_label = QLabel(
            "0%"
        )

        self.confidence_label.setObjectName(
            "confidenceValue"
        )

        recognition_header.addWidget(
            self.confidence_label
        )

        intelligence_layout.addLayout(
            recognition_header
        )

        # ====================================================
        # RECOGNITION DISPLAY
        # ====================================================

        recognition_card = QFrame()

        recognition_card.setObjectName(
            "recognitionCard"
        )

        recognition_layout = QVBoxLayout(
            recognition_card
        )

        recognition_layout.setContentsMargins(
            10,
            14,
            10,
            14
        )

        recognition_layout.setSpacing(
            2
        )

        recognition_caption = QLabel(
            "DETECTED SIGN"
        )

        recognition_caption.setObjectName(
            "detectedCaption"
        )

        recognition_caption.setAlignment(
            Qt.AlignCenter
        )

        recognition_layout.addWidget(
            recognition_caption
        )

        self.sign_label = QLabel(
            "—"
        )

        self.sign_label.setObjectName(
            "signDisplay"
        )

        self.sign_label.setAlignment(
            Qt.AlignCenter
        )

        self.sign_label.setMinimumHeight(
            110
        )

        recognition_layout.addWidget(
            self.sign_label
        )

        self.status_label = QLabel(
            "WAITING FOR GESTURE"
        )

        self.status_label.setObjectName(
            "statusDisplay"
        )

        self.status_label.setAlignment(
            Qt.AlignCenter
        )

        recognition_layout.addWidget(
            self.status_label
        )

        intelligence_layout.addWidget(
            recognition_card
        )

        # ====================================================
        # CONFIDENCE
        # ====================================================

        confidence_header = QHBoxLayout()

        confidence_title = QLabel(
            "MODEL CONFIDENCE"
        )

        confidence_title.setObjectName(
            "miniTitle"
        )

        confidence_header.addWidget(
            confidence_title
        )

        confidence_header.addStretch()

        intelligence_layout.addLayout(
            confidence_header
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0,
            100
        )

        self.confidence_bar.setValue(
            0
        )

        self.confidence_bar.setTextVisible(
            False
        )

        self.confidence_bar.setObjectName(
            "confidenceBar"
        )

        intelligence_layout.addWidget(
            self.confidence_bar
        )

        # ====================================================
        # TRANSLATION
        # ====================================================

        translation_header = QHBoxLayout()

        translation_title = QLabel(
            "TRANSLATION"
        )

        translation_title.setObjectName(
            "miniTitle"
        )

        translation_header.addWidget(
            translation_title
        )

        translation_header.addStretch()

        live = QLabel(
            "● LIVE"
        )

        live.setObjectName(
            "liveBadge"
        )

        translation_header.addWidget(
            live
        )

        intelligence_layout.addLayout(
            translation_header
        )

        # ----------------------------------------------------
        # SENTENCE OUTPUT
        # ----------------------------------------------------

        self.sentence_label = QLabel(
            "Start signing..."
        )

        self.sentence_label.setObjectName(
            "sentenceOutput"
        )

        self.sentence_label.setWordWrap(
            True
        )

        self.sentence_label.setAlignment(
            Qt.AlignTop |
            Qt.AlignLeft
        )

        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        intelligence_layout.addWidget(
            self.sentence_label,
            1
        )

        # ====================================================
        # ACTION BUTTONS
        # ====================================================

        action_layout = QHBoxLayout()

        action_layout.setSpacing(
            8
        )

        self.speak_button = QPushButton(
            "▶   SPEAK"
        )

        self.speak_button.setObjectName(
            "speakButton"
        )

        self.speak_button.setMinimumHeight(
            42
        )

        self.speak_button.clicked.connect(
            self.speak_clicked
        )

        self.clear_button = QPushButton(
            "CLEAR"
        )

        self.clear_button.setObjectName(
            "clearButton"
        )

        self.clear_button.setMinimumHeight(
            42
        )

        self.clear_button.clicked.connect(
            self.clear_clicked
        )

        action_layout.addWidget(
            self.speak_button,
            2
        )

        action_layout.addWidget(
            self.clear_button,
            1
        )

        intelligence_layout.addLayout(
            action_layout
        )

        # ====================================================
        # COMMANDS
        # ====================================================

        command_title = QLabel(
            "GESTURE COMMANDS"
        )

        command_title.setObjectName(
            "miniTitle"
        )

        intelligence_layout.addWidget(
            command_title
        )

        command_grid = QGridLayout()

        command_grid.setSpacing(
            7
        )

        commands = [
            ("01", "LETTER", "ASL alphabet"),
            ("02", "SPACE", "Thumbs up"),
            ("03", "CLEAR", "Clear output"),
            ("04", "SPEAK", "Voice output"),
        ]

        for index, (
            number,
            name,
            description
        ) in enumerate(commands):

            card = QFrame()

            card.setObjectName(
                "commandCard"
            )

            card_layout = QVBoxLayout(
                card
            )

            card_layout.setContentsMargins(
                9,
                8,
                9,
                8
            )

            card_layout.setSpacing(
                2
            )

            number_label = QLabel(
                number
            )

            number_label.setObjectName(
                "commandNumber"
            )

            name_label = QLabel(
                name
            )

            name_label.setObjectName(
                "commandName"
            )

            description_label = QLabel(
                description
            )

            description_label.setObjectName(
                "commandDescription"
            )

            card_layout.addWidget(
                number_label
            )

            card_layout.addWidget(
                name_label
            )

            card_layout.addWidget(
                description_label
            )

            command_grid.addWidget(
                card,
                index // 2,
                index % 2
            )

        intelligence_layout.addLayout(
            command_grid
        )

        workspace.addWidget(
            intelligence,
            3
        )

        root.addLayout(
            workspace,
            1
        )

        # ====================================================
        # BOTTOM BAR
        # ====================================================

        bottom = QFrame()

        bottom.setObjectName(
            "bottomBar"
        )

        bottom_layout = QHBoxLayout(
            bottom
        )

        bottom_layout.setContentsMargins(
            12,
            7,
            12,
            7
        )

        bottom_layout.setSpacing(
            8
        )

        # ----------------------------------------------------
        # SYSTEM STATUS
        # ----------------------------------------------------

        self.system_status = QLabel(
            "●  SYSTEM READY"
        )

        self.system_status.setObjectName(
            "systemStatus"
        )

        bottom_layout.addWidget(
            self.system_status
        )

        bottom_layout.addStretch()

        # ----------------------------------------------------
        # SHORTCUTS
        # ----------------------------------------------------

        shortcuts = [
            ("SPACE", "SPACE"),
            ("C", "CLEAR"),
            ("S", "SPEAK"),
            ("Q", "EXIT"),
        ]

        for key, action in shortcuts:

            shortcut = QLabel(
                f"{key}  {action}"
            )

            shortcut.setObjectName(
                "shortcut"
            )

            bottom_layout.addWidget(
                shortcut
            )

        bottom_layout.addSpacing(
            8
        )

        # ----------------------------------------------------
        # PAUSE
        # ----------------------------------------------------

        self.pause_button = QPushButton(
            "Ⅱ  PAUSE"
        )

        self.pause_button.setObjectName(
            "pauseButton"
        )

        self.pause_button.setMinimumWidth(
            100
        )

        self.pause_button.clicked.connect(
            self.pause_camera
        )

        bottom_layout.addWidget(
            self.pause_button
        )

        root.addWidget(
            bottom
        )

    # ========================================================
    # FRAME UPDATE
    # ========================================================

    @Slot(QImage, dict)
    def update_frame(
        self,
        image,
        data
    ):

        if data is None:
            data = {}

        # ====================================================
        # VIDEO
        # ====================================================

        if image is not None:

            try:

                pixmap = QPixmap.fromImage(
                    image
                )

                target_size = (
                    self.video_label.size()
                )

                if (
                    target_size.width() > 10
                    and
                    target_size.height() > 10
                ):

                    pixmap = pixmap.scaled(
                        target_size,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )

                self.video_label.setPixmap(
                    pixmap
                )

            except Exception as error:

                print(
                    "Video rendering error:",
                    error
                )

        # ====================================================
        # SIGN
        # ====================================================

        sign = data.get(
            "sign",
            "—"
        )

        if sign is None:
            sign = "—"

        self.sign_label.setText(
            str(sign)
        )

        # ====================================================
        # CONFIDENCE
        # ====================================================

        try:

            confidence = float(
                data.get(
                    "confidence",
                    0
                )
            )

        except (
            TypeError,
            ValueError
        ):

            confidence = 0.0

        confidence = max(
            0.0,
            min(
                1.0,
                confidence
            )
        )

        percentage = int(
            confidence * 100
        )

        self.confidence_label.setText(
            f"{percentage}%"
        )

        self.confidence_bar.setValue(
            percentage
        )

        # ====================================================
        # STATUS
        # ====================================================

        status = data.get(
            "status",
            "SHOW YOUR HAND"
        )

        status_map = {

            "SHOW YOUR HAND":
                "WAITING FOR GESTURE",

            "RECOGNIZING":
                "ANALYZING SIGN",

            "LETTER ADDED":
                "CHARACTER ACCEPTED",

            "SPACE GESTURE":
                "ADDING SPACE",

            "CLEAR GESTURE":
                "CLEAR COMMAND",

            "SPEAK GESTURE":
                "GENERATING VOICE",
        }

        self.status_label.setText(
            status_map.get(
                status,
                str(status)
            )
        )

        # ====================================================
        # SENTENCE
        # ====================================================

        sentence = data.get(
            "sentence",
            ""
        )

        if sentence:

            self.sentence_label.setText(
                str(sentence)
            )

        else:

            self.sentence_label.setText(
                "Start signing..."
            )

        # ====================================================
        # FPS
        # ====================================================

        try:

            fps = float(
                data.get(
                    "fps",
                    0
                )
            )

        except (
            TypeError,
            ValueError
        ):

            fps = 0.0

        self.fps_label.setText(
            f"{fps:.0f} FPS"
        )

        # ====================================================
        # HANDS
        # ====================================================

        try:

            hands = int(
                data.get(
                    "hands",
                    0
                )
            )

        except (
            TypeError,
            ValueError
        ):

            hands = 0

        self.hands_label.setText(
            f"HANDS  {hands}"
        )

        # ====================================================
        # TRACKING
        # ====================================================

        if hands > 0:

            self.tracking_label.setText(
                "●  TRACKING ACTIVE"
            )

            self.system_status.setText(
                "●  AI PROCESSING"
            )

            self.engine_status_text.setText(
                "AI ENGINE  PROCESSING"
            )

        else:

            self.tracking_label.setText(
                "●  WAITING"
            )

            self.system_status.setText(
                "●  SYSTEM READY"
            )

            self.engine_status_text.setText(
                "AI ENGINE  ONLINE"
            )

        # ====================================================
        # OPTIONAL TELEMETRY
        # ====================================================

        model = data.get(
            "model"
        )

        if model:

            self.telemetry_values[
                "MODEL"
            ].setText(
                str(model)
            )

        tracker = data.get(
            "tracker"
        )

        if tracker:

            self.telemetry_values[
                "TRACKER"
            ].setText(
                str(tracker)
            )

        runtime = data.get(
            "runtime"
        )

        if runtime:

            self.telemetry_values[
                "RUNTIME"
            ].setText(
                str(runtime)
            )

    # ========================================================
    # SPEAK
    # ========================================================

    def speak_clicked(self):

        try:

            if (
                hasattr(
                    self,
                    "camera_thread"
                )
                and
                self.camera_thread
            ):

                engine = (
                    self.camera_thread.engine
                )

                if hasattr(
                    engine,
                    "speak_sentence"
                ):

                    engine.speak_sentence()

                    self.system_status.setText(
                        "●  VOICE OUTPUT"
                    )

        except Exception as error:

            print(
                "Speech error:",
                error
            )

            self.status_label.setText(
                "VOICE OUTPUT ERROR"
            )

    # ========================================================
    # CLEAR
    # ========================================================

    def clear_clicked(self):

        try:

            if (
                hasattr(
                    self,
                    "camera_thread"
                )
                and
                self.camera_thread
            ):

                engine = (
                    self.camera_thread.engine
                )

                if hasattr(
                    engine,
                    "clear_sentence"
                ):

                    engine.clear_sentence()

        except Exception as error:

            print(
                "Clear error:",
                error
            )

        self.sentence_label.setText(
            "Start signing..."
        )

        self.system_status.setText(
            "●  OUTPUT CLEARED"
        )

    # ========================================================
    # PAUSE
    # ========================================================

    def pause_camera(self):

        try:

            current = bool(
                getattr(
                    self.camera_thread,
                    "paused",
                    False
                )
            )

            self.camera_thread.paused = (
                not current
            )

        except Exception as error:

            print(
                "Pause error:",
                error
            )

            return

        # ----------------------------------------------------
        # PAUSED
        # ----------------------------------------------------

        if self.camera_thread.paused:

            self.pause_button.setText(
                "▶  RESUME"
            )

            self.camera_status.setText(
                "●  CAMERA PAUSED"
            )

            self.tracking_label.setText(
                "●  PAUSED"
            )

            self.system_status.setText(
                "●  CAMERA PAUSED"
            )

            self.engine_status_text.setText(
                "AI ENGINE  PAUSED"
            )

        # ----------------------------------------------------
        # RESUMED
        # ----------------------------------------------------

        else:

            self.pause_button.setText(
                "Ⅱ  PAUSE"
            )

            self.camera_status.setText(
                "●  CAMERA ONLINE"
            )

            self.tracking_label.setText(
                "●  TRACKING"
            )

            self.system_status.setText(
                "●  SYSTEM READY"
            )

            self.engine_status_text.setText(
                "AI ENGINE  ONLINE"
            )

    # ========================================================
    # CAMERA ERROR
    # ========================================================

    @Slot(str)
    def show_camera_error(
        self,
        message
    ):

        self.camera_status.setText(
            "●  CAMERA ERROR"
        )

        self.engine_status_text.setText(
            "AI ENGINE  ERROR"
        )

        self.engine_dot.setText(
            "●"
        )

        self.system_status.setText(
            "●  CAMERA FAILURE"
        )

        self.status_label.setText(
            str(message)
        )

        print(
            "Camera error:",
            message
        )

    # ========================================================
    # KEYBOARD SHORTCUTS
    # ========================================================

    def keyPressEvent(
        self,
        event
    ):

        key = event.key()

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if key == Qt.Key_Q:

            self.close()

            return

        # ----------------------------------------------------
        # CLEAR
        # ----------------------------------------------------

        if key == Qt.Key_C:

            self.clear_clicked()

            return

        # ----------------------------------------------------
        # SPEAK
        # ----------------------------------------------------

        if key == Qt.Key_S:

            self.speak_clicked()

            return

        # ----------------------------------------------------
        # SPACE
        # ----------------------------------------------------

        if key == Qt.Key_Space:

            try:

                engine = (
                    self.camera_thread.engine
                )

                if hasattr(
                    engine,
                    "text_buffer"
                ):

                    if (
                        engine.text_buffer
                        and
                        not engine.text_buffer.endswith(
                            " "
                        )
                    ):

                        engine.text_buffer += " "

                        self.sentence_label.setText(
                            engine.text_buffer
                        )

            except Exception as error:

                print(
                    "Space error:",
                    error
                )

            return

        super().keyPressEvent(
            event
        )

    # ========================================================
    # CLOSE EVENT
    # ========================================================

    def closeEvent(
        self,
        event
    ):

        try:

            if (
                hasattr(
                    self,
                    "camera_thread"
                )
                and
                self.camera_thread
            ):

                self.camera_thread.stop()

                if (
                    self.camera_thread.isRunning()
                ):

                    self.camera_thread.quit()

                    self.camera_thread.wait(
                        1500
                    )

        except Exception as error:

            print(
                "Shutdown error:",
                error
            )

        event.accept()

    # ========================================================
    # STYLESHEET
    # ========================================================

    def get_stylesheet(self):

        return """

        /* ====================================================
           GLOBAL
        ==================================================== */

        * {
            font-family:
                "Segoe UI",
                "Inter",
                Arial,
                sans-serif;
        }

        QMainWindow {
            background: #07090D;
        }

        QWidget {
            color: #E8EEF2;
        }

        #root {
            background: #07090D;
        }


        /* ====================================================
           HEADER
        ==================================================== */

        #header {
            background: #0C1016;
            border: 1px solid #1B242D;
            border-radius: 16px;
        }

        #logo {
            background: #D8F9FF;
            color: #061116;
            border-radius: 11px;
            font-size: 13px;
            font-weight: 950;
            letter-spacing: 1px;
        }

        #brand {
            color: #F2F8FA;
            font-size: 14px;
            font-weight: 950;
            letter-spacing: 2.5px;
        }

        #brandSubtitle {
            color: #53636E;
            font-size: 7px;
            font-weight: 800;
            letter-spacing: 1.5px;
        }

        #nav {
            color: #53626C;
            padding: 9px 11px;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1.2px;
        }

        #nav[active="true"] {
            color: #6BEAFF;
            background: #0C2028;
            border-radius: 7px;
        }

        #engineStatus {
            background: #0B1916;
            border: 1px solid #1B4A3F;
            border-radius: 9px;
        }

        #engineDot {
            color: #45E2A7;
            font-size: 8px;
        }

        #engineStatusText {
            color: #67DDBB;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }


        /* ====================================================
           SIDEBAR
        ==================================================== */

        #sidebar {
            background: #0A0E13;
            border: 1px solid #1A232B;
            border-radius: 14px;
        }

        #sidebarButton {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            color: #52626D;
            font-size: 17px;
            font-weight: 700;
        }

        #sidebarButton:hover {
            background: #0E1B22;
            border: 1px solid #20404C;
            color: #68E9FF;
        }

        #sidebarButton:pressed {
            background: #071218;
        }


        /* ====================================================
           CAMERA PANEL
        ==================================================== */

        #cameraPanel {
            background: #0A0E13;
            border: 1px solid #1A232B;
            border-radius: 16px;
        }

        #cameraTitle {
            color: #E5EEF2;
            font-size: 11px;
            font-weight: 950;
            letter-spacing: 2px;
        }

        #cameraSubtitle {
            color: #4D606A;
            font-size: 7px;
            font-weight: 750;
            letter-spacing: 1.2px;
        }

        #cameraStatus {
            background: #0A1B17;
            border: 1px solid #1D4C40;
            border-radius: 8px;
            color: #51DDB0;
            padding: 6px 10px;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 0.8px;
        }


        /* ====================================================
           VIDEO
        ==================================================== */

        #videoStage {
            background: #020407;
            border: 1px solid #202E38;
            border-radius: 13px;
        }

        #video {
            background: #010204;
            border-radius: 11px;
        }

        #videoHud {
            background: #080D12;
            border-top: 1px solid #1A2932;
        }

        #trackingLabel {
            color: #51E0A9;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        #hudLabel {
            color: #687A84;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1px;
        }

        #cameraHint {
            color: #4A5C66;
            font-size: 7px;
            font-weight: 700;
            letter-spacing: 0.8px;
            padding: 3px;
        }


        /* ====================================================
           TELEMETRY
        ==================================================== */

        #telemetryCard {
            background: #0C1218;
            border: 1px solid #19262F;
            border-radius: 9px;
        }

        #telemetryCard:hover {
            border-color: #28515E;
            background: #0E171E;
        }

        #telemetryTitle {
            color: #4E626D;
            font-size: 7px;
            font-weight: 850;
            letter-spacing: 1.3px;
        }

        #telemetryValue {
            color: #B9CBD3;
            font-size: 9px;
            font-weight: 900;
        }


        /* ====================================================
           INTELLIGENCE
        ==================================================== */

        #intelligence {
            background: #0A0E13;
            border: 1px solid #1A232B;
            border-radius: 16px;
        }

        #panelTitle {
            color: #9BACB5;
            font-size: 9px;
            font-weight: 950;
            letter-spacing: 2px;
        }

        #confidenceValue {
            color: #54E3AC;
            font-size: 13px;
            font-weight: 950;
        }


        /* ====================================================
           RECOGNITION CARD
        ==================================================== */

        #recognitionCard {
            background: #080F15;
            border: 1px solid #1A3945;
            border-radius: 13px;
        }

        #detectedCaption {
            color: #4D6874;
            font-size: 7px;
            font-weight: 900;
            letter-spacing: 2px;
        }

        #signDisplay {
            color: #68E9FF;
            font-size: 76px;
            font-weight: 950;
        }

        #statusDisplay {
            color: #708590;
            font-size: 8px;
            font-weight: 850;
            letter-spacing: 1.5px;
        }


        /* ====================================================
           CONFIDENCE BAR
        ==================================================== */

        #miniTitle {
            color: #637680;
            font-size: 8px;
            font-weight: 950;
            letter-spacing: 1.5px;
        }

        #confidenceBar {
            background: #070B10;
            border: 1px solid #182932;
            border-radius: 4px;
            height: 6px;
        }

        #confidenceBar::chunk {
            background: #55E5FF;
            border-radius: 4px;
        }


        /* ====================================================
           LIVE BADGE
        ==================================================== */

        #liveBadge {
            background: #0A1B17;
            border: 1px solid #1B4B40;
            border-radius: 5px;
            color: #55DFAF;
            padding: 3px 6px;
            font-size: 7px;
            font-weight: 950;
        }


        /* ====================================================
           SENTENCE OUTPUT
        ==================================================== */

        #sentenceOutput {
            background: #060A0F;
            border: 1px solid #19252D;
            border-radius: 11px;
            color: #EDF8FB;
            font-size: 17px;
            font-weight: 650;
            padding: 14px;
        }


        /* ====================================================
           BUTTONS
        ==================================================== */

        QPushButton {
            background: #0D151C;
            color: #AFC1C9;
            border: 1px solid #20313A;
            border-radius: 9px;
            padding: 9px;
            font-size: 8px;
            font-weight: 950;
            letter-spacing: 1px;
        }

        QPushButton:hover {
            background: #10222B;
            border-color: #55E5FF;
            color: #EAFBFF;
        }

        QPushButton:pressed {
            background: #071016;
        }

        #speakButton {
            background: #08343B;
            border: 1px solid #167083;
            color: #61E9FF;
        }

        #speakButton:hover {
            background: #0A4A53;
            border-color: #6CEBFF;
        }

        #clearButton {
            background: #241319;
            border: 1px solid #522832;
            color: #F07E90;
        }

        #clearButton:hover {
            background: #391B24;
            border-color: #F58A9B;
        }


        /* ====================================================
           COMMANDS
        ==================================================== */

        #commandCard {
            background: #0C1218;
            border: 1px solid #19272F;
            border-radius: 9px;
        }

        #commandCard:hover {
            background: #0E1B22;
            border-color: #285260;
        }

        #commandNumber {
            color: #3F555F;
            font-size: 7px;
            font-weight: 900;
        }

        #commandName {
            color: #C9D7DC;
            font-size: 8px;
            font-weight: 950;
            letter-spacing: 0.5px;
        }

        #commandDescription {
            color: #526873;
            font-size: 7px;
        }


        /* ====================================================
           BOTTOM BAR
        ==================================================== */

        #bottomBar {
            background: #0C1016;
            border: 1px solid #1A232B;
            border-radius: 11px;
        }

        #systemStatus {
            color: #52DFA9;
            font-size: 8px;
            font-weight: 900;
            letter-spacing: 1px;
        }

        #shortcut {
            background: #080C11;
            border: 1px solid #18242C;
            border-radius: 6px;
            color: #627681;
            padding: 5px 7px;
            font-size: 7px;
            font-weight: 850;
        }

        #pauseButton {
            background: #101820;
            border: 1px solid #263842;
            color: #A9BBC4;
            padding: 8px 12px;
        }

        #pauseButton:hover {
            color: #66E9FF;
            border-color: #55E5FF;
            background: #10242D;
        }


        /* ====================================================
           SCROLLBARS
        ==================================================== */

        QScrollBar:vertical {
            background: #070B10;
            width: 6px;
            border: none;
        }

        QScrollBar::handle:vertical {
            background: #203944;
            border-radius: 3px;
            min-height: 20px;
        }

        QScrollBar::handle:vertical:hover {
            background: #315967;
        }

        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {
            height: 0px;
        }

        QScrollBar:horizontal {
            background: #070B10;
            height: 6px;
            border: none;
        }

        QScrollBar::handle:horizontal {
            background: #203944;
            border-radius: 3px;
            min-width: 20px;
        }

        QScrollBar::add-line:horizontal,
        QScrollBar::sub-line:horizontal {
            width: 0px;
        }

        """
'''\
What I fixed
Removed fragile assumptions around data, confidence, fps, and hands.
Added safe handling when image is None.
Added safe handling when the camera thread/engine isn't ready.
Fixed the Qt property handling for active navigation items.
Made closeEvent() safer so the camera thread has a chance to terminate cleanly.
Added proper super().keyPressEvent(event) fallback.
Prevented malformed confidence values from breaking the progress bar.
Added responsive minimum sizing.
Made the camera occupy most of the workspace instead of letting the right panel dominate.
Added a dedicated telemetry area.
Added a proper camera HUD.
Made recognition visually much more prominent.
Added clearer hierarchy between Vision → Recognition → Translation → Voice.
Kept your existing backend API, so you don't need to rewrite your ASL recognition engine just because humans apparently enjoy replacing perfectly functional code for prettier rectangles.
Your existing backend must provide

This GUI expects your existing code to have:

CameraThread()

and these signals/methods:

camera_thread.frame_ready
camera_thread.camera_error
camera_thread.start()
camera_thread.stop()
camera_thread.paused
camera_thread.engine

The engine should have:

engine.speak_sentence()
engine.clear_sentence()
engine.text_buffer

And your frame_ready signal should continue sending:

QImage
dict

with data such as:

{
    "sign": "A",
    "confidence": 0.96,
    "status": "RECOGNIZING",
    "sentence": "HELLO",
    "fps": 29.5,
    "hands": 1
}
'''


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
