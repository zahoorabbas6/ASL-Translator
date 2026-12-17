import sys
import os
import json
import time
import threading

from collections import deque, Counter

import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import pyttsx3

from PySide6.QtCore import (
    Qt,
    QThread,
    Signal,
    Slot,
)

from PySide6.QtGui import (
    QImage,
    QPixmap,
)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QProgressBar,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QSizePolicy,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/asl_model/mlp_asl.onnx"
LABELS_PATH = "models/asl_model/mlp_classes.json"

CAMERA_INDEX = 0

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540

# Recognition
CONFIDENCE_THRESHOLD = 0.50
MARGIN_THRESHOLD = 0.15

HISTORY_SIZE = 9
STABLE_FRAMES = 6

LETTER_CONFIRM_TIME = 0.35

# Space gesture
SPACE_HOLD_TIME = 0.8

# Clear gesture
CLEAR_HOLD_TIME = 1.0

# Speak gesture
SPEAK_HOLD_TIME = 1.0

# Voice
VOICE_RATE = 150
VOICE_VOLUME = 1.0


# ============================================================
# COLORS
# ============================================================

BG = "#004D69"
BG2 = "#048966"

CARD = "#2B397F"
CARD_HOVER = "#14253B"

BORDER = "#21344C"

TEXT = "#F4F7FB"
MUTED = "#8296AE"

CYAN = "#27D9FF"
CYAN_DARK = "#103848"

GREEN = "#35E69A"
GREEN_DARK = "#123D31"

PURPLE = "#9182FF"
PURPLE_DARK = "#29254B"

RED = "#FF6575"
RED_DARK = "#41212A"

YELLOW = "#FFD166"


# ============================================================
# TEXT TO SPEECH
# ============================================================

tts_lock = threading.Lock()


def speak_text(text):

    def worker():

        try:

            with tts_lock:

                engine = pyttsx3.init()

                engine.setProperty(
                    "rate",
                    VOICE_RATE
                )

                engine.setProperty(
                    "volume",
                    VOICE_VOLUME
                )

                engine.say(text)

                engine.runAndWait()

                engine.stop()

        except Exception as e:

            print("[TTS ERROR]", e)

    threading.Thread(
        target=worker,
        daemon=True
    ).start()


# ============================================================
# ASL ENGINE
# ============================================================

class ASLEngine:

    def __init__(self):

        print("=" * 70)
        print("                     ASL ENGINE")
        print("=" * 70)

        # ----------------------------------------------------
        # Load labels
        # ----------------------------------------------------

        if not os.path.exists(LABELS_PATH):

            raise FileNotFoundError(
                f"Labels not found:\n{LABELS_PATH}"
            )

        with open(
            LABELS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.classes = json.load(file)

        print(
            f"Classes loaded: {len(self.classes)}"
        )

        print(self.classes)

        # ----------------------------------------------------
        # Load ONNX model
        # ----------------------------------------------------

        if not os.path.exists(MODEL_PATH):

            raise FileNotFoundError(
                f"Model not found:\n{MODEL_PATH}"
            )

        print()
        print("Loading ONNX model...")

        self.session = ort.InferenceSession(
            MODEL_PATH,
            providers=[
                "CPUExecutionProvider"
            ]
        )

        self.input_name = (
            self.session
            .get_inputs()[0]
            .name
        )

        print(
            "Input:",
            self.session
            .get_inputs()[0]
            .shape
        )

        print(
            "Output:",
            self.session
            .get_outputs()[0]
            .shape
        )

        print("ONNX model loaded successfully.")

        # ----------------------------------------------------
        # MediaPipe
        # ----------------------------------------------------

        self.mp_hands = (
            mp.solutions.hands
        )

        self.mp_draw = (
            mp.solutions.drawing_utils
        )

        self.mp_styles = (
            mp.solutions.drawing_styles
        )

        self.hands = self.mp_hands.Hands(

            static_image_mode=False,

            max_num_hands=2,

            model_complexity=0,

            min_detection_confidence=0.70,

            min_tracking_confidence=0.70

        )

        # ----------------------------------------------------
        # Recognition state
        # ----------------------------------------------------

        self.prediction_history = deque(
            maxlen=HISTORY_SIZE
        )

        self.confidence_history = deque(
            maxlen=HISTORY_SIZE
        )

        self.stable_sign = None

        self.stable_count = 0

        self.sign_confirm_start = None

        self.locked_sign = None

        # ----------------------------------------------------
        # Gesture state
        # ----------------------------------------------------

        self.space_start = None
        self.space_triggered = False

        self.clear_start = None
        self.clear_triggered = False

        self.speak_start = None
        self.speak_triggered = False

        # ----------------------------------------------------
        # Sentence
        # ----------------------------------------------------

        self.text_buffer = ""


    # ========================================================
    # NORMALIZE LANDMARKS
    # ========================================================

    def normalize_landmarks(
        self,
        landmarks
    ):

        points = np.array(
            [
                [
                    landmark.x,
                    landmark.y,
                    landmark.z
                ]

                for landmark in landmarks
            ],
            dtype=np.float32
        )

        # Wrist becomes origin
        points -= points[0]

        # Scale normalization
        scale = np.linalg.norm(
            points[9]
        )

        if scale < 1e-6:

            return None

        points /= scale

        return points


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    def extract_features(
        self,
        landmarks
    ):

        normalized = (
            self.normalize_landmarks(
                landmarks
            )
        )

        if normalized is None:

            return None

        features = (
            normalized.flatten()
        )

        if len(features) != 63:

            return None

        return features.astype(
            np.float32
        )


    # ========================================================
    # SOFTMAX
    # ========================================================

    def softmax(
        self,
        values
    ):

        values = (
            values
            -
            np.max(values)
        )

        exp_values = np.exp(
            values
        )

        return (
            exp_values
            /
            np.sum(exp_values)
        )


    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(
        self,
        features
    ):

        input_data = np.expand_dims(
            features,
            axis=0
        ).astype(
            np.float32
        )

        outputs = self.session.run(
            None,
            {
                self.input_name:
                input_data
            }
        )

        logits = outputs[0][0]

        probabilities = (
            self.softmax(
                logits
            )
        )

        indices = np.argsort(
            probabilities
        )[::-1]

        best_index = int(
            indices[0]
        )

        second_index = int(
            indices[1]
        )

        confidence = float(
            probabilities[
                best_index
            ]
        )

        second_confidence = float(
            probabilities[
                second_index
            ]
        )

        margin = (
            confidence
            -
            second_confidence
        )

        label = self.classes[
            best_index
        ]

        return (
            label,
            confidence,
            margin
        )


    # ========================================================
    # OPEN PALM
    # ========================================================

    def is_open_palm(
        self,
        hand
    ):

        points = hand.landmark

        index_open = (
            points[8].y
            <
            points[6].y
        )

        middle_open = (
            points[12].y
            <
            points[10].y
        )

        ring_open = (
            points[16].y
            <
            points[14].y
        )

        pinky_open = (
            points[20].y
            <
            points[18].y
        )

        extended = sum(
            [
                index_open,
                middle_open,
                ring_open,
                pinky_open
            ]
        )

        return extended >= 4


    # ========================================================
    # THUMBS-UP GESTURE
    # ========================================================

    def is_thumbs_up(self, hand):

        points = hand.landmark

        thumb_up = (
            points[4].y < points[3].y
            and points[4].y < points[2].y
            and points[4].y < points[5].y
        )

        index_curled = points[8].y > points[6].y
        middle_curled = points[12].y > points[10].y
        ring_curled = points[16].y > points[14].y
        pinky_curled = points[20].y > points[18].y

        curled_fingers = sum([
            index_curled,
            middle_curled,
            ring_curled,
            pinky_curled
        ])

        thumb_clear = points[4].y < points[0].y - 0.05

        return (
            thumb_up
            and thumb_clear
            and curled_fingers >= 3
        )


    # ========================================================
    # SPACE ZONE
    # ========================================================

    def in_space_zone(
        self,
        hand
    ):

        xs = [
            point.x
            for point in hand.landmark
        ]

        ys = [
            point.y
            for point in hand.landmark
        ]

        center_x = (
            sum(xs)
            /
            len(xs)
        )

        center_y = (
            sum(ys)
            /
            len(ys)
        )

        return (
            center_x >= 0.72
            and
            center_y <= 0.30
        )


    # ========================================================
    # RESET RECOGNITION
    # ========================================================

    def reset_recognition(self):

        self.prediction_history.clear()

        self.confidence_history.clear()

        self.stable_sign = None

        self.stable_count = 0

        self.sign_confirm_start = None

        self.locked_sign = None


    # ========================================================
    # CLEAR
    # ========================================================

    def clear_sentence(self):

        self.text_buffer = ""

        print(
            "[CLEAR] Sentence cleared."
        )


    # ========================================================
    # SPEAK
    # ========================================================

    def speak_sentence(self):

        text = (
            self.text_buffer.strip()
        )

        if not text:

            return

        print(
            "[VOICE]",
            text
        )

        speak_text(
            text
        )


    # ========================================================
    # PROCESS FRAME
    # ========================================================

    def process_frame(
        self,
        frame
    ):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb.flags.writeable = False

        results = self.hands.process(
            rgb
        )

        rgb.flags.writeable = True

        hands = (
            results.multi_hand_landmarks
        )

        hand_count = (
            len(hands)
            if hands
            else 0
        )

        # ----------------------------------------------------
        # Draw landmarks
        # ----------------------------------------------------

        if hands:

            for hand in hands:

                self.mp_draw.draw_landmarks(

                    frame,

                    hand,

                    self.mp_hands.HAND_CONNECTIONS,

                    self.mp_styles
                    .get_default_hand_landmarks_style(),

                    self.mp_styles
                    .get_default_hand_connections_style()

                )

        # ----------------------------------------------------
        # Result
        # ----------------------------------------------------

        data = {

            "sign": "—",

            "confidence": 0.0,

            "status": "SHOW YOUR HAND",

            "gesture": "NONE",

            "hands": hand_count,

            "sentence": self.text_buffer

        }

        # ====================================================
        # TWO HANDS
        # ====================================================

        if hand_count >= 2:

            hand1 = hands[0]

            hand2 = hands[1]

            open1 = self.is_open_palm(
                hand1
            )

            open2 = self.is_open_palm(
                hand2
            )

            # Never let old ASL prediction
            # leak into command gestures.
            self.reset_recognition()

            self.space_start = None

            self.space_triggered = False

            # ------------------------------------------------
            # CLEAR
            # ------------------------------------------------

            if open1 and open2:

                data["status"] = (
                    "CLEAR GESTURE"
                )

                data["gesture"] = (
                    "CLEAR"
                )

                self.speak_start = None

                self.speak_triggered = False

                if self.clear_start is None:

                    self.clear_start = (
                        time.time()
                    )

                    self.clear_triggered = False

                elapsed = (
                    time.time()
                    -
                    self.clear_start
                )

                if (

                    elapsed
                    >=
                    CLEAR_HOLD_TIME

                    and
                    not self.clear_triggered

                ):

                    self.clear_sentence()

                    self.clear_triggered = True

            # ------------------------------------------------
            # SPEAK
            # ------------------------------------------------

            else:

                data["status"] = (
                    "SPEAK GESTURE"
                )

                data["gesture"] = (
                    "SPEAK"
                )

                self.clear_start = None

                self.clear_triggered = False

                if self.speak_start is None:

                    self.speak_start = (
                        time.time()
                    )

                    self.speak_triggered = False

                elapsed = (
                    time.time()
                    -
                    self.speak_start
                )

                if (

                    elapsed
                    >=
                    SPEAK_HOLD_TIME

                    and
                    not self.speak_triggered

                    and
                    self.text_buffer.strip()

                ):

                    self.speak_sentence()

                    self.speak_triggered = True

        # ====================================================
        # ONE HAND
        # ====================================================

        elif hand_count == 1:

            hand = hands[0]

            self.clear_start = None

            self.clear_triggered = False

            self.speak_start = None

            self.speak_triggered = False

            # ------------------------------------------------
            # SPACE
            # ------------------------------------------------

            thumbs_up = (
                self.is_thumbs_up(
                    hand
                )
            )

            in_zone = (
                self.in_space_zone(
                    hand
                )
            )

            if thumbs_up and in_zone:

                data["status"] = (
                    "SPACE GESTURE"
                )

                data["gesture"] = (
                    "SPACE"
                )

                self.reset_recognition()

                if self.space_start is None:

                    self.space_start = (
                        time.time()
                    )

                    self.space_triggered = False

                elapsed = (
                    time.time()
                    -
                    self.space_start
                )

                if (

                    elapsed
                    >=
                    SPACE_HOLD_TIME

                    and
                    not self.space_triggered

                ):

                    if (

                        self.text_buffer

                        and
                        not self.text_buffer.endswith(
                            " "
                        )

                    ):

                        self.text_buffer += " "

                    self.space_triggered = True

            # ------------------------------------------------
            # ASL LETTER
            # ------------------------------------------------

            else:

                self.space_start = None

                self.space_triggered = False

                features = (
                    self.extract_features(
                        hand.landmark
                    )
                )

                if features is not None:

                    (
                        label,
                        confidence,
                        margin
                    ) = self.predict(
                        features
                    )

                    data["sign"] = label

                    data["confidence"] = confidence

                    data["status"] = (
                        "RECOGNIZING"
                    )

                    accepted = (

                        confidence
                        >=
                        CONFIDENCE_THRESHOLD

                        and

                        margin
                        >=
                        MARGIN_THRESHOLD

                    )

                    if accepted:

                        self.prediction_history.append(
                            label
                        )

                        self.confidence_history.append(
                            confidence
                        )

                    else:

                        self.prediction_history.append(
                            "UNKNOWN"
                        )

                    valid_predictions = [

                        x

                        for x
                        in self.prediction_history

                        if x != "UNKNOWN"

                    ]

                    if len(
                        valid_predictions
                    ) >= STABLE_FRAMES:

                        counts = Counter(
                            valid_predictions
                        )

                        candidate, count = (
                            counts.most_common(
                                1
                            )[0]
                        )

                        recent = (
                            valid_predictions[
                                -STABLE_FRAMES:
                            ]
                        )

                        consistency = (
                            recent.count(
                                candidate
                            )
                            /
                            len(recent)
                        )

                        if (

                            count
                            >=
                            STABLE_FRAMES

                            and
                            consistency
                            >=
                            0.75

                        ):

                            if (
                                candidate
                                ==
                                self.stable_sign
                            ):

                                self.stable_count += 1

                            else:

                                self.stable_sign = (
                                    candidate
                                )

                                self.stable_count = 1

                                self.sign_confirm_start = (
                                    time.time()
                                )

                    # ------------------------------------------------
                    # CONFIRM
                    # ------------------------------------------------

                    if (

                        self.stable_sign

                        and
                        self.stable_count
                        >=
                        STABLE_FRAMES

                        and
                        self.sign_confirm_start

                    ):

                        elapsed = (
                            time.time()
                            -
                            self.sign_confirm_start
                        )

                        if (
                            elapsed
                            >=
                            LETTER_CONFIRM_TIME
                        ):

                            if (
                                self.locked_sign
                                is None
                            ):

                                letter = (
                                    self.stable_sign
                                )

                                self.locked_sign = (
                                    letter
                                )

                                self.text_buffer += (
                                    letter
                                )

                                data["status"] = (
                                    "LETTER ADDED"
                                )

                                print(
                                    f"[LETTER] {letter}"
                                )

                                self.reset_recognition()

        # ====================================================
        # NO HAND
        # ====================================================

        else:

            self.reset_recognition()

            self.space_start = None

            self.space_triggered = False

            self.clear_start = None

            self.clear_triggered = False

            self.speak_start = None

            self.speak_triggered = False

        # ----------------------------------------------------
        # Sentence
        # ----------------------------------------------------

        data["sentence"] = (
            self.text_buffer
        )

        return (
            frame,
            data
        )


# ============================================================
# CAMERA THREAD
# ============================================================

class CameraThread(QThread):

    frame_ready = Signal(
        QImage,
        dict
    )

    camera_error = Signal(
        str
    )


    def __init__(self):

        super().__init__()

        self.running = True

        self.paused = False

        self.engine = ASLEngine()


    def run(self):

        camera = cv2.VideoCapture(
            CAMERA_INDEX
        )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        if not camera.isOpened():

            self.camera_error.emit(
                "Unable to open webcam."
            )

            return

        previous_time = time.time()

        fps = 0.0

        while self.running:

            if self.paused:

                self.msleep(50)

                continue

            success, frame = (
                camera.read()
            )

            if not success:

                continue

            # Mirror camera
            frame = cv2.flip(
                frame,
                1
            )

            frame, data = (
                self.engine.process_frame(
                    frame
                )
            )

            current_time = (
                time.time()
            )

            delta = (
                current_time
                -
                previous_time
            )

            previous_time = (
                current_time
            )

            if delta > 0:

                instant_fps = (
                    1.0 / delta
                )

                fps = (
                    fps * 0.9
                    +
                    instant_fps * 0.1
                )

            data["fps"] = fps

            # OpenCV BGR -> RGB
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            height, width, channels = (
                rgb.shape
            )

            image = QImage(

                rgb.data,

                width,

                height,

                channels * width,

                QImage.Format_RGB888

            ).copy()

            self.frame_ready.emit(
                image,
                data
            )

            self.msleep(5)

        camera.release()


    def stop(self):

        self.running = False

        self.wait()


# ============================================================
# MAIN WINDOW
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "ASL VoiceBridge"
        )

        # Start at a comfortable size, but allow the interface to shrink
        # without forcing widgets to overlap or disappear.
        self.resize(
            1400,
            850
        )

        self.setMinimumSize(
            980,
            620
        )

        self.setStyleSheet(
            self.get_stylesheet()
        )

        self.build_ui()

        # Camera thread
        self.camera_thread = (
            CameraThread()
        )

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

        self.setCentralWidget(
            central
        )

        root = QVBoxLayout(
            central
        )

        central.setMinimumSize(0, 0)

        root.setContentsMargins(
            18,
            16,
            18,
            12
        )

        root.setSpacing(
            12
        )

        # ====================================================
        # HEADER
        # ====================================================

        header = QHBoxLayout()

        brand_layout = QVBoxLayout()

        brand_layout.setSpacing(
            2
        )

        title = QLabel(
            "ASL VoiceBridge"
        )

        title.setObjectName(
            "appTitle"
        )

        subtitle = QLabel(
            "Real-time sign language → text → voice"
        )

        subtitle.setObjectName(
            "appSubtitle"
        )

        brand_layout.addWidget(
            title
        )

        brand_layout.addWidget(
            subtitle
        )

        header.addLayout(
            brand_layout
        )

        header.addStretch()

        self.camera_status = QLabel(
            "●  CAMERA ACTIVE"
        )

        self.camera_status.setObjectName(
            "cameraActive"
        )

        header.addWidget(
            self.camera_status
        )

        root.addLayout(
            header
        )

        # ====================================================
        # MAIN CONTENT
        # ====================================================

        content = QHBoxLayout()

        content.setContentsMargins(0, 0, 0, 0)

        content.setSpacing(
            12
        )

        # ====================================================
        # LEFT CAMERA
        # ====================================================

        camera_card = self.create_card()

        camera_layout = QVBoxLayout(
            camera_card
        )

        camera_layout.setContentsMargins(
            10,
            10,
            10,
            10
        )

        camera_header = QHBoxLayout()

        camera_title = QLabel(
            "LIVE CAMERA"
        )

        camera_title.setObjectName(
            "sectionTitle"
        )

        camera_header.addWidget(
            camera_title
        )

        camera_header.addStretch()

        self.fps_label = QLabel(
            "0 FPS"
        )

        self.fps_label.setObjectName(
            "fpsBadge"
        )

        camera_header.addWidget(
            self.fps_label
        )

        camera_layout.addLayout(
            camera_header
        )

        self.video_label = QLabel()

        self.video_label.setAlignment(
            Qt.AlignCenter
        )

        # No fixed minimum here. The camera area is allowed to resize with
        # the window, which prevents clipping on smaller laptop displays.
        self.video_label.setMinimumSize(
            0,
            0
        )

        self.video_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.video_label.setObjectName(
            "video"
        )

        camera_layout.addWidget(
            self.video_label
        )

        # Hint
        hint = QLabel(
            "✋  Show one ASL sign     "
            "•     🖐  Open palm = SPACE     "
            "•     👐  Two palms = CLEAR"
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

        content.addWidget(
            camera_card,
            3
        )

        # ====================================================
        # RIGHT SIDE
        # ====================================================

        right = QVBoxLayout()

        right.setSpacing(
            10
        )

        # ====================================================
        # RECOGNITION CARD
        # ====================================================

        recognition_card = self.create_card()

        recognition_layout = QVBoxLayout(
            recognition_card
        )

        recognition_layout.setContentsMargins(
            14,
            12,
            14,
            12
        )

        title = QLabel(
            "RECOGNIZED SIGN"
        )

        title.setObjectName(
            "sectionTitle"
        )

        recognition_layout.addWidget(
            title
        )

        self.sign_label = QLabel(
            "—"
        )

        self.sign_label.setAlignment(
            Qt.AlignCenter
        )

        self.sign_label.setObjectName(
            "bigSign"
        )

        recognition_layout.addWidget(
            self.sign_label
        )

        self.confidence_label = QLabel(
            "Confidence 0%"
        )

        self.confidence_label.setAlignment(
            Qt.AlignCenter
        )

        self.confidence_label.setObjectName(
            "confidence"
        )

        recognition_layout.addWidget(
            self.confidence_label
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

        self.status_label = QLabel(
            "SHOW YOUR HAND"
        )

        self.status_label.setAlignment(
            Qt.AlignCenter
        )

        self.status_label.setObjectName(
            "recognitionStatus"
        )

        recognition_layout.addWidget(
            self.status_label
        )

        right.addWidget(
            recognition_card,
            1
        )

        # ====================================================
        # SENTENCE CARD
        # ====================================================

        sentence_card = self.create_card()

        sentence_layout = QVBoxLayout(
            sentence_card
        )

        sentence_layout.setContentsMargins(
            14,
            12,
            14,
            12
        )

        sentence_title = QLabel(
            "LIVE SENTENCE"
        )

        sentence_title.setObjectName(
            "sectionTitle"
        )

        sentence_layout.addWidget(
            sentence_title
        )

        self.sentence_label = QLabel(
            "Start signing..."
        )

        self.sentence_label.setAlignment(
            Qt.AlignLeft
            |
            Qt.AlignTop
        )

        self.sentence_label.setWordWrap(
            True
        )

        self.sentence_label.setMinimumHeight(
            70
        )

        self.sentence_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.sentence_label.setObjectName(
            "sentence"
        )

        sentence_layout.addWidget(
            self.sentence_label
        )

        button_layout = QHBoxLayout()

        button_layout.setSpacing(
            9
        )

        self.speak_button = QPushButton(
            "🔊   SPEAK"
        )

        self.speak_button.setObjectName(
            "speakButton"
        )

        self.speak_button.clicked.connect(
            self.speak_clicked
        )

        self.clear_button = QPushButton(
            "✕   CLEAR"
        )

        self.clear_button.setObjectName(
            "clearButton"
        )

        self.clear_button.clicked.connect(
            self.clear_clicked
        )

        button_layout.addWidget(
            self.speak_button
        )

        button_layout.addWidget(
            self.clear_button
        )

        sentence_layout.addLayout(
            button_layout
        )

        right.addWidget(
            sentence_card,
            1
        )

        # ====================================================
        # GESTURE CARD
        # ====================================================

        gesture_card = self.create_card()

        gesture_layout = QVBoxLayout(
            gesture_card
        )

        gesture_layout.setContentsMargins(
            12,
            10,
            12,
            10
        )

        gesture_title = QLabel(
            "GESTURE COMMANDS"
        )

        gesture_title.setObjectName(
            "sectionTitle"
        )

        gesture_layout.addWidget(
            gesture_title
        )

        grid = QGridLayout()

        grid.setSpacing(
            6
        )

        commands = [

            (
                "✋",
                "LETTER",
                "Show an ASL letter"
            ),

            (
                "✋",
                "SPACE",
                "one palm"
            ),

            (
                "👐",
                "CLEAR",
                "Hold two open palms"
            ),

            (
                "🤲",
                "SPEAK",
                "Hold two hands"
            ),

        ]

        for i, command in enumerate(
            commands
        ):

            icon, name, desc = command

            box = QFrame()

            box.setObjectName(
                "gestureBox"
            )

            box_layout = QVBoxLayout(
                box
            )

            box_layout.setContentsMargins(
                5,
                5,
                5,
                5
            )

            icon_label = QLabel(
                icon
            )

            icon_label.setAlignment(
                Qt.AlignCenter
            )

            icon_label.setObjectName(
                "gestureIcon"
            )

            name_label = QLabel(
                name
            )

            name_label.setAlignment(
                Qt.AlignCenter
            )

            name_label.setObjectName(
                "gestureName"
            )

            desc_label = QLabel(
                desc
            )

            desc_label.setWordWrap(
                True
            )

            desc_label.setAlignment(
                Qt.AlignCenter
            )

            desc_label.setObjectName(
                "gestureDescription"
            )

            box_layout.addWidget(
                icon_label
            )

            box_layout.addWidget(
                name_label
            )

            box_layout.addWidget(
                desc_label
            )

            grid.addWidget(
                box,
                i // 2,
                i % 2
            )

        gesture_layout.addLayout(
            grid
        )

        right.addWidget(
            gesture_card,
            1
        )

        content.addLayout(
            right,
            1
        )

        root.addLayout(
            content,
            1
        )

        # ====================================================
        # FOOTER
        # ====================================================

        footer = QHBoxLayout()

        footer_label = QLabel(
            "ASL VoiceBridge   •   "
            "MediaPipe   •   ONNX Runtime   •   PySide6"
        )

        footer_label.setObjectName(
            "footer"
        )

        footer.addWidget(
            footer_label
        )

        footer.addStretch()

        self.pause_button = QPushButton(
            "⏸   PAUSE CAMERA"
        )

        self.pause_button.clicked.connect(
            self.pause_camera
        )

        footer.addWidget(
            self.pause_button
        )

        root.addLayout(
            footer
        )


    # ========================================================
    # CREATE CARD
    # ========================================================

    def create_card(self):

        card = QFrame()

        card.setObjectName(
            "card"
        )

        card.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        card.setMinimumSize(0, 0)

        return card


    # ========================================================
    # UPDATE FRAME
    # ========================================================

    @Slot(QImage, dict)
    def update_frame(
        self,
        image,
        data
    ):

        pixmap = QPixmap.fromImage(
            image
        )

        pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.video_label.setPixmap(
            pixmap
        )

        # ----------------------------------------------------
        # Sign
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
            f"Confidence  {percentage}%"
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

        status_text = {

            "SHOW YOUR HAND":
                "SHOW YOUR HAND",

            "RECOGNIZING":
                "RECOGNIZING",

            "LETTER ADDED":
                "✓ LETTER ADDED",

            "SPACE GESTURE":
                "SPACE",

            "CLEAR GESTURE":
                "CLEARING SENTENCE",

            "SPEAK GESTURE":
                "SPEAKING",

        }.get(
            status,
            status
        )

        self.status_label.setText(
            status_text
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
        # FPS
        # ----------------------------------------------------

        fps = float(
            data.get(
                "fps",
                0
            )
        )

        self.fps_label.setText(
            f"{fps:.0f} FPS"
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


    # ========================================================
    # PAUSE
    # ========================================================

    def pause_camera(self):

        self.camera_thread.paused = (
            not self.camera_thread.paused
        )

        if self.camera_thread.paused:

            self.pause_button.setText(
                "▶   RESUME CAMERA"
            )

            self.camera_status.setText(
                "●  CAMERA PAUSED"
            )

        else:

            self.pause_button.setText(
                "⏸   PAUSE CAMERA"
            )

            self.camera_status.setText(
                "●  CAMERA ACTIVE"
            )


    # ========================================================
    # CAMERA ERROR
    # ========================================================

    def show_camera_error(
        self,
        message
    ):

        self.camera_status.setText(
            "●  CAMERA ERROR"
        )

        self.status_label.setText(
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

                not engine.text_buffer.endswith(
                    " "
                )

            ):

                engine.text_buffer += " "


    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(
        self,
        event
    ):

        if self.camera_thread:

            self.camera_thread.stop()

        event.accept()


    # ========================================================
    # STYLE SHEET
    # ========================================================

    def get_stylesheet(self):

        return f"""

        /* ===================================================
           GLOBAL
        =================================================== */

        * {{
            font-family:
                "Segoe UI",
                "Inter",
                sans-serif;
        }}

        QMainWindow {{
            background: {BG};
        }}

        QWidget {{
            color: {TEXT};
        }}


        /* ===================================================
           HEADER
        =================================================== */

        #appTitle {{
            font-size: 26px;
            font-weight: 750;
            color: {TEXT};
        }}

        #appSubtitle {{
            font-size: 12px;
            color: {MUTED};
        }}

        #cameraActive {{
            background: {GREEN_DARK};
            color: {GREEN};
            border: 1px solid #24634F;
            border-radius: 10px;
            padding: 9px 14px;
            font-size: 10px;
            font-weight: 700;
        }}


        /* ===================================================
           CARDS
        =================================================== */

        #card {{
            background: {CARD};
            border: 1px solid {BORDER};
            border-radius: 18px;
        }}

        #sectionTitle {{
            color: {MUTED};
            font-size: 10px;
            font-weight: 750;
            letter-spacing: 1.5px;
        }}


        /* ===================================================
           CAMERA
        =================================================== */

        #video {{
            background: #030914;
            border: 1px solid {BORDER};
            border-radius: 14px;
        }}

        #cameraHint {{
            color: {MUTED};
            font-size: 9px;
            padding: 5px;
        }}

        #fpsBadge {{
            background: {CYAN_DARK};
            color: {CYAN};
            border-radius: 8px;
            padding: 6px 10px;
            font-size: 9px;
            font-weight: 700;
        }}


        /* ===================================================
           RECOGNITION
        =================================================== */

        #bigSign {{
            font-size: 58px;
            font-weight: 800;
            color: {CYAN};
            padding: 8px;
        }}

        #confidence {{
            color: {MUTED};
            font-size: 11px;
        }}

        QProgressBar {{
            background: #081321;
            border: none;
            border-radius: 5px;
            height: 8px;
        }}

        QProgressBar::chunk {{
            background: {CYAN};
            border-radius: 5px;
        }}

        #recognitionStatus {{
            background: {CYAN_DARK};
            color: {CYAN};
            border-radius: 9px;
            padding: 10px;
            font-size: 9px;
            font-weight: 750;
            letter-spacing: 1px;
        }}


        /* ===================================================
           SENTENCE
        =================================================== */

        #sentence {{
            background: #091522;
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 10px;
            font-size: 18px;
            font-weight: 650;
            color: {TEXT};
        }}


        /* ===================================================
           BUTTONS
        =================================================== */

        QPushButton {{
            background: {CARD_HOVER};
            color: {TEXT};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 8px 6px;
            font-size: 10px;
            font-weight: 700;
        }}

        QPushButton:hover {{
            background: #1A304B;
            border-color: {CYAN};
        }}

        QPushButton:pressed {{
            background: #0B1726;
        }}

        #speakButton {{
            background: {GREEN_DARK};
            color: {GREEN};
            border: 1px solid #24634F;
        }}

        #speakButton:hover {{
            background: #185341;
        }}

        #clearButton {{
            background: {RED_DARK};
            color: {RED};
            border: 1px solid #71333F;
        }}

        #clearButton:hover {{
            background: #582832;
        }}


        /* ===================================================
        GESTURES
        =================================================== */

        #gestureBox {{
            background: #0A1727;
            border: 1px solid {BORDER};
            border-radius: 10px;
        }}

        #gestureBox:hover {{
            background: #102239;
            border-color: {PURPLE};
        }}

        #gestureIcon {{
            font-size: 21px;
        }}

        #gestureName {{
            color: {TEXT};
            font-size: 9px;
            font-weight: 750;
        }}

        #gestureDescription {{
            color: {MUTED};
            font-size: 8px;
        }}


        /* ===================================================
            FOOTER
        =================================================== */

        #footer {{
            color: #5F738D;
            font-size: 9px;
        }}

        """


# ============================================================
# APPLICATION
# ============================================================

def main():

    app = QApplication(
        sys.argv
    )

    app.setApplicationName(
        "ASL VoiceBridge"
    )

    app.setStyle(
        "Fusion"
    )

    window = MainWindow()

    window.show()

    sys.exit(
        app.exec()
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()