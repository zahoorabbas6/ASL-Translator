import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import pyttsx3

import json
import os
import time
import threading

from collections import deque, Counter


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/asl_model/mlp_asl.onnx"
LABELS_PATH = "models/asl_model/mlp_classes.json"

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ============================================================
# MAIN3 RECOGNITION SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.15

HISTORY_SIZE = 9
STABLE_FRAMES = 6


# ============================================================
# REALTIME LETTER SYSTEM
# ============================================================

# How long a stable sign must remain before automatic insertion.
LETTER_CONFIRM_TIME = 0.35

# How long the hand must disappear/change before next letter.
UNLOCK_TIME = 0.30


# ============================================================
# SPACE GESTURE
# ============================================================

SPACE_HOLD_TIME = 0.80

# Open palm must be held in this area.
# Top-right corner.
SPACE_ZONE_X = 0.72
SPACE_ZONE_Y = 0.05
SPACE_ZONE_W = 0.25
SPACE_ZONE_H = 0.25


# ============================================================
# SPEAK GESTURE
# ============================================================

# Two hands visible for this amount of time -> speak.
SPEAK_HOLD_TIME = 1.0


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("                     ASL MODEL")
print("=" * 70)

if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError(
        f"Labels file not found:\n{LABELS_PATH}"
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}"
    )


with open(LABELS_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)


print(f"Classes loaded: {len(CLASS_NAMES)}")
print(CLASS_NAMES)
print()

print("Loading ONNX model...")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_info = session.get_inputs()[0]
output_info = session.get_outputs()[0]

print(
    "Input:",
    input_info.name,
    input_info.shape,
    input_info.type
)

print(
    "Output:",
    output_info.name,
    output_info.shape,
    output_info.type
)

print("ONNX model loaded successfully.")
print()


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.70,
    min_tracking_confidence=0.70
)


# ============================================================
# TEXT TO SPEECH
# ============================================================

speech_lock = threading.Lock()


def speak(text):

    def worker():

        try:

            with speech_lock:

                engine = pyttsx3.init()

                engine.setProperty(
                    "rate",
                    150
                )

                engine.setProperty(
                    "volume",
                    1.0
                )

                engine.say(text)

                engine.runAndWait()

                engine.stop()

        except Exception as e:

            print("[VOICE ERROR]", e)


    threading.Thread(
        target=worker,
        daemon=True
    ).start()


# ============================================================
# LANDMARK NORMALIZATION
#
# IMPORTANT:
# This intentionally follows the simpler Main3-style
# normalization instead of Main4's rotation normalization.
# ============================================================

def normalize_landmarks(landmarks):

    points = np.array(
        [
            [
                p.x,
                p.y,
                p.z
            ]
            for p in landmarks
        ],
        dtype=np.float32
    )


    # Move wrist to origin.
    points -= points[0]


    # Scale using wrist -> middle finger MCP.
    scale = np.linalg.norm(
        points[9]
    )


    if scale < 1e-6:
        return None


    points /= scale


    return points


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(landmarks):

    normalized = normalize_landmarks(
        landmarks
    )


    if normalized is None:
        return None


    features = normalized.flatten()


    if len(features) != 63:
        return None


    return features.astype(
        np.float32
    )


# ============================================================
# SOFTMAX
# ============================================================

def softmax(logits):

    logits = logits - np.max(logits)

    exp_values = np.exp(logits)

    return exp_values / np.sum(exp_values)


# ============================================================
# PREDICT
# ============================================================

def predict(features):

    data = np.expand_dims(
        features,
        axis=0
    ).astype(np.float32)


    output = session.run(
        None,
        {
            input_info.name: data
        }
    )


    logits = output[0][0]

    probabilities = softmax(
        logits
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


    best_probability = float(
        probabilities[best_index]
    )

    second_probability = float(
        probabilities[second_index]
    )


    best_label = CLASS_NAMES[
        best_index
    ]

    second_label = CLASS_NAMES[
        second_index
    ]


    margin = (
        best_probability
        -
        second_probability
    )


    return (
        best_label,
        best_probability,
        second_label,
        second_probability,
        margin
    )


# ============================================================
# FINGER STATE
# Used ONLY for gesture detection.
# ============================================================

def finger_extended(
    points,
    tip,
    pip
):

    # Smaller y means higher on the image.
    return points[tip].y < points[pip].y


def is_open_palm(hand):

    points = hand.landmark


    index_open = finger_extended(
        points,
        8,
        6
    )

    middle_open = finger_extended(
        points,
        12,
        10
    )

    ring_open = finger_extended(
        points,
        16,
        14
    )

    pinky_open = finger_extended(
        points,
        20,
        18
    )


    # Thumb uses x direction and is deliberately
    # not required to avoid false negatives.
    extended_count = sum(
        [
            index_open,
            middle_open,
            ring_open,
            pinky_open
        ]
    )


    return extended_count >= 4


# ============================================================
# CHECK SPACE ZONE
# ============================================================

def hand_in_space_zone(
    hand
):

    points = hand.landmark

    xs = [p.x for p in points]
    ys = [p.y for p in points]


    center_x = sum(xs) / len(xs)
    center_y = sum(ys) / len(ys)


    return (
        SPACE_ZONE_X
        <= center_x
        <= SPACE_ZONE_X + SPACE_ZONE_W

        and

        SPACE_ZONE_Y
        <= center_y
        <= SPACE_ZONE_Y + SPACE_ZONE_H
    )


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(
    CAMERA_INDEX
)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

camera.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1
)


if not camera.isOpened():
    raise RuntimeError(
        "Could not open webcam."
    )


# ============================================================
# RECOGNITION HISTORY
# ============================================================

prediction_history = deque(
    maxlen=HISTORY_SIZE
)

confidence_history = deque(
    maxlen=HISTORY_SIZE
)


# ============================================================
# STATE
# ============================================================

stable_sign = None

stable_count = 0

locked_sign = None

sign_confirm_start = None

last_letter_time = 0


# ============================================================
# SPACE STATE
# ============================================================

space_start = None
space_added = False


# ============================================================
# SPEAK STATE
# ============================================================

speak_start = None
speech_triggered = False


# ============================================================
# TEXT
# ============================================================

text_buffer = ""


# ============================================================
# FPS
# ============================================================

previous_time = time.time()

fps = 0.0


# ============================================================
# UI
# ============================================================

print("=" * 70)
print("             REALTIME ASL SENTENCE TRANSLATOR")
print("=" * 70)

print()

print("LETTER MODE:")
print("  Show a static ASL letter.")
print("  Hold it steady.")
print("  The letter is automatically added.")

print()

print("SPACE:")
print("  Show an open palm in the SPACE box.")
print("  Hold briefly.")

print()

print("SPEAK:")
print("  Show BOTH hands.")
print("  Hold for one second.")

print()

print("KEYBOARD:")
print("  C = Clear text")
print("  Q = Quit")

print()

print("=" * 70)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()


    if not success:
        continue


    frame = cv2.flip(
        frame,
        1
    )


    height, width = frame.shape[:2]


    # ========================================================
    # MEDIAPIPE
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    rgb.flags.writeable = False

    results = hands.process(
        rgb
    )

    rgb.flags.writeable = True


    hand_count = 0

    primary_hand = None


    if results.multi_hand_landmarks:

        hand_count = len(
            results.multi_hand_landmarks
        )

        primary_hand = (
            results.multi_hand_landmarks[0]
        )


    # ========================================================
    # SPEAK GESTURE
    # ========================================================

    if hand_count >= 2:

        if speak_start is None:

            speak_start = time.time()

            speech_triggered = False


        elapsed = (
            time.time()
            -
            speak_start
        )


        if (
            elapsed >= SPEAK_HOLD_TIME
            and
            not speech_triggered
            and
            text_buffer.strip()
        ):

            print(
                f"[VOICE] {text_buffer}"
            )

            speak(
                text_buffer
            )

            speech_triggered = True


    else:

        speak_start = None
        speech_triggered = False


    # ========================================================
    # DRAW HANDS
    # ========================================================

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(

                frame,

                hand,

                mp_hands.HAND_CONNECTIONS,

                mp_styles.get_default_hand_landmarks_style(),

                mp_styles.get_default_hand_connections_style()

            )


    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    raw_prediction = "-"
    confidence = 0.0
    margin = 0.0

    recognition_status = "NO HAND"


    # ========================================================
    # PRIMARY HAND RECOGNITION
    # ========================================================

    if primary_hand is not None:

        # ----------------------------------------------------
        # SPACE GESTURE
        # ----------------------------------------------------

        open_palm = is_open_palm(
            primary_hand
        )

        in_space_zone = (
            hand_in_space_zone(
                primary_hand
            )
        )


        if (
            open_palm
            and
            in_space_zone
        ):

            recognition_status = "SPACE GESTURE"


            if space_start is None:

                space_start = time.time()


            space_elapsed = (
                time.time()
                -
                space_start
            )


            if (
                space_elapsed
                >=
                SPACE_HOLD_TIME
                and
                not space_added
            ):

                # Avoid multiple spaces.
                if (
                    text_buffer
                    and
                    not text_buffer.endswith(" ")
                ):

                    text_buffer += " "

                    print(
                        f"TEXT: {text_buffer}"
                    )


                space_added = True


            # Don't classify the open palm as a letter.
            prediction_history.clear()
            confidence_history.clear()

            stable_sign = None
            stable_count = 0

            locked_sign = None

        else:

            space_start = None
            space_added = False


            # ------------------------------------------------
            # LETTER CLASSIFICATION
            # ------------------------------------------------

            features = extract_features(
                primary_hand.landmark
            )


            if features is not None:

                (
                    raw_prediction,
                    confidence,
                    second_label,
                    second_confidence,
                    margin
                ) = predict(
                    features
                )


                recognition_status = (
                    "RECOGNIZING"
                )


                # --------------------------------------------
                # ACCEPTABLE PREDICTION
                # --------------------------------------------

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

                    prediction_history.append(
                        raw_prediction
                    )

                    confidence_history.append(
                        confidence
                    )

                else:

                    prediction_history.append(
                        "UNKNOWN"
                    )

                    confidence_history.append(
                        confidence
                    )


                # ============================================
                # STABILITY
                # ============================================

                valid_predictions = [

                    p

                    for p
                    in prediction_history

                    if p != "UNKNOWN"

                ]


                if len(valid_predictions) >= STABLE_FRAMES:

                    counts = Counter(
                        valid_predictions
                    )


                    candidate, count = (
                        counts.most_common(1)[0]
                    )


                    recent = valid_predictions[
                        -STABLE_FRAMES:
                    ]


                    consistency = (
                        recent.count(candidate)
                        /
                        len(recent)
                    )


                    candidate_confidences = [

                        c

                        for p, c
                        in zip(
                            prediction_history,
                            confidence_history
                        )

                        if p == candidate

                    ]


                    if candidate_confidences:

                        avg_confidence = (
                            sum(
                                candidate_confidences
                            )
                            /
                            len(
                                candidate_confidences
                            )
                        )

                    else:

                        avg_confidence = 0.0


                    if (

                        count
                        >=
                        STABLE_FRAMES

                        and

                        consistency
                        >=
                        0.75

                        and

                        avg_confidence
                        >=
                        CONFIDENCE_THRESHOLD

                    ):

                        if candidate == stable_sign:

                            stable_count += 1

                        else:

                            stable_sign = candidate

                            stable_count = 1

                            sign_confirm_start = (
                                time.time()
                            )


                    else:

                        stable_count = 0


                # ============================================
                # AUTOMATIC LETTER INSERTION
                # ============================================

                if (

                    stable_sign is not None

                    and

                    stable_count
                    >=
                    STABLE_FRAMES

                    and

                    sign_confirm_start
                    is not None

                    and

                    time.time()
                    -
                    sign_confirm_start
                    >=
                    LETTER_CONFIRM_TIME

                ):

                    # ----------------------------------------
                    # If no sign is currently locked,
                    # automatically add it.
                    # ----------------------------------------

                    if locked_sign is None:

                        locked_sign = stable_sign

                        text_buffer += (
                            stable_sign
                        )


                        print(
                            f"[LETTER] "
                            f"{stable_sign}"
                        )

                        print(
                            f"TEXT: "
                            f"{text_buffer}"
                        )


                        last_letter_time = (
                            time.time()
                        )


                        # Clear history so the same
                        # letter doesn't instantly repeat.
                        prediction_history.clear()

                        confidence_history.clear()

                        stable_count = 0


    # ========================================================
    # HAND REMOVED
    #
    # This unlocks the next letter.
    # ========================================================

    else:

        recognition_status = (
            "SHOW HAND"
        )


        prediction_history.clear()
        confidence_history.clear()

        stable_sign = None
        stable_count = 0

        sign_confirm_start = None

        locked_sign = None

        space_start = None
        space_added = False


    # ========================================================
    # FPS
    # ========================================================

    current_time = time.time()

    delta = (
        current_time
        -
        previous_time
    )

    previous_time = current_time


    if delta > 0:

        current_fps = 1.0 / delta

        fps = (
            fps * 0.90
            +
            current_fps * 0.10
        )


    # ========================================================
    # UI HEADER
    # ========================================================

    cv2.rectangle(

        frame,

        (0, 0),

        (width, 155),

        (20, 20, 20),

        -1

    )


    # ========================================================
    # TITLE
    # ========================================================

    cv2.putText(

        frame,

        "REALTIME ASL TRANSLATOR",

        (15, 27),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.58,

        (255, 255, 255),

        2

    )


    # ========================================================
    # PREDICTION
    # ========================================================

    cv2.putText(

        frame,

        f"Sign: {raw_prediction}",

        (15, 56),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (0, 220, 255),

        1

    )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    cv2.putText(

        frame,

        f"Confidence: {confidence * 100:.1f}%",

        (15, 82),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.43,

        (210, 210, 210),

        1

    )


    # ========================================================
    # STATUS
    # ========================================================

    cv2.putText(

        frame,

        recognition_status,

        (15, 108),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (0, 255, 0),

        1

    )


    # ========================================================
    # FPS
    # ========================================================

    cv2.putText(

        frame,

        f"{fps:.1f} FPS",

        (width - 90, 28),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.40,

        (180, 180, 180),

        1

    )


    # ========================================================
    # SPEAK STATUS
    # ========================================================

    if hand_count >= 2:

        speak_status = "SPEAKING..."

    else:

        speak_status = "2 HANDS = SPEAK"


    cv2.putText(

        frame,

        speak_status,

        (width - 180, 55),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.38,

        (180, 180, 180),

        1

    )


    # ========================================================
    # SPACE ZONE
    # ========================================================

    zone_x1 = int(
        SPACE_ZONE_X * width
    )

    zone_y1 = int(
        SPACE_ZONE_Y * height
    )

    zone_x2 = int(
        (SPACE_ZONE_X + SPACE_ZONE_W)
        * width
    )

    zone_y2 = int(
        (SPACE_ZONE_Y + SPACE_ZONE_H)
        * height
    )


    cv2.rectangle(

        frame,

        (zone_x1, zone_y1),

        (zone_x2, zone_y2),

        (100, 100, 100),

        2

    )


    cv2.putText(

        frame,

        "SPACE",

        (
            zone_x1 + 8,
            zone_y1 + 25
        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (220, 220, 220),

        1

    )


    # ========================================================
    # TEXT AREA
    # ========================================================

    text_y = height - 70


    cv2.rectangle(

        frame,

        (10, height - 120),

        (width - 10, height - 10),

        (20, 20, 20),

        -1

    )


    cv2.putText(

        frame,

        "TEXT",

        (20, height - 87),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.40,

        (150, 150, 150),

        1

    )


    display_text = text_buffer

    if len(display_text) > 32:

        display_text = display_text[-32:]


    cv2.putText(

        frame,

        display_text,

        (20, text_y),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.82,

        (255, 255, 255),

        2

    )


    # ========================================================
    # INSTRUCTIONS
    # ========================================================

    cv2.putText(

        frame,

        "Letter = automatic | "
        "Open palm in box = SPACE | "
        "2 hands = SPEAK",

        (15, height - 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.37,

        (150, 150, 150),

        1

    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "Realtime ASL Translator",

        frame

    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # Q
    if key == ord("q"):

        break


    # C
    elif key == ord("c"):

        text_buffer = ""

        print(
            "Text cleared."
        )


# ============================================================
# CLEANUP
# ============================================================

camera.release()

hands.close()

cv2.destroyAllWindows()


print()
print(
    "Realtime ASL translator stopped."
)