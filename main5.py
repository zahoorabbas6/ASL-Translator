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
# AUTOMATIC LETTER SYSTEM
# ============================================================

LETTER_CONFIRM_TIME = 0.35


# ============================================================
# SPACE GESTURE
# ============================================================

SPACE_HOLD_TIME = 0.80

SPACE_ZONE_X = 0.72
SPACE_ZONE_Y = 0.05
SPACE_ZONE_W = 0.25
SPACE_ZONE_H = 0.25


# ============================================================
# CLEAR GESTURE
# ============================================================

CLEAR_HOLD_TIME = 1.0


# ============================================================
# SPEAK GESTURE
# ============================================================

SPEAK_HOLD_TIME = 1.0


# ============================================================
# TEXT TO SPEECH
# ============================================================

SPEECH_RATE = 150
SPEECH_VOLUME = 1.0


# ============================================================
# LOAD LABELS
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


with open(
    LABELS_PATH,
    "r",
    encoding="utf-8"
) as f:

    CLASS_NAMES = json.load(f)


print(
    f"Classes loaded: {len(CLASS_NAMES)}"
)

print(CLASS_NAMES)

print()


# ============================================================
# LOAD ONNX MODEL
# ============================================================

print("Loading ONNX model...")


session = ort.InferenceSession(

    MODEL_PATH,

    providers=[
        "CPUExecutionProvider"
    ]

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


print(
    "ONNX model loaded successfully."
)

print()


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils

mp_styles = (
    mp.solutions.drawing_styles
)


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
                    SPEECH_RATE
                )

                engine.setProperty(
                    "volume",
                    SPEECH_VOLUME
                )

                engine.say(text)

                engine.runAndWait()

                engine.stop()

        except Exception as e:

            print(
                "[VOICE ERROR]",
                e
            )


    threading.Thread(
        target=worker,
        daemon=True
    ).start()


# ============================================================
# LANDMARK NORMALIZATION
#
# IMPORTANT:
# This is intentionally the simple Main3-style
# normalization.
# ============================================================

def normalize_landmarks(
    landmarks
):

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


    # Wrist becomes origin.

    points -= points[0]


    # Scale using wrist -> middle MCP.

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

def extract_features(
    landmarks
):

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

def softmax(
    logits
):

    logits = (
        logits
        -
        np.max(logits)
    )


    exp_values = np.exp(
        logits
    )


    return (
        exp_values
        /
        np.sum(exp_values)
    )


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict(
    features
):

    data = np.expand_dims(
        features,
        axis=0
    ).astype(
        np.float32
    )


    output = session.run(

        None,

        {
            input_info.name:
            data
        }

    )


    logits = output[0][0]


    probabilities = softmax(
        logits
    )


    indices = np.argsort(
        probabilities
    )[::-1
    ]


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
# FINGER DETECTION
# ============================================================

def finger_extended(
    points,
    tip,
    pip
):

    return (
        points[tip].y
        <
        points[pip].y
    )


# ============================================================
# OPEN PALM
# ============================================================

def is_open_palm(
    hand
):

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


    extended_count = sum(

        [
            index_open,
            middle_open,
            ring_open,
            pinky_open
        ]

    )


    return (
        extended_count >= 4
    )


# ============================================================
# FIST
# ============================================================

def is_fist(
    hand
):

    points = hand.landmark


    index_folded = (
        points[8].y
        >
        points[6].y
    )


    middle_folded = (
        points[12].y
        >
        points[10].y
    )


    ring_folded = (
        points[16].y
        >
        points[14].y
    )


    pinky_folded = (
        points[20].y
        >
        points[18].y
    )


    folded_count = sum(

        [
            index_folded,
            middle_folded,
            ring_folded,
            pinky_folded
        ]

    )


    return (
        folded_count >= 4
    )


# ============================================================
# SPACE ZONE
# ============================================================

def hand_in_space_zone(
    hand
):

    points = hand.landmark


    xs = [
        p.x
        for p in points
    ]


    ys = [
        p.y
        for p in points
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

        SPACE_ZONE_X
        <=
        center_x
        <=
        SPACE_ZONE_X
        +
        SPACE_ZONE_W

        and

        SPACE_ZONE_Y
        <=
        center_y
        <=
        SPACE_ZONE_Y
        +
        SPACE_ZONE_H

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
# RECOGNITION STATE
# ============================================================

stable_sign = None

stable_count = 0

locked_sign = None

sign_confirm_start = None


# ============================================================
# SPACE STATE
# ============================================================

space_start = None

space_triggered = False


# ============================================================
# CLEAR STATE
# ============================================================

clear_start = None

clear_triggered = False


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
# START MESSAGE
# ============================================================

print("=" * 70)

print(
    "             REALTIME ASL SENTENCE TRANSLATOR"
)

print("=" * 70)

print()

print(
    "LETTER:"
)

print(
    "  Show an ASL letter."
)

print(
    "  Hold it steady."
)

print(
    "  Letter is added automatically."
)

print()

print(
    "SPACE:"
)

print(
    "  Open palm inside SPACE box."
)

print(
    "  Hold for 0.8 seconds."
)

print()

print(
    "CLEAR:"
)

print(
    "  Closed fist."
)

print(
    "  Hold for 1 second."
)

print()

print(
    "SPEAK:"
)

print(
    "  Show both hands."
)

print(
    "  Hold for 1 second."
)

print()

print(
    "KEYBOARD:"
)

print(
    "  C = Emergency clear"
)

print(
    "  Q = Quit"
)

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


    height, width = (
        frame.shape[:2]
    )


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
    # DRAW HANDS
    # ========================================================

    if results.multi_hand_landmarks:

        for hand in (
            results.multi_hand_landmarks
        ):

            mp_draw.draw_landmarks(

                frame,

                hand,

                mp_hands.HAND_CONNECTIONS,

                mp_styles.get_default_hand_landmarks_style(),

                mp_styles.get_default_hand_connections_style()

            )


    # ========================================================
    # DEFAULT DISPLAY VALUES
    # ========================================================

    raw_prediction = "-"

    confidence = 0.0

    margin = 0.0

    status = "SHOW HAND"


    # ========================================================
    # TWO HANDS = SPEAK
    # ========================================================

    if hand_count >= 2:

        status = "SPEAK GESTURE"


        # Reset letter recognition.

        prediction_history.clear()

        confidence_history.clear()

        stable_sign = None

        stable_count = 0

        locked_sign = None

        sign_confirm_start = None


        if speak_start is None:

            speak_start = time.time()

            speech_triggered = False


        elapsed = (
            time.time()
            -
            speak_start
        )


        if (

            elapsed
            >=
            SPEAK_HOLD_TIME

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
    # ONE HAND MODE
    # ========================================================

    if (
        primary_hand is not None
        and
        hand_count == 1
    ):

        # ====================================================
        # CLEAR GESTURE
        # ====================================================

        if is_fist(
            primary_hand
        ):

            status = "CLEAR GESTURE"


            # Stop letter recognition.

            prediction_history.clear()

            confidence_history.clear()

            stable_sign = None

            stable_count = 0

            locked_sign = None

            sign_confirm_start = None


            # Start timer.

            if clear_start is None:

                clear_start = time.time()

                clear_triggered = False


            elapsed = (
                time.time()
                -
                clear_start
            )


            # Trigger after one second.

            if (

                elapsed
                >=
                CLEAR_HOLD_TIME

                and

                not clear_triggered

            ):

                if text_buffer:

                    text_buffer = ""

                    print(
                        "[CLEAR] "
                        "Sentence cleared."
                    )

                else:

                    print(
                        "[CLEAR] "
                        "Sentence already empty."
                    )


                clear_triggered = True


            # Don't run space or letter recognition.

            space_start = None

            space_triggered = False


        else:

            clear_start = None

            clear_triggered = False


            # =================================================
            # SPACE GESTURE
            # =================================================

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

                status = "SPACE GESTURE"


                # Stop letter recognition.

                prediction_history.clear()

                confidence_history.clear()

                stable_sign = None

                stable_count = 0

                locked_sign = None

                sign_confirm_start = None


                if space_start is None:

                    space_start = time.time()

                    space_triggered = False


                elapsed = (
                    time.time()
                    -
                    space_start
                )


                if (

                    elapsed
                    >=
                    SPACE_HOLD_TIME

                    and

                    not space_triggered

                ):

                    # Don't add multiple spaces.

                    if (

                        text_buffer

                        and

                        not text_buffer.endswith(
                            " "
                        )

                    ):

                        text_buffer += " "


                        print(
                            f"TEXT: "
                            f"{text_buffer}"
                        )


                    space_triggered = True


            else:

                space_start = None

                space_triggered = False


                # =================================================
                # LETTER RECOGNITION
                # =================================================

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


                    status = "RECOGNIZING"


                    # ---------------------------------------------
                    # CONFIDENCE FILTER
                    # ---------------------------------------------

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


                    # =================================================
                    # STABILITY
                    # =================================================

                    valid_predictions = [

                        p

                        for p in prediction_history

                        if p != "UNKNOWN"

                    ]


                    if len(valid_predictions) >= (
                        STABLE_FRAMES
                    ):

                        counts = Counter(
                            valid_predictions
                        )


                        candidate, count = (
                            counts.most_common(1)[0]
                        )


                        recent = (
                            valid_predictions[
                                -STABLE_FRAMES:
                            ]
                        )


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

                            average_confidence = (

                                sum(
                                    candidate_confidences
                                )

                                /

                                len(
                                    candidate_confidences
                                )

                            )

                        else:

                            average_confidence = 0.0


                        if (

                            count
                            >=
                            STABLE_FRAMES

                            and

                            consistency
                            >=
                            0.75

                            and

                            average_confidence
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


                    # =================================================
                    # AUTOMATIC LETTER
                    # =================================================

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

                        (
                            time.time()
                            -
                            sign_confirm_start
                        )
                        >=
                        LETTER_CONFIRM_TIME

                    ):

                        # Only add once.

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


                            # Clear history to prevent
                            # repeated insertion.

                            prediction_history.clear()

                            confidence_history.clear()

                            stable_count = 0

                            sign_confirm_start = None


    # ========================================================
    # NO HAND
    # ========================================================

    elif hand_count == 0:

        status = "SHOW HAND"


        # Reset recognition.

        prediction_history.clear()

        confidence_history.clear()

        stable_sign = None

        stable_count = 0

        locked_sign = None

        sign_confirm_start = None


        # Reset gestures.

        space_start = None

        space_triggered = False

        clear_start = None

        clear_triggered = False


    # ========================================================
    # FPS
    # ========================================================

    current_time = time.time()


    dt = (
        current_time
        -
        previous_time
    )


    previous_time = current_time


    if dt > 0:

        current_fps = (
            1.0
            /
            dt
        )


        fps = (
            fps * 0.90
            +
            current_fps * 0.10
        )


    # ========================================================
    # HEADER
    # ========================================================

    cv2.rectangle(

        frame,

        (0, 0),

        (width, 160),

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
    # SIGN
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

        f"Confidence: "
        f"{confidence * 100:.1f}%",

        (15, 82),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.42,

        (210, 210, 210),

        1

    )


    # ========================================================
    # STATUS
    # ========================================================

    cv2.putText(

        frame,

        status,

        (15, 109),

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
    # SPACE BOX
    # ========================================================

    zone_x1 = int(
        SPACE_ZONE_X * width
    )

    zone_y1 = int(
        SPACE_ZONE_Y * height
    )

    zone_x2 = int(
        (
            SPACE_ZONE_X
            +
            SPACE_ZONE_W
        )
        *
        width
    )

    zone_y2 = int(
        (
            SPACE_ZONE_Y
            +
            SPACE_ZONE_H
        )
        *
        height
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

        "OPEN PALM = SPACE",

        (
            zone_x1 + 5,
            zone_y1 + 22
        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.35,

        (220, 220, 220),

        1

    )


    # ========================================================
    # TEXT BOX
    # ========================================================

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

        display_text = (
            display_text[-32:]
        )


    cv2.putText(

        frame,

        display_text,

        (20, height - 57),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.80,

        (255, 255, 255),

        2

    )


    # ========================================================
    # INSTRUCTIONS
    # ========================================================

    cv2.putText(

        frame,

        "Letter=Auto | "
        "Palm=Space | "
        "Fist=Clear | "
        "2 Hands=Speak",

        (15, height - 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.36,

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

    key = (
        cv2.waitKey(1)
        &
        0xFF
    )


    # Quit

    if key == ord("q"):

        break


    # Emergency clear

    elif key == ord("c"):

        text_buffer = ""

        print(
            "[CLEAR] "
            "Sentence cleared."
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