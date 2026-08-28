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


# ------------------------------------------------------------
# Recognition settings
# ------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.80

MARGIN_THRESHOLD = 0.15

HISTORY_SIZE = 9

REQUIRED_STABLE_FRAMES = 6


# ------------------------------------------------------------
# How long the same sign must be released before it can
# be detected again.
# ------------------------------------------------------------

SIGN_RESET_FRAMES = 8


# ------------------------------------------------------------
# Speech
# ------------------------------------------------------------

SPEECH_RATE = 150
SPEECH_VOLUME = 1.0


# ============================================================
# LOAD LABELS
# ============================================================

if not os.path.exists(LABELS_PATH):

    raise FileNotFoundError(
        f"\nLabels file not found:\n{LABELS_PATH}"
    )


with open(
    LABELS_PATH,
    "r",
    encoding="utf-8"
) as file:

    CLASS_NAMES = json.load(file)


print("=" * 70)

print(
    "                 ASL MODEL"
)

print("=" * 70)

print(
    f"Classes loaded: {len(CLASS_NAMES)}"
)

print(
    CLASS_NAMES
)

print()


# ============================================================
# LOAD ONNX MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"\nModel not found:\n{MODEL_PATH}"
    )


print(
    "Loading ONNX model..."
)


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

mp_styles = mp.solutions.drawing_styles


hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=1,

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

                engine.say(
                    text
                )

                engine.runAndWait()

                engine.stop()

        except Exception as error:

            print(
                "[VOICE ERROR]",
                error
            )


    threading.Thread(
        target=worker,
        daemon=True
    ).start()


# ============================================================
# LANDMARK NORMALIZATION
# ============================================================

def normalize_landmarks(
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


    # --------------------------------------------------------
    # Wrist becomes origin
    # --------------------------------------------------------

    points -= points[0]


    # --------------------------------------------------------
    # Normalize hand size
    # --------------------------------------------------------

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

    input_data = np.expand_dims(
        features,
        axis=0
    ).astype(
        np.float32
    )


    outputs = session.run(

        None,

        {
            input_info.name:
            input_data
        }

    )


    logits = outputs[0][0]


    probabilities = softmax(
        logits
    )


    # --------------------------------------------------------
    # Sort predictions
    # --------------------------------------------------------

    sorted_indices = np.argsort(
        probabilities
    )[::-1]


    best_index = int(
        sorted_indices[0]
    )

    second_index = int(
        sorted_indices[1]
    )


    best_probability = float(
        probabilities[
            best_index
        ]
    )


    second_probability = float(
        probabilities[
            second_index
        ]
    )


    best_label = CLASS_NAMES[
        best_index
    ]


    second_label = CLASS_NAMES[
        second_index
    ]


    # --------------------------------------------------------
    # Confidence margin
    # --------------------------------------------------------

    margin = (
        best_probability
        -
        second_probability
    )


    # --------------------------------------------------------
    # Strict rejection
    # --------------------------------------------------------

    accepted = (

        best_probability
        >=
        CONFIDENCE_THRESHOLD

        and

        margin
        >=
        MARGIN_THRESHOLD

    )


    if accepted:

        prediction = best_label

    else:

        prediction = "UNKNOWN"


    return (

        prediction,

        best_probability,

        second_label,

        second_probability,

        margin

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
# RECOGNITION STATE
# ============================================================

prediction_history = deque(
    maxlen=HISTORY_SIZE
)


stable_prediction = "UNKNOWN"

stable_counter = 0


# ------------------------------------------------------------
# Last sign that was actually accepted
# ------------------------------------------------------------

last_confirmed_sign = None


# ------------------------------------------------------------
# Frames without the previous sign
# ------------------------------------------------------------

reset_counter = 0


# ============================================================
# TEXT BUFFER
# ============================================================

text_buffer = ""


# ============================================================
# FPS
# ============================================================

previous_time = time.time()

fps = 0.0


# ============================================================
# START
# ============================================================

print("=" * 70)

print(
    "              ASL STATIC SIGN TRANSLATOR"
)

print("=" * 70)

print()

print(
    "Recognition:"
)

print(
    "  Confidence threshold : 80%"
)

print(
    "  Prediction margin    : 15%"
)

print(
    "  History              : 9 frames"
)

print(
    "  Stable frames        : 6"
)

print()

print(
    "CONTROLS"
)

print(
    "  SPACE      Add detected letter"
)

print(
    "  BACKSPACE  Delete last character"
)

print(
    "  C          Clear text"
)

print(
    "  S          Speak text"
)

print(
    "  Q          Quit"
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


    # --------------------------------------------------------
    # Mirror image
    # --------------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )


    height, width = (
        frame.shape[:2]
    )


    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    rgb.flags.writeable = False


    results = hands.process(
        rgb
    )


    rgb.flags.writeable = True


    # --------------------------------------------------------
    # Default values
    # --------------------------------------------------------

    current_prediction = "NO HAND"

    confidence = 0.0

    second_label = ""

    second_confidence = 0.0

    margin = 0.0


    # ========================================================
    # HAND FOUND
    # ========================================================

    if results.multi_hand_landmarks:

        hand = (
            results.multi_hand_landmarks[0]
        )


        # ----------------------------------------------------
        # Extract landmarks
        # ----------------------------------------------------

        features = extract_features(
            hand.landmark
        )


        if features is not None:

            (

                current_prediction,

                confidence,

                second_label,

                second_confidence,

                margin

            ) = predict(
                features
            )


        # ----------------------------------------------------
        # Draw hand
        # ----------------------------------------------------

        mp_draw.draw_landmarks(

            frame,

            hand,

            mp_hands.HAND_CONNECTIONS,

            mp_styles.get_default_hand_landmarks_style(),

            mp_styles.get_default_hand_connections_style()

        )


        # ====================================================
        # ADD ONLY VALID PREDICTIONS TO HISTORY
        # ====================================================

        if current_prediction != "UNKNOWN":

            prediction_history.append(
                current_prediction
            )

        else:

            # Don't allow uncertain predictions
            # to replace a good history instantly.

            if len(prediction_history) > 0:

                prediction_history.append(
                    "UNKNOWN"
                )


        # ====================================================
        # FIND MAJORITY PREDICTION
        # ====================================================

        if len(prediction_history) >= 5:

            valid_predictions = [

                p

                for p in prediction_history

                if p != "UNKNOWN"

            ]


            if valid_predictions:

                counts = Counter(
                    valid_predictions
                )


                candidate, count = (
                    counts.most_common(1)[0]
                )


                # ------------------------------------------------
                # Require majority agreement
                # ------------------------------------------------

                if count >= 6:

                    if (
                        candidate
                        ==
                        stable_prediction
                    ):

                        stable_counter += 1

                    else:

                        stable_prediction = (
                            candidate
                        )

                        stable_counter = 1


                else:

                    stable_counter = 0


    # ========================================================
    # NO HAND
    # ========================================================

    else:

        prediction_history.clear()

        stable_prediction = "UNKNOWN"

        stable_counter = 0


        reset_counter += 1


        if (
            reset_counter
            >=
            SIGN_RESET_FRAMES
        ):

            last_confirmed_sign = None


    # ========================================================
    # HAND PRESENT
    # ========================================================

    if results.multi_hand_landmarks:

        reset_counter = 0


    # ========================================================
    # CONFIRM SIGN
    # ========================================================

    if (

        stable_prediction
        !=
        "UNKNOWN"

        and

        stable_counter
        >=
        REQUIRED_STABLE_FRAMES

        and

        confidence
        >=
        CONFIDENCE_THRESHOLD

        and

        margin
        >=
        MARGIN_THRESHOLD

    ):

        # ----------------------------------------------------
        # Prevent duplicate detection
        # ----------------------------------------------------

        if (
            stable_prediction
            !=
            last_confirmed_sign
        ):

            print(

                f"[CONFIRMED] "
                f"{stable_prediction} | "
                f"Confidence: "
                f"{confidence * 100:.1f}% | "
                f"Margin: "
                f"{margin * 100:.1f}%"

            )


            last_confirmed_sign = (
                stable_prediction
            )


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

        current_fps = (
            1.0 / delta
        )


        fps = (

            fps * 0.9

            +

            current_fps * 0.1

        )


    # ========================================================
    # UI HEADER
    # ========================================================

    cv2.rectangle(

        frame,

        (0, 0),

        (width, 125),

        (20, 20, 20),

        -1

    )


    cv2.putText(

        frame,

        "AI ASL STATIC SIGN TRANSLATOR",

        (15, 28),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.58,

        (255, 255, 255),

        2

    )


    # --------------------------------------------------------
    # Current prediction
    # --------------------------------------------------------

    if stable_prediction != "UNKNOWN":

        display_sign = (
            stable_prediction
        )

    else:

        display_sign = "?"


    cv2.putText(

        frame,

        f"Sign: {display_sign}",

        (15, 67),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.9,

        (0, 255, 0),

        2

    )


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Confidence: "
        f"{confidence * 100:.1f}%",

        (170, 67),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (220, 220, 220),

        1

    )


    # --------------------------------------------------------
    # Margin
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Margin: "
        f"{margin * 100:.1f}%",

        (170, 92),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.43,

        (170, 170, 170),

        1

    )


    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"FPS: {fps:.1f}",

        (width - 90, 28),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (180, 180, 180),

        1

    )


    # --------------------------------------------------------
    # Stability
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Stable: "
        f"{stable_counter}/"
        f"{REQUIRED_STABLE_FRAMES}",

        (width - 150, 92),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.42,

        (180, 180, 180),

        1

    )


    # ========================================================
    # SECOND BEST
    # ========================================================

    if second_label:

        cv2.putText(

            frame,

            f"2nd: {second_label} "
            f"{second_confidence * 100:.0f}%",

            (15, 112),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.38,

            (150, 150, 150),

            1

        )


    # ========================================================
    # TEXT BOX
    # ========================================================

    cv2.rectangle(

        frame,

        (10, height - 105),

        (width - 10, height - 10),

        (25, 25, 25),

        -1

    )


    cv2.putText(

        frame,

        "TEXT:",

        (20, height - 73),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (170, 170, 170),

        1

    )


    cv2.putText(

        frame,

        text_buffer[-30:],

        (90, height - 67),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.85,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        "SPACE:Add  C:Clear  "
        "S:Speak  Q:Quit",

        (20, height - 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.42,

        (150, 150, 150),

        1

    )


    # ========================================================
    # SHOW WINDOW
    # ========================================================

    cv2.imshow(

        "ASL Static Sign Translator",

        frame

    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # --------------------------------------------------------
    # QUIT
    # --------------------------------------------------------

    if key == ord("q"):

        break


    # --------------------------------------------------------
    # ADD LETTER
    # --------------------------------------------------------

    elif key == 32:

        if (

            last_confirmed_sign
            is not None

        ):

            text_buffer += (
                last_confirmed_sign
            )


            print(
                f"TEXT: {text_buffer}"
            )


    # --------------------------------------------------------
    # BACKSPACE
    # --------------------------------------------------------

    elif key == 8:

        text_buffer = (
            text_buffer[:-1]
        )


        print(
            f"TEXT: {text_buffer}"
        )


    # --------------------------------------------------------
    # CLEAR
    # --------------------------------------------------------

    elif key == ord("c"):

        text_buffer = ""

        last_confirmed_sign = None

        print(
            "Text cleared."
        )


    # --------------------------------------------------------
    # SPEAK
    # --------------------------------------------------------

    elif key == ord("s"):

        if text_buffer.strip():

            print(
                f"[VOICE] "
                f"{text_buffer}"
            )


            speak(
                text_buffer
            )


# ============================================================
# CLEANUP
# ============================================================

camera.release()

hands.close()

cv2.destroyAllWindows()


print()

print(
    "ASL translator stopped."
)