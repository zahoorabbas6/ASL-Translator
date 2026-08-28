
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
# RECOGNITION SETTINGS
# ============================================================

# Minimum confidence required
CONFIDENCE_THRESHOLD = 0.80

# Difference between best and second-best prediction
MARGIN_THRESHOLD = 0.15

# Number of predictions kept
HISTORY_SIZE = 9

# Number of matching predictions needed
STABLE_FRAMES = 6


# ============================================================
# SIGN LOCK SETTINGS
# ============================================================

# Frames with no hand required to unlock the previous sign
UNLOCK_NO_HAND_FRAMES = 8

# Frames of a different stable sign required before changing
CHANGE_SIGN_FRAMES = 6


# ============================================================
# TEXT-TO-SPEECH
# ============================================================

SPEECH_RATE = 150
SPEECH_VOLUME = 1.0


# ============================================================
# LOAD LABELS
# ============================================================

if not os.path.exists(LABELS_PATH):

    raise FileNotFoundError(
        f"Labels file not found:\n{LABELS_PATH}"
    )


with open(
    LABELS_PATH,
    "r",
    encoding="utf-8"
) as file:

    CLASS_NAMES = json.load(file)


print("=" * 70)
print("                     ASL MODEL")
print("=" * 70)

print(
    f"Classes loaded: {len(CLASS_NAMES)}"
)

print(CLASS_NAMES)

print()


# ============================================================
# LOAD ONNX MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}"
    )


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
# MEDIAPIPE HANDS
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

                engine.say(text)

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


    # Wrist becomes origin
    points -= points[0]


    # Normalize hand size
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


    return normalized.flatten().astype(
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


    values = np.exp(
        logits
    )


    return values / np.sum(
        values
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
# PREDICTION HISTORY
# ============================================================

prediction_history = deque(
    maxlen=HISTORY_SIZE
)


# ============================================================
# STABLE SIGN
# ============================================================

stable_sign = "UNKNOWN"

stable_count = 0


# ============================================================
# SIGN LOCK STATE
# ============================================================

locked_sign = None

no_hand_counter = 0

different_sign_counter = 0

candidate_change_sign = None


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
# MAIN
# ============================================================

print("=" * 70)

print(
    "                ASL STATIC SIGN TRANSLATOR"
)

print("=" * 70)

print()

print(
    "Recognition:"
)

print(
    "  Confidence : 80%"
)

print(
    "  Margin     : 15%"
)

print(
    "  History    : 9 frames"
)

print(
    "  Stability  : 6 frames"
)

print()

print(
    "SIGN LOCK:"
)

print(
    "  Hold a sign → it is confirmed once."
)

print(
    "  Remove hand → sign unlocks."
)

print(
    "  Change sign → new letter can be detected."
)

print()

print(
    "CONTROLS:"
)

print(
    "  SPACE      Add confirmed letter"
)

print(
    "  BACKSPACE  Delete character"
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


    # Mirror webcam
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


    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    raw_prediction = "NO HAND"

    confidence = 0.0

    second_label = ""

    second_confidence = 0.0

    margin = 0.0


    # ========================================================
    # HAND DETECTED
    # ========================================================

    if results.multi_hand_landmarks:

        # Reset no-hand counter
        no_hand_counter = 0


        hand = (
            results.multi_hand_landmarks[0]
        )


        # ----------------------------------------------------
        # FEATURES
        # ----------------------------------------------------

        features = extract_features(
            hand.landmark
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


        # ----------------------------------------------------
        # DRAW HAND
        # ----------------------------------------------------

        mp_draw.draw_landmarks(

            frame,

            hand,

            mp_hands.HAND_CONNECTIONS,

            mp_styles.get_default_hand_landmarks_style(),

            mp_styles.get_default_hand_connections_style()

        )


        # ====================================================
        # HISTORY
        # ====================================================

        if raw_prediction != "UNKNOWN":

            prediction_history.append(
                raw_prediction
            )

        else:

            # Don't completely destroy history
            # because of one uncertain frame.

            prediction_history.append(
                "UNKNOWN"
            )


        # ====================================================
        # FIND STABLE SIGN
        # ====================================================

        valid_predictions = [

            p

            for p in prediction_history

            if p != "UNKNOWN"

        ]


        if len(valid_predictions) >= 5:

            counts = Counter(
                valid_predictions
            )


            candidate, count = (
                counts.most_common(1)[0]
            )


            if count >= STABLE_FRAMES:

                if candidate == stable_sign:

                    stable_count += 1

                else:

                    stable_sign = candidate

                    stable_count = 1

            else:

                stable_count = 0


        # ====================================================
        # SIGN LOCK STATE MACHINE
        # ====================================================

        if stable_sign != "UNKNOWN":

            # ------------------------------------------------
            # Nothing is locked yet
            # ------------------------------------------------

            if locked_sign is None:

                if (
                    stable_count
                    >=
                    STABLE_FRAMES
                ):

                    locked_sign = stable_sign

                    print(
                        f"[CONFIRMED] "
                        f"{locked_sign} | "
                        f"{confidence * 100:.1f}% | "
                        f"Margin "
                        f"{margin * 100:.1f}%"
                    )


            # ------------------------------------------------
            # Same sign is still being held
            # ------------------------------------------------

            elif stable_sign == locked_sign:

                different_sign_counter = 0

                candidate_change_sign = None


            # ------------------------------------------------
            # A DIFFERENT sign appeared
            # ------------------------------------------------

            else:

                if (
                    candidate_change_sign
                    ==
                    stable_sign
                ):

                    different_sign_counter += 1

                else:

                    candidate_change_sign = (
                        stable_sign
                    )

                    different_sign_counter = 1


                # --------------------------------------------
                # Different sign stable enough
                # --------------------------------------------

                if (

                    different_sign_counter
                    >=
                    CHANGE_SIGN_FRAMES

                ):

                    locked_sign = stable_sign

                    different_sign_counter = 0

                    candidate_change_sign = None


                    print(
                        f"[CONFIRMED] "
                        f"{locked_sign} | "
                        f"{confidence * 100:.1f}% | "
                        f"Margin "
                        f"{margin * 100:.1f}%"
                    )


    # ========================================================
    # NO HAND
    # ========================================================

    else:

        no_hand_counter += 1


        prediction_history.clear()


        stable_sign = "UNKNOWN"

        stable_count = 0


        different_sign_counter = 0

        candidate_change_sign = None


        # ----------------------------------------------------
        # Unlock after hand disappears
        # ----------------------------------------------------

        if (
            no_hand_counter
            >=
            UNLOCK_NO_HAND_FRAMES
        ):

            if locked_sign is not None:

                print(
                    f"[UNLOCKED] "
                    f"{locked_sign}"
                )


            locked_sign = None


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
    # UI
    # ========================================================

    cv2.rectangle(

        frame,

        (0, 0),

        (width, 145),

        (20, 20, 20),

        -1

    )


    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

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
    # RAW
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Raw: {raw_prediction}",

        (15, 60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (170, 170, 170),

        1

    )


    # --------------------------------------------------------
    # STABLE
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Stable: {stable_sign}",

        (15, 87),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (0, 220, 255),

        2

    )


    # --------------------------------------------------------
    # LOCKED
    # --------------------------------------------------------

    locked_display = (
        locked_sign
        if locked_sign is not None
        else "-"
    )


    cv2.putText(

        frame,

        f"Locked: {locked_display}",

        (15, 116),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (0, 255, 0),

        2

    )


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"{confidence * 100:.1f}%",

        (width - 80, 30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (255, 255, 255),

        1

    )


    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"{fps:.1f} FPS",

        (width - 100, 60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.40,

        (160, 160, 160),

        1

    )


    # --------------------------------------------------------
    # Stability
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"{stable_count}/{STABLE_FRAMES}",

        (width - 100, 87),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.40,

        (160, 160, 160),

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
    # SHOW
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
    # SPACE = ADD LOCKED SIGN
    # --------------------------------------------------------

    elif key == 32:

        if locked_sign is not None:

            text_buffer += locked_sign

            print(
                f"TEXT: {text_buffer}"
            )

        else:

            print(
                "[INFO] No confirmed sign."
            )


    # --------------------------------------------------------
    # BACKSPACE
    # --------------------------------------------------------

    elif key == 8:

        if text_buffer:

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