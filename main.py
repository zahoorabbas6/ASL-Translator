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

# Minimum neural-network confidence
CONFIDENCE_THRESHOLD = 0.65

# Number of recent predictions used for smoothing
SMOOTHING_WINDOW = 7

# Number of stable frames required before confirmation
STABLE_FRAMES = 4

# Prevent repeated speech
SPEECH_COOLDOWN = 1.2

# ============================================================
# LOAD LABELS
# ============================================================

if not os.path.exists(LABELS_PATH):

    raise FileNotFoundError(
        f"Could not find labels file:\n{LABELS_PATH}"
    )


with open(
    LABELS_PATH,
    "r",
    encoding="utf-8"
) as file:

    CLASS_NAMES = json.load(file)


print("=" * 65)
print("             ASL MODEL")
print("=" * 65)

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
        f"Could not find model:\n{MODEL_PATH}"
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

    min_detection_confidence=0.65,

    min_tracking_confidence=0.65

)


# ============================================================
# TEXT TO SPEECH
# ============================================================

speech_lock = threading.Lock()

last_spoken = ""

last_speech_time = 0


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

        except Exception as error:

            print(
                "[VOICE ERROR]",
                error
            )


    threading.Thread(
        target=worker,
        daemon=True
    ).start()


def speak_if_needed(text):

    global last_spoken
    global last_speech_time

    current_time = time.time()


    if (

        text == last_spoken

        and

        current_time - last_speech_time
        < SPEECH_COOLDOWN

    ):

        return


    last_spoken = text

    last_speech_time = current_time


    speak(text)


# ============================================================
# LANDMARK NORMALIZATION
# ============================================================

def normalize_landmarks(landmarks):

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
    # Put wrist at origin
    # --------------------------------------------------------

    points -= points[0]


    # --------------------------------------------------------
    # Normalize hand size
    #
    # Wrist = landmark 0
    # Middle MCP = landmark 9
    # --------------------------------------------------------

    scale = np.linalg.norm(
        points[9]
    )


    if scale < 1e-6:

        return None


    points /= scale


    return points


# ============================================================
# EXTRACT 63 FEATURES
# ============================================================

def extract_features(landmarks):

    normalized = normalize_landmarks(
        landmarks
    )


    if normalized is None:

        return None


    # 21 landmarks × 3 coordinates = 63
    features = normalized.flatten()


    return features.astype(
        np.float32
    )


# ============================================================
# SOFTMAX
# ============================================================

def softmax(logits):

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

def predict(features):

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
    # Best class
    # --------------------------------------------------------

    best_index = int(
        np.argmax(
            probabilities
        )
    )


    confidence = float(
        probabilities[best_index]
    )


    # --------------------------------------------------------
    # Second best
    # --------------------------------------------------------

    sorted_indices = np.argsort(
        probabilities
    )[::-1]


    second_index = int(
        sorted_indices[1]
    )


    second_confidence = float(
        probabilities[
            second_index
        ]
    )


    label = CLASS_NAMES[
        best_index
    ]


    second_label = CLASS_NAMES[
        second_index
    ]


    # --------------------------------------------------------
    # Confidence rejection
    # --------------------------------------------------------

    if confidence < CONFIDENCE_THRESHOLD:

        label = "UNKNOWN"


    return (
        label,
        confidence,
        second_label,
        second_confidence,
        probabilities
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


# Reduce webcam buffering
camera.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1
)


if not camera.isOpened():

    raise RuntimeError(
        "Could not open webcam."
    )


# ============================================================
# TEMPORAL SMOOTHING
# ============================================================

prediction_history = deque(
    maxlen=SMOOTHING_WINDOW
)


stable_prediction = "UNKNOWN"

stable_count = 0

last_confirmed = "UNKNOWN"


# ============================================================
# TEXT BUFFER
# ============================================================

text_buffer = ""


# ============================================================
# FPS
# ============================================================

previous_time = time.time()

fps = 0


# ============================================================
# START MESSAGE
# ============================================================

print("=" * 65)

print(
    "        ASL STATIC SIGN TRANSLATOR"
)

print("=" * 65)

print()

print(
    "Show an ASL hand sign to the webcam."
)

print()

print(
    "SPACE      Add detected letter"
)

print(
    "BACKSPACE  Delete last character"
)

print(
    "C          Clear text"
)

print(
    "S          Speak current text"
)

print(
    "Q          Quit"
)

print()

print("=" * 65)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()


    if not success:

        print(
            "Could not read webcam frame."
        )

        continue


    # Mirror camera
    frame = cv2.flip(
        frame,
        1
    )


    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    results = hands.process(
        rgb
    )


    current_prediction = "NO HAND"

    confidence = 0.0

    second_label = ""

    second_confidence = 0.0


    # ========================================================
    # HAND DETECTED
    # ========================================================

    if results.multi_hand_landmarks:

        hand = (
            results.multi_hand_landmarks[0]
        )


        # ----------------------------------------------------
        # Extract features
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

                probabilities

            ) = predict(
                features
            )


        # ----------------------------------------------------
        # Draw landmarks
        # ----------------------------------------------------

        mp_draw.draw_landmarks(

            frame,

            hand,

            mp_hands.HAND_CONNECTIONS,

            mp_styles.get_default_hand_landmarks_style(),

            mp_styles.get_default_hand_connections_style()

        )


        # ====================================================
        # TEMPORAL SMOOTHING
        # ====================================================

        prediction_history.append(
            current_prediction
        )


        counts = Counter(
            prediction_history
        )


        if counts:

            candidate, frequency = (
                counts.most_common(1)[0]
            )


            # Need majority agreement
            if frequency >= 4:

                if (
                    candidate
                    ==
                    stable_prediction
                ):

                    stable_count += 1

                else:

                    stable_prediction = (
                        candidate
                    )

                    stable_count = 1


    # ========================================================
    # NO HAND
    # ========================================================

    else:

        prediction_history.clear()

        stable_prediction = "UNKNOWN"

        stable_count = 0

        last_confirmed = "UNKNOWN"


    # ========================================================
    # CONFIRMED SIGN
    # ========================================================

    if (

        stable_prediction
        !=
        "UNKNOWN"

        and

        stable_prediction
        !=
        "NO HAND"

        and

        stable_count
        >=
        STABLE_FRAMES

    ):

        if (
            stable_prediction
            !=
            last_confirmed
        ):

            print(
                f"[DETECTED] "
                f"{stable_prediction} "
                f"{confidence * 100:.1f}%"
            )


            # Speak letter
            speak_if_needed(
                stable_prediction
            )


            last_confirmed = (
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

        current_fps = 1.0 / delta


        fps = (

            fps * 0.9

            +

            current_fps * 0.1

        )


    # ========================================================
    # USER INTERFACE
    # ========================================================

    height, width = (
        frame.shape[:2]
    )


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    cv2.rectangle(

        frame,

        (0, 0),

        (width, 100),

        (20, 20, 20),

        -1

    )


    cv2.putText(

        frame,

        "AI ASL SIGN LANGUAGE TRANSLATOR",

        (15, 30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.62,

        (255, 255, 255),

        2

    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    display_prediction = (
        stable_prediction
    )


    cv2.putText(

        frame,

        f"Sign: {display_prediction}",

        (15, 72),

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

        f"{confidence * 100:.0f}%",

        (width - 100, 32),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"FPS: {fps:.1f}",

        (width - 100, 70),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (180, 180, 180),

        1

    )


    # ========================================================
    # TOP SECOND PREDICTION
    # ========================================================

    cv2.putText(

        frame,

        f"2nd: {second_label} "
        f"{second_confidence * 100:.0f}%",

        (15, 125),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.48,

        (200, 200, 200),

        1

    )


    # ========================================================
    # TEXT BUFFER
    # ========================================================

    cv2.rectangle(

        frame,

        (10, height - 100),

        (width - 10, height - 10),

        (25, 25, 25),

        -1

    )


    cv2.putText(

        frame,

        "TEXT:",

        (20, height - 70),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.5,

        (180, 180, 180),

        1

    )


    cv2.putText(

        frame,

        text_buffer[-30:],

        (90, height - 65),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.85,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        "SPACE=Add  C=Clear  "
        "S=Speak  Q=Quit",

        (20, height - 25),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.45,

        (160, 160, 160),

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
    # Quit
    # --------------------------------------------------------

    if key == ord("q"):

        break


    # --------------------------------------------------------
    # Add letter
    # --------------------------------------------------------

    elif key == 32:

        if (

            stable_prediction
            !=
            "UNKNOWN"

            and

            stable_prediction
            !=
            "NO HAND"

        ):

            text_buffer += (
                stable_prediction
            )


            print(
                "TEXT:",
                text_buffer
            )


    # --------------------------------------------------------
    # Clear
    # --------------------------------------------------------

    elif key == ord("c"):

        text_buffer = ""

        print(
            "Text cleared."
        )


    # --------------------------------------------------------
    # Speak whole text
    # --------------------------------------------------------

    elif key == ord("s"):

        if text_buffer.strip():

            print(
                "[VOICE]",
                text_buffer
            )

            speak(
                text_buffer
            )


    # --------------------------------------------------------
    # Backspace
    # --------------------------------------------------------

    elif key == 8:

        text_buffer = (
            text_buffer[:-1]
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