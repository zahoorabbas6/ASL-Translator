# 🤟 ASL Sign Language Translator

An AI-powered real-time American Sign Language (ASL) translator that uses computer vision and machine learning to recognize hand gestures through a webcam and convert them into letters and numbers.

## ✨ Features

* 🎥 Real-time webcam hand tracking
* 🤟 ASL alphabet recognition
* 🔢 Number/sign recognition
* 🧠 ONNX-based machine learning model
* 🖐️ MediaPipe hand landmark detection
* 🔊 Text-to-speech output
* 📝 Real-time sentence building
* 🖥️ Graphical user interface
* ⚡ Designed to run locally without requiring cloud AI

## 🛠️ Technologies

* Python
* OpenCV
* MediaPipe
* NumPy
* ONNX Runtime
* PySide6
* pyttsx3

## 🧠 How It Works

The webcam captures the user's hand.

MediaPipe detects the hand and extracts 21 hand landmarks, producing 63 numerical coordinates.

These landmarks are passed to a trained ONNX machine-learning model.

The model predicts the corresponding ASL character.

The recognized characters are then displayed in the application and can be converted into speech.

```text
Webcam
   ↓
OpenCV
   ↓
MediaPipe Hand Landmarks
   ↓
63 Landmark Coordinates
   ↓
ONNX Model
   ↓
ASL Character
   ↓
Sentence Builder
   ↓
Text-to-Speech
```

## 📁 Project Structure

```text
ASL_Translator/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── mlp_asl.onnx
│   └── mlp_classes.json
│
├── assets/
│
└── screenshots/
```

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/zahoorabbas6/ASL-Translator.git
```

Enter the project directory:

```bash
cd ASL-Translator
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run

```bash
python main.py
```

Allow the application to access your webcam.

Place your hand inside the camera frame and perform an ASL gesture.

## 🎯 Current Recognition

The current model supports:

* A-Z
* 0-9

Recognition performance can vary depending on lighting, camera quality, hand position, and gesture execution.

## 🔮 Future Improvements

* Full ASL word recognition
* Continuous sentence recognition
* Dynamic gesture recognition
* Better gesture smoothing
* More robust lighting/pose handling
* Mobile deployment
* Edge-device deployment
* Support for additional sign languages

## 👨‍💻 Author

**Zahoor Abbas**

Student & AI/Computer Vision Developer

GitHub: `@zahoorabbas6`

---

⭐ If you find this project interesting, consider starring the repository.
