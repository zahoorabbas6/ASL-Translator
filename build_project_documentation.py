from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT = "ASL_Translator_Project_Documentation.docx"


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def borders(table):
    tbl_pr = table._tbl.tblPr
    el = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), "4")
        tag.set(qn("w:color"), "D9D9D9")
        el.append(tag)
    tbl_pr.append(el)


def set_cell_text(cell, text, bold=False, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    r.bold = bold
    r.font.size = Pt(9)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    borders(t)
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        shade(c, "17365D")
        set_cell_text(c, h, True, "FFFFFF")
        if widths: c.width = Inches(widths[i])
    for row_i, row in enumerate(rows):
        cells = t.add_row().cells
        for i, value in enumerate(row):
            if row_i % 2: shade(cells[i], "F3F7FB")
            set_cell_text(cells[i], value)
            if widths: cells[i].width = Inches(widths[i])
    doc.add_paragraph()
    return t


def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(12 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(5)
    for r in p.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def para(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.12
    if bold_lead and text.startswith(bold_lead):
        r = p.add_run(bold_lead)
        r.bold = True
        p.add_run(text[len(bold_lead):])
    else:
        p.add_run(text)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.add_run(text)


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.7)
sec.bottom_margin = Inches(0.65)
sec.left_margin = Inches(0.8)
sec.right_margin = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"]._element.rPr.rFonts.set(qn("w:ascii"), "Aptos")
styles["Normal"]._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos")
styles["Normal"].font.size = Pt(10.5)

title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("ASL Translator Project Documentation")
r.font.color.rgb = RGBColor(0, 0, 0)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run("Technical documentation for the current repository implementation").italic = True
doc.add_paragraph()
para(doc, "This document explains the American Sign Language translator project as it exists in the repository. The working application is a local desktop Python program that captures webcam video, detects hand landmarks, classifies static ASL symbols with an ONNX model, builds text, and can speak the resulting text. The main integrated implementation is maingui3.py. No source files were changed while preparing this documentation.")

heading(doc, "1 Project Purpose")
para(doc, "The project is designed to help demonstrate computer vision and machine learning for sign-language interaction. A webcam provides live frames; MediaPipe identifies hand geometry; the classifier recognizes a symbol; and the application turns accepted symbols into a growing sentence. The project supports static gestures rather than continuous word-level ASL translation.")

heading(doc, "2 Capabilities and Scope")
table(doc, ["Capability", "Current behavior"], [
    ("Live camera input", "Uses the default webcam at index 0 and requests a 960 by 540 frame size."),
    ("Hand tracking", "MediaPipe Hands detects and tracks up to two hands and draws their landmarks and connections on the frame."),
    ("Symbol recognition", "A local ONNX MLP produces probabilities for 36 labels: a blank label, digits 1 to 9, and letters A to Z."),
    ("Text construction", "Confirmed symbols are appended to an in-memory text buffer that is displayed by the GUI."),
    ("Gesture commands", "Thumbs-up in a camera zone adds a space; two open palms clear text; two non-open hands speak text."),
    ("Speech output", "pyttsx3 reads the buffered sentence asynchronously so the interface remains responsive."),
    ("User interface", "PySide6 presents the video feed, predicted sign, confidence, status, sentence, controls, and keyboard shortcuts."),
], [2.0, 4.5])
para(doc, "Important limitation: the bundled model documentation describes a static landmark classifier. Dynamic signs and natural, continuous ASL sentences are not implemented as a language-recognition system.")

heading(doc, "3 System Architecture")
para(doc, "The application is organized around three cooperating parts: ASLEngine performs perception and recognition, CameraThread owns the webcam loop and sends Qt signals, and MainWindow renders the interface and receives user input. The camera work runs in a QThread so the GUI event loop does not have to perform frame processing directly.")
table(doc, ["Stage", "Input", "Processing", "Output"], [
    ("Capture", "Webcam", "OpenCV VideoCapture reads and mirrors frames.", "BGR video frame"),
    ("Landmarks", "RGB frame", "MediaPipe Hands detects up to two hands with 21 landmarks each.", "Hand landmark lists"),
    ("Features", "21 landmarks", "Wrist-centered and scale-normalized coordinates are flattened.", "63 float values"),
    ("Inference", "63 values", "ONNX Runtime runs the MLP and softmax converts logits to probabilities.", "Label confidence and margin"),
    ("Stabilization", "Frame predictions", "History, consensus, timing, and thresholds prevent immediate repeated additions.", "Confirmed character or command"),
    ("Presentation", "Frame and data dictionary", "Qt signal updates video and visible application state.", "GUI feedback and sentence"),
], [1.1, 1.15, 2.9, 1.35])

heading(doc, "4 Repository Structure")
table(doc, ["Path", "Role"], [
    ("maingui3.py", "Primary integrated desktop application. Contains configuration, speech, ASLEngine, CameraThread, MainWindow, and the program entry point."),
    ("maingui.py and maingui2.py", "Earlier integrated GUI variants with the same broad architecture."),
    ("main.py through main6.py", "Standalone or iterative OpenCV-based recognition prototypes and experiment versions."),
    ("gui4.py", "A large collection of pasted GUI drafts and notes. It imports CameraThread from maingui3, but it is not a clean single-module replacement in its current form."),
    ("models/asl_model/mlp_asl.onnx", "Bundled ONNX neural-network model used for inference."),
    ("models/asl_model/mlp_classes.json", "Ordered class label list consumed by the application."),
    ("models/asl_model/README.md", "Model card with architecture, training, and licensing information."),
    ("download_model.py", "Downloads the pretrained model snapshot from Hugging Face into models/asl_model."),
    ("Readme.md", "Project overview, setup outline, and stated features."),
    ("requirements.txt", "Present but empty in the current repository; it does not currently declare dependencies."),
], [2.3, 4.2])

heading(doc, "5 Recognition Engine")
heading(doc, "5.1 Model loading and labels", 2)
para(doc, "ASLEngine checks for models/asl_model/mlp_asl.onnx and models/asl_model/mlp_classes.json at startup. It loads the ONNX model through ONNX Runtime using CPUExecutionProvider and obtains the input tensor name from the model session. The JSON class list has 36 positions and is indexed with the classifier result.")
heading(doc, "5.2 Landmark normalization", 2)
para(doc, "MediaPipe supplies x, y, and z coordinates for 21 landmarks. The engine subtracts landmark 0, the wrist, from every point so the wrist becomes the origin. It then divides all points by the Euclidean distance from the wrist to landmark 9, the middle-finger MCP joint. This makes the 63-value feature vector more independent of hand location and scale before it is sent to the model.")
heading(doc, "5.3 Prediction and acceptance", 2)
para(doc, "The engine expands the feature vector to a batch of one float32 input, runs the ONNX session, and applies softmax to the output logits. It records the best label, its confidence, and the difference between the best and second-best probabilities. A frame prediction is accepted only when confidence is at least 0.50 and the top-two probability margin is at least 0.15.")
table(doc, ["Setting", "Value", "Purpose"], [
    ("HISTORY_SIZE", "9", "Maximum prediction and confidence history length."),
    ("STABLE_FRAMES", "6", "Minimum stable/consistent predictions needed before confirmation."),
    ("LETTER_CONFIRM_TIME", "0.35 seconds", "Additional hold time before a stable symbol is added."),
    ("CONFIDENCE_THRESHOLD", "0.50", "Minimum top-label probability."),
    ("MARGIN_THRESHOLD", "0.15", "Minimum separation from the second-best class."),
], [2.0, 1.3, 3.2])
para(doc, "When the stable candidate passes the timing and consistency checks, it is appended once to text_buffer and recognition state is reset. This locking/reset behavior is intended to reduce repeated letters while the signer holds a pose.")

heading(doc, "6 Gesture Commands")
table(doc, ["Command", "Detection rule", "Hold time", "Effect"], [
    ("Space", "One thumbs-up hand located in the upper-right space zone of the frame.", "0.8 s", "Appends one space when the buffer is non-empty and does not already end in a space."),
    ("Clear", "Two hands with both identified as open palms.", "1.0 s", "Clears the entire sentence buffer."),
    ("Speak", "Two detected hands that do not meet the two-open-palms clear rule.", "1.0 s", "Sends the non-empty sentence to text-to-speech."),
], [1.0, 2.8, 0.8, 1.9])
para(doc, "Gesture handling takes priority over letter recognition. When two hands are detected, the engine resets old symbol-recognition state so a previous prediction cannot be added while a command is being performed.")

heading(doc, "7 Camera Thread and Data Flow")
para(doc, "CameraThread constructs ASLEngine, opens the configured camera, requests the configured resolution, and sets the capture buffer size to one frame to reduce latency. Each frame is mirrored, processed by the engine, converted from BGR to RGB, copied into a QImage, and emitted through frame_ready(QImage, dict). It also calculates an exponentially smoothed FPS value and includes it in the data dictionary.")
table(doc, ["Data field", "Meaning"], [
    ("sign", "The currently predicted label, or an em dash when no sign is available."),
    ("confidence", "Softmax probability for the predicted label."),
    ("status", "State such as SHOW YOUR HAND, RECOGNIZING, LETTER ADDED, SPACE GESTURE, CLEAR GESTURE, or SPEAK GESTURE."),
    ("gesture", "Command label such as NONE, SPACE, CLEAR, or SPEAK."),
    ("hands", "Number of detected hands."),
    ("sentence", "Current contents of the engine text buffer."),
    ("fps", "Smoothed frames-per-second measurement added by CameraThread."),
], [1.6, 4.9])

heading(doc, "8 User Interface and Controls")
para(doc, "MainWindow is the PySide6 presentation layer. It starts CameraThread, scales incoming camera images while preserving aspect ratio, and reflects the prediction, confidence, status, hand count, FPS, and sentence on screen. Buttons call the engine methods for speaking and clearing. The window also manages a pause state and stops the thread during shutdown.")
table(doc, ["Control", "Action"], [
    ("Speak button or S", "Calls speak_sentence for the current text."),
    ("Clear button or C", "Calls clear_sentence and removes the sentence."),
    ("Space key", "Adds a single space to the text buffer when appropriate."),
    ("Q", "Closes the application."),
    ("Pause control", "Toggles CameraThread.paused so the capture loop temporarily waits."),
], [2.1, 4.4])

heading(doc, "9 Dependencies and Running the Project")
para(doc, "The README identifies Python, OpenCV, MediaPipe, NumPy, ONNX Runtime, PySide6, and pyttsx3 as required technologies. In the checked repository, requirements.txt is empty, so the dependencies must currently be installed manually or added to that file in a future maintenance task. The existing README uses the following basic workflow:")
for command in ["python -m venv .venv", ".venv\\Scripts\\activate", "pip install opencv-python mediapipe numpy onnxruntime PySide6 pyttsx3", "python maingui3.py"]:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    run = p.add_run(command)
    run.font.name = "Consolas"
    run.font.size = Pt(9)
para(doc, "Run the command from the repository root so the relative models/asl_model paths resolve. The model file is already included in this repository; download_model.py is useful only when the model must be retrieved again.")

heading(doc, "10 Performance and Reliability Notes")
bullet(doc, "The model uses CPU inference, and MediaPipe is configured with model_complexity 0 to favor real-time operation.")
bullet(doc, "Camera buffering is limited to one frame to avoid displaying an old queue of frames.")
bullet(doc, "Recognition quality depends on lighting, webcam quality, hand visibility, pose, and how closely the gesture matches the static training data.")
bullet(doc, "The model card reports validation results from its own dataset. Those results should not be interpreted as a guarantee of equivalent accuracy in this application or in every real-world environment.")
bullet(doc, "The clear and speak commands depend on simple geometric rules, so their reliability can vary with hand orientation and framing.")
bullet(doc, "No persistent conversation history, user account, network service, or cloud inference is implemented in the current application.")

heading(doc, "11 Model Attribution and License")
para(doc, "The included model card identifies the model as ASL Hand Gesture Recognizer Landmark MLP by Doruk Dogular, associated with nocontextdoruk, and links to the ASL-HG dataset by Pranto et al. Its included citation metadata lists the model license as CC BY NC 4.0. Any public demonstration, distribution, or commercial planning should review and follow the bundled model license and its dataset attribution requirements.")

heading(doc, "12 Current State Summary")
para(doc, "The repository contains a functioning local ASL-symbol recognition application and several iterative versions. For a presentation or normal launch, maingui3.py is the clearest integrated entry point because it contains the recognition engine, capture thread, GUI, and main function together. The repository would benefit from future consolidation of prototype files and a populated requirements.txt, but those are maintenance recommendations only and were not performed for this documentation request.")

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run("ASL Translator Project Documentation")
for run in footer.runs:
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(90, 90, 90)

doc.save(OUT)
print(OUT)
