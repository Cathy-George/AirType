import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import ctypes
import tkinter as tk

from pynput.mouse import Controller as MouseController, Button as MouseButton
from pynput.keyboard import Controller as KeyboardController, Key


# ============================================================
# LOAD ML MODEL
# ============================================================

MODEL_FILE = "gesture_model.pkl"

model = joblib.load(MODEL_FILE)

print("ML model loaded successfully!")


# ============================================================
# CONTROLLERS
# ============================================================

os_mouse = MouseController()
keyboard = KeyboardController()


# ============================================================
# SCREEN SIZE
# ============================================================

screen_w = ctypes.windll.user32.GetSystemMetrics(0)
screen_h = ctypes.windll.user32.GetSystemMetrics(1)

print("Screen size:", screen_w, "x", screen_h)


# ============================================================
# GESTURE STATE
# ============================================================

# Right-hand keyboard states
keyboard_was_pinching = False
keyboard_was_fisting = False

# Left-hand mouse state
mouse_was_pinching = False


# ============================================================
# RIGHT-HAND CURSOR SMOOTHING
# ============================================================

right_plocX = 0
right_plocY = 0

right_smoothing = 3


# ============================================================
# LEFT-HAND MOUSE SMOOTHING
# ============================================================

plocX = 0
plocY = 0

clocX = 0
clocY = 0

smoothing = 3

MOVEMENT_THRESHOLD = 15


# ============================================================
# KEYBOARD LAYOUT
# ============================================================

keys = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", ";"],
    ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "/"]
]


# ============================================================
# SCREEN VIRTUAL KEYBOARD
# ============================================================

root = tk.Tk()
def quit_program(event=None):
    root.quit()

root.bind("<Escape>", quit_program)

# Remove normal window border
root.overrideredirect(True)

# Keep keyboard above other windows
root.attributes("-topmost", True)

# Black parts of the window become transparent
root.wm_attributes("-transparentcolor", "black")


# ------------------------------------------------------------
# Keyboard window size
# ------------------------------------------------------------

keyboard_screen_w = 900
keyboard_screen_h = 270


# Center keyboard horizontally
keyboard_x = (screen_w - keyboard_screen_w) // 2

# Place keyboard near bottom of screen
keyboard_y = screen_h - keyboard_screen_h - 150


root.geometry(
    f"{keyboard_screen_w}x{keyboard_screen_h}"
    f"+{keyboard_x}+{keyboard_y}"
)


# ============================================================
# KEYBOARD CANVAS
# ============================================================

keyboard_canvas = tk.Canvas(
    root,
    width=keyboard_screen_w,
    height=keyboard_screen_h,
    bg="black",
    highlightthickness=0
)

keyboard_canvas.pack()


# ============================================================
# CREATE SCREEN KEYBOARD
# ============================================================

screen_buttons = []

screen_button_width = 75
screen_button_height = 60
screen_gap = 10

screen_start_y = 20


for row_index, row in enumerate(keys):

    # Calculate width of current row
    row_width = (
        len(row) * screen_button_width
        + (len(row) - 1) * screen_gap
    )

    # Center current row
    row_start_x = (
        keyboard_screen_w - row_width
    ) // 2

    for col_index, key in enumerate(row):

        x1 = row_start_x + col_index * (
            screen_button_width + screen_gap
        )

        y1 = screen_start_y + row_index * (
            screen_button_height + screen_gap
        )

        # Draw key rectangle
        rectangle = keyboard_canvas.create_rectangle(
            x1,
            y1,
            x1 + screen_button_width,
            y1 + screen_button_height,
            outline="white",
            width=2
        )

        # Draw key text
        text = keyboard_canvas.create_text(
            x1 + screen_button_width // 2,
            y1 + screen_button_height // 2,
            text=key,
            fill="white",
            font=("Arial", 20)
        )

        # Store key information
        screen_buttons.append({
            "key": key,
            "x1": x1,
            "y1": y1,
            "x2": x1 + screen_button_width,
            "y2": y1 + screen_button_height,
            "rectangle": rectangle,
            "text": text
        })


root.update()


# ============================================================
# SCREEN KEYBOARD HIGHLIGHT
# ============================================================

def update_screen_keyboard_highlight(screen_x, screen_y):
    """
    Convert Windows screen coordinates into
    keyboard-window coordinates and highlight
    the key under the index finger.
    """

    # Convert screen coordinates to keyboard-local coordinates
    local_x = screen_x - keyboard_x
    local_y = screen_y - keyboard_y

    highlighted = None

    for button in screen_buttons:

        if (
            button["x1"] <= local_x <= button["x2"]
            and
            button["y1"] <= local_y <= button["y2"]
        ):

            highlighted = button

            # Highlight key
            keyboard_canvas.itemconfig(
                button["rectangle"],
                outline="green",
                width=4
            )

            keyboard_canvas.itemconfig(
                button["text"],
                fill="green"
            )

        else:

            # Normal key
            keyboard_canvas.itemconfig(
                button["rectangle"],
                outline="white",
                width=2
            )

            keyboard_canvas.itemconfig(
                button["text"],
                fill="white"
            )

    return highlighted


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(hand_landmarks):

    landmarks = []

    # Wrist landmark = 0
    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y
    base_z = hand_landmarks.landmark[0].z

    # Extract all 21 landmarks
    for landmark in hand_landmarks.landmark:

        # Make coordinates relative to wrist
        landmarks.append(landmark.x - base_x)
        landmarks.append(landmark.y - base_y)
        landmarks.append(landmark.z - base_z)

    return landmarks


# ============================================================
# MEDIAPIPE
# ============================================================

mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils

hands = mpHands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=2
)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)


if not cap.isOpened():

    print("Could not open camera")

    root.destroy()

    exit()


# ============================================================
# MAIN LOOP
# ============================================================

running = True


while running:

    # --------------------------------------------------------
    # Read camera frame
    # --------------------------------------------------------

    success, frame = cap.read()

    if not success:

        print("Could not read camera frame")

        break


    # --------------------------------------------------------
    # Mirror camera
    # --------------------------------------------------------

    frame = cv2.flip(frame, 1)


    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # Detect hands
    # --------------------------------------------------------

    results = hands.process(rgb)


    # --------------------------------------------------------
    # Process detected hands
    # --------------------------------------------------------

    if results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            # Identify Left / Right hand
            hand_label = handedness.classification[0].label


            # ------------------------------------------------
            # Extract 63 features
            # ------------------------------------------------

            features = extract_features(
                hand_landmarks
            )


            # ------------------------------------------------
            # Prepare ML input
            # ------------------------------------------------

            feature_names = [
                f"f{i}" for i in range(63)
            ]

            input_data = pd.DataFrame(
                [features],
                columns=feature_names
            )


            # ------------------------------------------------
            # ML prediction
            # ------------------------------------------------

            prediction = model.predict(
                input_data
            )[0]


            # =================================================
            # RIGHT HAND → SCREEN KEYBOARD
            # =================================================

            if hand_label == "Right":

                # ---------------------------------------------
                # Get index fingertip
                # ---------------------------------------------

                index_x = hand_landmarks.landmark[8].x
                index_y = hand_landmarks.landmark[8].y

                h, w, _ = frame.shape

                x = int(index_x * w)
                y = int(index_y * h)


                # ---------------------------------------------
                # Camera border
                # ---------------------------------------------

                frameR = 100


                # ---------------------------------------------
                # Map camera coordinates
                # to entire Windows screen
                # ---------------------------------------------

                screen_x = np.interp(
                    x,
                    (frameR, w - frameR),
                    (0, screen_w)
                )

                screen_y = np.interp(
                    y,
                    (frameR, h - frameR),
                    (0, screen_h)
                )


                # ---------------------------------------------
                # Smooth cursor
                # ---------------------------------------------

                clocX = right_plocX + (
                    screen_x - right_plocX
                ) / right_smoothing

                clocY = right_plocY + (
                    screen_y - right_plocY
                ) / right_smoothing


                # ---------------------------------------------
                # Move actual Windows cursor
                # ---------------------------------------------

                os_mouse.position = (
                    clocX,
                    clocY
                )


                # Save position
                right_plocX = clocX
                right_plocY = clocY


                # ---------------------------------------------
                # Highlight screen keyboard
                # ---------------------------------------------

                highlighted_screen_button = (
                    update_screen_keyboard_highlight(
                        clocX,
                        clocY
                    )
                )


                # ---------------------------------------------
                # PINCH → type selected key
                # ---------------------------------------------

                is_keyboard_pinching = (
                    prediction == "PINCH"
                )


                if (
                    is_keyboard_pinching
                    and
                    not keyboard_was_pinching
                ):

                    if highlighted_screen_button is not None:

                        key_to_press = (
                            highlighted_screen_button["key"]
                        )

                        keyboard.press(
                            key_to_press
                        )

                        keyboard.release(
                            key_to_press
                        )


                keyboard_was_pinching = (
                    is_keyboard_pinching
                )


                # ---------------------------------------------
                # FIST → Backspace
                # ---------------------------------------------

                is_fist = (
                    prediction == "FIST"
                )


                if (
                    is_fist
                    and
                    not keyboard_was_fisting
                ):

                    keyboard.press(
                        Key.backspace
                    )

                    keyboard.release(
                        Key.backspace
                    )


                keyboard_was_fisting = is_fist


            # =================================================
            # LEFT HAND → SYSTEM MOUSE
            # =================================================

            if hand_label == "Left":

                # ---------------------------------------------
                # Get index fingertip
                # ---------------------------------------------

                index_x = hand_landmarks.landmark[8].x
                index_y = hand_landmarks.landmark[8].y

                h, w, _ = frame.shape

                x = int(index_x * w)
                y = int(index_y * h)


                # ---------------------------------------------
                # Camera border
                # ---------------------------------------------

                frameR = 50


                # ---------------------------------------------
                # Map camera to screen
                # ---------------------------------------------

                screen_x = np.interp(
                    x,
                    (frameR, w - frameR),
                    (0, screen_w)
                )

                screen_y = np.interp(
                    y,
                    (frameR, h - frameR),
                    (0, screen_h)
                )


                # ---------------------------------------------
                # Ignore tiny movements
                # ---------------------------------------------

                if (
                    abs(screen_x - clocX)
                    > MOVEMENT_THRESHOLD
                    or
                    abs(screen_y - clocY)
                    > MOVEMENT_THRESHOLD
                ):

                    # Smooth movement
                    clocX = plocX + (
                        screen_x - plocX
                    ) / smoothing

                    clocY = plocY + (
                        screen_y - plocY
                    ) / smoothing


                    # Move actual cursor
                    os_mouse.position = (
                        clocX,
                        clocY
                    )


                    # Save position
                    plocX = clocX
                    plocY = clocY


                # ---------------------------------------------
                # PINCH → left click
                # ---------------------------------------------

                is_pinching_now = (
                    prediction == "PINCH"
                )


                if (
                    is_pinching_now
                    and
                    not mouse_was_pinching
                ):

                    os_mouse.click(
                        MouseButton.left
                    )


                mouse_was_pinching = (
                    is_pinching_now
                )


    # ========================================================
    # UPDATE SCREEN KEYBOARD
    # ========================================================

    root.update()


# ============================================================
# CLEANUP
# ============================================================

cap.release()

root.destroy()