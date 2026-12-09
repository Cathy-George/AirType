import cv2
import mediapipe as mp
import csv
import os
import time

# -----------------------------
# MediaPipe setup
# -----------------------------

mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils

hands = mpHands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

# -----------------------------
# Camera
# -----------------------------

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

if not cap.isOpened():
    print("Could not open camera")
    exit()


# -----------------------------
# Feature extraction
# -----------------------------

def extract_features(hand_landmarks):

    landmarks = []

    # Wrist = landmark 0
    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y
    base_z = hand_landmarks.landmark[0].z

    # 21 landmarks × 3 coordinates = 63 features
    for landmark in hand_landmarks.landmark:

        landmarks.append(landmark.x - base_x)
        landmarks.append(landmark.y - base_y)
        landmarks.append(landmark.z - base_z)

    return landmarks


# -----------------------------
# Dataset
# -----------------------------

DATA_FILE = "gesture_data.csv"

GESTURES = {
    "1": "OPEN",
    "2": "FIST",
    "3": "PINCH",
    "4": "ONE_FINGER"
}


# Create CSV if it doesn't exist
file_exists = os.path.exists(DATA_FILE)

if not file_exists:

    with open(DATA_FILE, "w", newline="") as file:

        writer = csv.writer(file)

        header = [f"f{i}" for i in range(63)]

        # Gesture label
        header.append("label")

        # Hand type is stored for analysis,
        # but will NOT be used as an ML feature.
        header.append("hand")

        writer.writerow(header)


# -----------------------------
# Collection control
# -----------------------------

current_label = None
collecting = False

last_save_time = 0

SAVE_INTERVAL = 0.1

sample_count = 0


# -----------------------------
# Main loop
# -----------------------------

while True:

    success, frame = cap.read()

    if not success:

        print("Could not read camera frame")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # OpenCV BGR → MediaPipe RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hand
    results = hands.process(rgb)


    # -----------------------------
    # Hand detected
    # -----------------------------

    if results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            # Identify hand
            hand_label = handedness.classification[0].label

            # Draw landmarks
            mpDraw.draw_landmarks(
                frame,
                hand_landmarks,
                mpHands.HAND_CONNECTIONS
            )

            # Extract 63 ML features
            features = extract_features(hand_landmarks)


            # -----------------------------
            # Save sample
            # -----------------------------

            current_time = time.time()

            if collecting and current_label is not None:

                if current_time - last_save_time >= SAVE_INTERVAL:

                    with open(DATA_FILE, "a", newline="") as file:

                        writer = csv.writer(file)

                        writer.writerow(
                            features
                            + [current_label]
                            + [hand_label]
                        )

                    last_save_time = current_time

                    sample_count += 1

                    print(
                        "Saved:",
                        current_label,
                        "| Hand:",
                        hand_label,
                        "| Sample:",
                        sample_count
                    )


            # -----------------------------
            # Display hand information
            # -----------------------------

            cv2.putText(
                frame,
                f"Hand: {hand_label}",
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )


    # -----------------------------
    # Display collection status
    # -----------------------------

    status = (
        current_label
        if collecting and current_label
        else "PAUSED"
    )

    cv2.putText(
        frame,
        f"Collecting: {status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if collecting else (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Samples: {sample_count}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "1:OPEN  2:FIST  3:PINCH  4: ONE_FINGER",
        (20, frame.shape[0] - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "0:PAUSE  Q:QUIT",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


    # Show camera
    cv2.imshow("Data Collection", frame)


    # -----------------------------
    # Keyboard controls
    # -----------------------------

    key = cv2.waitKey(1) & 0xFF


    # Start collecting gesture
    if chr(key) in GESTURES:

        current_label = GESTURES[chr(key)]

        collecting = True

        print()
        print("==============================")
        print("Collecting:", current_label)
        print("Perform the gesture with the")
        print("hand shown on the screen.")
        print("==============================")
        print()


    # Pause
    if key == ord("0"):

        collecting = False

        print("Collection paused")


    # Quit
    if key == ord("q"):

        break


# -----------------------------
# Cleanup
# -----------------------------

cap.release()
cv2.destroyAllWindows()