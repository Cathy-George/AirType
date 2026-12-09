import cv2
import mediapipe as mp
import numpy as np
import joblib

MODEL_FILE = "gesture_model.pkl"

model = joblib.load(MODEL_FILE)

print("ML model loaded successfully!")

mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils

hands = mpHands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)
def extract_features(hand_landmarks):
    landmarks = []

    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y
    base_z = hand_landmarks.landmark[0].z

    for landmark in hand_landmarks.landmark:
        landmarks.append(landmark.x - base_x)
        landmarks.append(landmark.y - base_y)
        landmarks.append(landmark.z - base_z)

    return landmarks

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    exit()

while True:
    success, frame = cap.read()

    if not success:
        print("Could not read camera frame")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    prediction = "NO HAND"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mpDraw.draw_landmarks(
                frame,
                hand_landmarks,
                mpHands.HAND_CONNECTIONS
            )

            features = extract_features(hand_landmarks)

            prediction = model.predict([features])[0]

            print("Prediction:", prediction)

    cv2.putText(
        frame,
        f"Gesture: {prediction}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("ML Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()    