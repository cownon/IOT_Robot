import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load model MLP đã train
model = joblib.load("gesture_mlp_model.pkl")

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1, 
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_landmarks(hand_landmarks):
    """Chuyển 21 landmarks thành vector 63 giá trị"""
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return coords


def predict_gesture(landmarks):
    """Dự đoán nhãn từ vector 63 features"""
    input_data = np.array(landmarks).reshape(1, -1)
    return model.predict(input_data)[0]


# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    gesture_name = "No hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Trích xuất 21 điểm
            landmarks = extract_landmarks(hand_landmarks)

            # Dự đoán
            gesture_name = predict_gesture(landmarks)

            # Hiển thị
            cv2.putText(frame, gesture_name, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Gesture Recognition - Realtime", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
