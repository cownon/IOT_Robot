import cv2
import mediapipe as mp
import os
import csv

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)
mp_draw = mp.solutions.drawing_utils

DATA_DIR = "dataset"
OUTPUT_CSV = "gesture_dataset.csv"

with open(OUTPUT_CSV, mode="w", newline="") as file:
    writer = csv.writer(file)
    
    # Write header (63 landmarks + label)
    header = [f"{i}_{axis}" for i in range(21) for axis in ["x","y","z"]] + ["label"]
    writer.writerow(header)

    for label_name in os.listdir(DATA_DIR):
        class_folder = os.path.join(DATA_DIR, label_name)

        if not os.path.isdir(class_folder):
            continue

        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            if not result.multi_hand_landmarks:
                continue

            lm = result.multi_hand_landmarks[0]
            row = []
            for p in lm.landmark:
                row.extend([p.x, p.y, p.z])

            row.append(label_name)
            writer.writerow(row)

print("Done! => gesture_dataset.csv")
