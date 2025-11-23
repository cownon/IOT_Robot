import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib

# ----------------------------------------------------
# 1. Đọc dataset từ CSV
# ----------------------------------------------------
df = pd.read_csv("gesture_dataset.csv")

# Giả sử CSV có dạng:
# x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label

X = df.drop("label", axis=1).values      # 63 feature (21 landmarks × 3)
y = df["label"].values

# ----------------------------------------------------
# 2. Chia dữ liệu train/test
# ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
)

# ----------------------------------------------------
# 3. Tạo mô hình MLP
# ----------------------------------------------------
model = MLPClassifier(
    hidden_layer_sizes=(128, 64),   # 2 tầng, 128 → 64 neuron
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

# ----------------------------------------------------
# 4. Train mô hình
# ----------------------------------------------------
print("Đang huấn luyện mô hình MLP...")
model.fit(X_train, y_train)

# ----------------------------------------------------
# 5. Đánh giá
# ----------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {acc * 100:.2f}%")

# ----------------------------------------------------
# 6. Lưu mô hình
# ----------------------------------------------------
joblib.dump(model, "gesture_mlp_model.pkl")
print("Mô hình đã được lưu thành 'gesture_mlp_model.pkl'")
