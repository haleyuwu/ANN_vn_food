import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ======== CONFIG ========
DATA_DIR = "data/train"   # chỉnh đường dẫn dataset của bạn
IMG_SIZE = 64
MODEL_PATH = "vietnamese_dishes_ann.h5"
LABELS_PATH = "labels.npy"   # lưu mảng classes_ của LabelEncoder
TEST_SIZE = 0.2
RANDOM_STATE = 42
EPOCHS = 30
BATCH_SIZE = 64
# ========================

def load_dataset(data_dir, img_size):
    X, y = [], []
    for label in sorted(os.listdir(data_dir)):
        label_path = os.path.join(data_dir, label)
        if not os.path.isdir(label_path):
            continue
        for img_file in os.listdir(label_path):
            img_path = os.path.join(label_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            img = img.astype("float32") / 255.0
            X.append(img)
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y

def build_ann(input_shape, num_classes):
    model = Sequential([
        Flatten(input_shape=input_shape),
        Dense(512, activation='relu'),
        Dropout(0.35),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print(f"Loading dataset from: {DATA_DIR}")
    X, y = load_dataset(DATA_DIR, IMG_SIZE)
    print("Total images:", len(X))
    print("Classes:", sorted(list(set(y))))

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)
    num_classes = y_cat.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_cat
    )

    model = build_ann((IMG_SIZE, IMG_SIZE, 3), num_classes)
    model.summary()

    ckpt = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    es = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[ckpt, es],
        verbose=1
    )

    # Save final model (best already saved via ckpt, but save again for certainty)
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # Save labels (classes order used in inference)
    np.save(LABELS_PATH, le.classes_)
    print(f"Saved label classes to {LABELS_PATH}")

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()
