import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split


def load_and_preprocess_images(data_path, img_size=(32, 32)):
    """
    Lädt Bilder aus dem Datensatz, konvertiert sie in einheitliche Größe,
    normalisiert sie und teilt sie in Trainings- und Testdaten.

    Args:
        data_path (str): Pfad zum GTSRB-Dataset (z. B. über kagglehub heruntergeladen)
        img_size (tuple): Zielgröße der Bilder (Standard 32x32)

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    images, labels = [], []

    # Der Trainingsordner liegt meistens unter "Train" oder ähnlichem
    train_dir = os.path.join(data_path, "Train")
    if not os.path.exists(train_dir):
        print("⚠️ Kein 'Train'-Ordner gefunden, verwende Root-Verzeichnis:", data_path)
        train_dir = data_path

    for class_folder in sorted(os.listdir(train_dir)):
        class_path = os.path.join(train_dir, class_folder)
        if not os.path.isdir(class_path):
            continue

        # Nur numerische Ordnernamen verwenden (0–42)
        if not class_folder.isdigit():
            print(f"⏭️ Überspringe Ordner: {class_folder}")
            continue

        label = int(class_folder)

        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            images.append(img)
            labels.append(label)

    X = np.array(images)
    y = np.array(labels)
    X = X / 255.0  # Normalisierung

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"✅ Bilder geladen: {len(X)} total, {len(X_train)} train, {len(X_test)} test, Klassen: {len(set(y))}")
    return X_train, X_test, y_train, y_test
