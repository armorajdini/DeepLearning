from src.download_data import download_gtsrb_dataset
from src.preprocess_data import load_and_preprocess_images
from src.model import build_cnn_model
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import plot_training_history
import os

def main():
    """
    Hauptfunktion: Führt den gesamten Pipeline-Workflow aus.
    """
    # 1️⃣ Dataset herunterladen
    data_path = download_gtsrb_dataset()

    # 2️⃣ Daten laden und vorbereiten
    X_train, X_test, y_train, y_test = load_and_preprocess_images(data_path)

    # 3️⃣ Modell erstellen
    num_classes = len(set(y_train))
    model = build_cnn_model(input_shape=X_train.shape[1:], num_classes=num_classes)

    # 4️⃣ Modell trainieren
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32)

    # 5️⃣ Training visualisieren
    plot_training_history(history)

    # 6️⃣ Modell evaluieren
    evaluate_model(model, X_test, y_test)

    # 7️⃣ Modell speichern
    os.makedirs("models", exist_ok=True)
    model.save("models/traffic_sign_cnn.h5")
    print("💾 Modell gespeichert unter: models/traffic_sign_cnn.h5")

if __name__ == "__main__":
    main()
