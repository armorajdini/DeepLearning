from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def build_cnn_model(input_shape, num_classes):
    """
    Erstellt ein einfaches Convolutional Neural Network (CNN)
    für die Klassifikation von Strassenschildern.

    Args:
        input_shape (tuple): Form der Eingabebilder (z. B. (32, 32, 3))
        num_classes (int): Anzahl der Klassen (z. B. 43 für GTSRB)

    Returns:
        keras.Model: Kompiliertes CNN-Modell
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("✅ CNN-Modell erstellt und kompiliert.")
    return model
