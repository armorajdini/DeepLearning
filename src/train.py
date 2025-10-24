def train_model(model, X_train, y_train, X_val, y_val, epochs=10, batch_size=32):
    """
    Trainiert das Modell mit den Trainingsdaten.

    Args:
        model: Das CNN-Modell
        X_train, y_train: Trainingsdaten
        X_val, y_val: Validierungsdaten
        epochs (int): Anzahl Trainingsdurchläufe
        batch_size (int): Batch-Größe

    Returns:
        History: Trainingsverlauf
    """
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val)
    )
    print("🏋️‍♂️ Training abgeschlossen.")
    return history
