from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def evaluate_model(model, X_test, y_test):
    """
    Bewertet das Modell auf den Testdaten und zeigt Metriken + Confusion Matrix.
    """
    print("🔍 Bewertung auf Testdaten...")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"✅ Test Accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(X_test), axis=1)
    print("\n📊 Klassifikationsbericht:\n", classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, cmap='Blues', fmt='g', annot=True)
    plt.title("Confusion Matrix")
    plt.xlabel("Vorhergesagt")
    plt.ylabel("Tatsächlich")
    plt.show()
