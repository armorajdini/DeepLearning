import kagglehub
import os
import shutil


def download_gtsrb_dataset(local_data_dir="data"):
    """
    Lädt das GTSRB-Dataset über KaggleHub herunter und kopiert es
    in den lokalen data/-Ordner des Projekts.

    Args:
        local_data_dir (str): Zielverzeichnis im Projekt (Standard: 'data/')

    Returns:
        str: Pfad zum lokalen Dataset
    """
    print("📦 Lade GTSRB-Dataset von KaggleHub herunter...")
    kaggle_path = kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
    print("✅ Download abgeschlossen!")

    os.makedirs(local_data_dir, exist_ok=True)
    local_dataset_path = os.path.join(local_data_dir, "GTSRB")

    # Nur kopieren, wenn noch nicht vorhanden
    if not os.path.exists(local_dataset_path):
        print("📁 Kopiere Daten nach:", local_dataset_path)
        shutil.copytree(kaggle_path, local_dataset_path)
    else:
        print("📁 Lokale Daten bereits vorhanden:", local_dataset_path)

    return local_dataset_path


if __name__ == "__main__":
    download_gtsrb_dataset()
