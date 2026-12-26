
import os
import cv2
import numpy as np
from features import extract_pixels, extract_hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import joblib
from evaluate import evaluate_model
import matplotlib
matplotlib.use("Agg")

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03",
    "participant_04",
    "participant_05"
]


def load_dataset():
    X_pixels = []
    X_hog = []
    y = []
    participants = []

    for participant in PARTICIPANTS:
        for gesture in GESTURES:
            folder = os.path.join(
                "dataset", participant, gesture
            )

            if not os.path.exists(folder):
                print("Dossier introuvable :", folder)
                continue

            for filename in os.listdir(folder):
                if filename.lower().endswith(".png"):
                    path = os.path.join(folder, filename)

                    image = cv2.imread(
                        path, cv2.IMREAD_GRAYSCALE
                    )

                    if image is None:
                        continue

                    X_pixels.append(extract_pixels(image))
                    X_hog.append(extract_hog(image))
                    y.append(gesture)
                    participants.append(participant)

    return (
        np.array(X_pixels),
        np.array(X_hog),
        np.array(y),
        np.array(participants)
    )


if __name__ == "__main__":

    X_pixels, X_hog, y, participants = load_dataset()

    # Séparation des participants
    train_mask = np.isin(
    participants,
    [
        "participant_01",
        "participant_02",
        "participant_03",
        "participant_04"
    ]
    )

    test_mask = participants == "participant_05"

    X_pixels_train = X_pixels[train_mask]
    X_hog_train = X_hog[train_mask]
    y_train = y[train_mask]

    os.makedirs("models", exist_ok=True)

    # 1. Pixels + KNN
    print("\nEntrainement Pixels + KNN...")
    knn_pixels = KNeighborsClassifier(n_neighbors=5)
    knn_pixels.fit(X_pixels_train, y_train)
    joblib.dump(knn_pixels, "models/knn_pixels.pkl")

    # 2. Pixels + SVM
    print("\nEntrainement Pixels + SVM...")
    svm_pixels = SVC(kernel="rbf", C=10, gamma="scale")
    svm_pixels.fit(X_pixels_train, y_train)
    joblib.dump(svm_pixels, "models/svm_pixels.pkl")

    # 3. HOG + KNN
    print("\nEntrainement HOG + KNN...")
    knn_hog = KNeighborsClassifier(n_neighbors=5)
    knn_hog.fit(X_hog_train, y_train)
    joblib.dump(knn_hog, "models/knn_hog.pkl")

    # 4. HOG + SVM
    print("\nEntrainement HOG + SVM...")
    svm_hog = SVC(kernel="rbf", C=10, gamma="scale")
    svm_hog.fit(X_hog_train, y_train)
    joblib.dump(svm_hog, "models/svm_hog.pkl")

    print("\nLes quatre modeles ont ete entraines et sauvegardes !")

        # Preparation des donnees de test
    X_pixels_test = X_pixels[test_mask]
    X_hog_test = X_hog[test_mask]
    y_test = y[test_mask]

    print("\n========== EVALUATION DES MODELES ==========")

    # Chargement et evaluation des modeles
    models = [
        ("knn_pixels", "models/knn_pixels.pkl", X_pixels_test),
        ("svm_pixels", "models/svm_pixels.pkl", X_pixels_test),
        ("knn_hog", "models/knn_hog.pkl", X_hog_test),
        ("svm_hog", "models/svm_hog.pkl", X_hog_test)
    ]

    for model_name, model_path, X_test in models:
        model = joblib.load(model_path)

        evaluate_model(
            model,
            X_test,
            y_test,
            model_name
        )

        # Sauvegarde du meilleur modele
    final_model = joblib.load("models/svm_hog.pkl")

    joblib.dump(
        final_model,
        "models/final_model.pkl"
    )

    print("\nModele final sauvegarde : models/final_model.pkl")