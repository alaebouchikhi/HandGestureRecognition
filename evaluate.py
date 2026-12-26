
import os
import time
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluer un modele de classification.
    """

    start_time = time.perf_counter()

    y_pred = model.predict(X_test)

    end_time = time.perf_counter()

    total_time = end_time - start_time
    mean_time = total_time / len(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        labels=GESTURES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        labels=GESTURES,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        labels=GESTURES,
        average="macro",
        zero_division=0
    )

    print("\nEvaluation :", model_name)
    print("Accuracy :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("Temps total :", round(total_time, 4), "secondes")
    print("Temps moyen par image :", round(mean_time * 1000, 4), "ms")

    cm = confusion_matrix(
        y_test, y_pred,
        labels=GESTURES
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=GESTURES
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(f"Matrice de confusion - {model_name}")
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    plt.savefig(
        f"results/confusion_matrix_{model_name}.png"
    )

    

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "inference_time_ms": mean_time * 1000
    }
