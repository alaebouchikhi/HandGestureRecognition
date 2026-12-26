
import cv2
import joblib
import time
from collections import deque, Counter

from preprocessing import (
    ROI_SIZE,
    open_camera,
    preprocess,
    clean_mask,
    extract_hand,
    normalize_hand
)

from features import extract_pixels, extract_hog


MODEL_PATH = "models/final_model.pkl"
FEATURE_TYPE = "hog"

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

THRESHOLD = 30


def predict_gesture(model, image):
    if FEATURE_TYPE == "pixels":
        features = extract_pixels(image)
    else:
        features = extract_hog(image)

    prediction = model.predict([features])
    return prediction[0]


def main():

    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("Modele introuvable.")
        print("Il faudra d'abord entrainer le modele.")
        return

    camera = open_camera()

    if camera is None:
        return

    background = None
    predictions = deque(maxlen=5)

    print("B : calibrer l'arriere-plan")
    print("Q : quitter")

    previous_time = time.time()

    while True:

        ret, frame = camera.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        x1 = (width - ROI_SIZE) // 2
        y1 = (height - ROI_SIZE) // 2
        x2 = x1 + ROI_SIZE
        y2 = y1 + ROI_SIZE

        roi = frame[y1:y2, x1:x2]

        current_gray = preprocess(roi)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        gesture_text = "Calibrer le fond avec B"

        if background is not None:

            difference = cv2.absdiff(
                current_gray,
                background
            )

            _, binary_mask = cv2.threshold(
                difference,
                THRESHOLD,
                255,
                cv2.THRESH_BINARY
            )

            cleaned_mask = clean_mask(binary_mask)

            contour, bounding_box, hand_mask = extract_hand(cleaned_mask)
            if contour is not None:

                normalized = normalize_hand(hand_mask, bounding_box)

                prediction = predict_gesture(
                    model,
                    normalized
                )

                predictions.append(prediction)

                counts = Counter(predictions)
                most_common, number = counts.most_common(1)[0]

                if len(predictions) == 5 and number >= 3:
                    gesture_text = most_common
                else:
                    gesture_text = "Stabilisation..."

                cv2.imshow("Masque", cleaned_mask)
                cv2.imshow("Main normalisee", normalized)

            else:

                predictions.clear()
                gesture_text = "Aucune main"

        current_time = time.time()
        fps = 1 / max(current_time - previous_time, 0.001)
        previous_time = current_time

        cv2.putText(
            frame,
            f"Geste : {gesture_text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS : {fps:.1f}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("Reconnaissance des gestes", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('b'):
            background = current_gray.copy()
            predictions.clear()
            print("Arriere-plan calibre !")

        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
