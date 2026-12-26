
import cv2
import os
from preprocessing import (
    ROI_SIZE,
    open_camera,
    preprocess,
    clean_mask,
    extract_hand,
    normalize_hand
)

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

PARTICIPANT = "participant_05"
IMAGES_PER_GESTURE = 50
THRESHOLD = 30


def collect_data():
    camera = open_camera()

    if camera is None:
        return

    gesture_index = 0
    image_count = 0
    background = None

    print("Place ta main hors de la ROI.")
    print("Appuie sur B pour calibrer l'arriere-plan.")
    print("ESPACE : enregistrer une image")
    print("N : passer au geste suivant")
    print("Q : quitter")

    while True:
        ret, frame = camera.read()

        if not ret:
            print("Erreur de lecture webcam.")
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]
        x1 = (width - ROI_SIZE) // 2
        y1 = (height - ROI_SIZE) // 2
        x2 = x1 + ROI_SIZE
        y2 = y1 + ROI_SIZE

        roi = frame[y1:y2, x1:x2]
        current_gray = preprocess(roi)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        gesture = GESTURES[gesture_index]

        cv2.putText(
            frame, f"Geste : {gesture}", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Images : {image_count}/{IMAGES_PER_GESTURE}",
            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 0), 2
        )

        cv2.imshow("Collecte des images", frame)
        cv2.imshow("ROI", roi)

        normalized = None

        if background is not None:
            difference = cv2.absdiff(current_gray, background)

            _, binary_mask = cv2.threshold(
                difference, THRESHOLD, 255, cv2.THRESH_BINARY
            )

            cleaned_mask = clean_mask(binary_mask)
            contour, bounding_box, hand_mask = extract_hand(cleaned_mask)

            contour_image = roi.copy()

            if contour is not None:
                normalized = normalize_hand(hand_mask, bounding_box)

                x, y, w, h = bounding_box
                cv2.rectangle(
                    contour_image, (x, y), (x + w, y + h),
                    (255, 0, 0), 2
                )

                cv2.putText(
                    contour_image, "Main detectee", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    contour_image, "Aucune main", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )

            cv2.imshow("Detection", contour_image)

            if normalized is not None:
                cv2.imshow("Image normalisee", normalized)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('b'):
            background = current_gray.copy()
            print("Arriere-plan calibre !")

        elif key == ord(' ') and background is not None:
            if normalized is not None:
                folder = os.path.join(
                    "dataset", PARTICIPANT, gesture
                )

                os.makedirs(folder, exist_ok=True)

               
                image_number = image_count + 1
            filename = f"{gesture}_{image_number:03d}.png"
            filepath = os.path.join(folder, filename)

            while os.path.exists(filepath):
                image_number += 1
                filename = f"{gesture}_{image_number:03d}.png"
                filepath = os.path.join(folder, filename)

                cv2.imwrite(filepath, normalized)

                image_count += 1
                print(f"Image enregistree : {filepath}")

                if image_count >= IMAGES_PER_GESTURE:
                    print(f"Geste {gesture} termine !")
            else:
                print("Aucune main detectee. Image non enregistree.")

        elif key == ord('n'):
            if image_count < IMAGES_PER_GESTURE:
                print("Attention : il manque des images pour ce geste.")
            else:
                if gesture_index < len(GESTURES) - 1:
                    gesture_index += 1
                    image_count = 0
                    print(f"Prochain geste : {GESTURES[gesture_index]}")
                else:
                    print("Collecte du participant terminee !")
                    break

        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    collect_data()
