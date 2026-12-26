import numpy as np
import cv2

ROI_SIZE = 300
THRESHOLD = 30


def open_camera():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return None

    return camera


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return blurred


def clean_mask(mask):
    """Nettoyer le masque avec ouverture et fermeture."""

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    # Supprimer les petits parasites
    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Combler les petits trous
    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel
    )

    return closing


def extract_hand(mask, min_area=1000):
    """Extraire le plus grand contour correspondant à la main."""

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None, None

    largest_contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(largest_contour)

    if area < min_area:
        return None, None, None

    bounding_box = cv2.boundingRect(largest_contour)

    # Créer une image noire
    hand_mask = np.zeros(mask.shape, dtype=np.uint8)

    # Dessiner uniquement la silhouette du plus grand contour
    cv2.drawContours(
        hand_mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    return largest_contour, bounding_box, hand_mask


def normalize_hand(mask, bounding_box, size=64):
    """Redimensionner et centrer la silhouette dans une image 64x64."""

    x, y, w, h = bounding_box

    # Extraire uniquement la main
    hand = mask[y:y+h, x:x+w]

    # Calculer le facteur de redimensionnement
    scale = min(size / w, size / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    # Redimensionner en conservant les proportions
    resized = cv2.resize(
        hand,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    # Creer une image noire de 64x64
    normalized = cv2.copyMakeBorder(
        resized,
        (size - new_h) // 2,
        size - new_h - (size - new_h) // 2,
        (size - new_w) // 2,
        size - new_w - (size - new_w) // 2,
        cv2.BORDER_CONSTANT,
        value=0
    )

    return normalized



def main():
    camera = open_camera()

    if camera is None:
        return

    background = None

    print("b : calibrer l'arriere-plan")
    print("q : quitter")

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

        cv2.imshow("Webcam", frame)
        cv2.imshow("ROI originale", roi)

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

            contour_image = roi.copy()

            if contour is not None:

                cv2.drawContours(
                    contour_image,
                    [contour],
                    -1,
                    (0, 255, 0),
                    2
                )

                x, y, w, h = bounding_box

                cv2.rectangle(
                    contour_image,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 0),
                    2
                )

                normalized = normalize_hand(hand_mask, bounding_box)

                cv2.imshow("Silhouette normalisee 64x64", normalized)

                cv2.putText(
                    contour_image,
                    "Main detectee",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:
                cv2.putText(
                    contour_image,
                    "Aucune main",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Difference", difference)
            cv2.imshow("Masque avant morphologie", binary_mask)
            cv2.imshow("Masque apres morphologie", cleaned_mask)
            cv2.imshow("Contour de la main", contour_image)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('b'):
            background = current_gray.copy()
            print("Arriere-plan calibre !")

        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
