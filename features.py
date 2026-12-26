
import cv2
import numpy as np
from skimage.feature import hog


def extract_pixels(image):
    """
    Transformer une image 64x64 en vecteur de 4096 valeurs.
    """
    image = cv2.resize(image, (64, 64))
    features = image.flatten() / 255.0
    return features


def extract_hog(image):
    """
    Extraire les caracteristiques HOG d'une image 64x64.
    """
    image = cv2.resize(image, (64, 64))

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


if __name__ == "__main__":
    image = cv2.imread(
        "dataset/participant_01/fist/fist_001.png",
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        print("Erreur : image introuvable.")
    else:
        pixels = extract_pixels(image)
        hog_features = extract_hog(image)

        print("Dimensions de l'image :", image.shape)
        print("Nombre de caracteristiques Pixels :", len(pixels))
        print("Nombre de caracteristiques HOG :", len(hog_features))
