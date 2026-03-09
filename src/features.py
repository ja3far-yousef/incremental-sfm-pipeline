import cv2
import numpy as np
import os
import matplotlib.pyplot as plt


def extract_features(img, type='orb', n_features=5000):
    if type == 'orb':
        detector = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=15)
    else:
        detector = cv2.SIFT_create(
            nfeatures=n_features,
            contrastThreshold=0.01,
            edgeThreshold=10
        )

    keypoints, descriptors = detector.detectAndCompute(img, None)

    return keypoints, descriptors

