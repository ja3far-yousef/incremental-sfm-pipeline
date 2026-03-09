import numpy as np
import cv2
from matplotlib import pyplot as plt




def match_descriptors(desc1, desc2, type='orb', ratio=0.75):

    if desc1 is None or desc2 is None:
        return []


    flag = cv2.NORM_HAMMING if (type == 'orb') else cv2.NORM_L2
    bf = cv2.BFMatcher(
        flag,
        crossCheck=False
    )
    matches = bf.knnMatch(desc1, desc2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    return good_matches



def matches_to_points(keypoints1, keypoints2, good_matches):

    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])

    return pts1, pts2