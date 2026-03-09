import cv2
import numpy as np
import os


def solve_pnp(points_3d, points_2d, K):


    if len(points_3d) < 6:
        return None, None, None

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        points_3d.astype(np.float64),
        points_2d.astype(np.float64),
        K,
        None,
        reprojectionError=2.5,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success or inliers is None or len(inliers) < 6:
        return None, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3, 1)

    return R, t, inliers

