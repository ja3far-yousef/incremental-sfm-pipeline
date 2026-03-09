import cv2
import numpy as np
import os
from .utils.image_utils import *


def undistort_img(img, intrinsics, distCoeffs):

    h, w = img.shape
    newcameramtx, _ = cv2.getOptimalNewCameraMatrix(intrinsics, distCoeffs, (w, h), 0, (w, h))

    undistorted_image = cv2.undistort(img, intrinsics, distCoeffs, None, newcameramtx)
    
    return undistorted_image



def run_calibration(calibration_folder, output_path=None):


    images = load_images(calibration_folder)

    if len(images) == 0:
        raise ValueError("No calibration images found.")

    pattern_size = (7, 7)


    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) 

    objp = np.zeros((7 * 7,3), np.float32) # Z value since it's a plan it's Zero
    objp[:,:2] = np.mgrid[0:7, 0:7].T.reshape(-1,2)

    objpoints = []
    imgpoints = []


    for idx, img in enumerate(images):

        gray = resize_image(img)  # already grayscale
        
        found, corners = cv2.findChessboardCorners(
            img,
            pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH +
                  cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if not found:
            continue

        corners = cv2.cornerSubPix(
            img,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        objpoints.append(objp)
        imgpoints.append(corners)

    if len(objpoints) < 3:
        raise ValueError("Not enough valid calibration images.")

    image_size = images[0].shape[::-1]

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )

    # Compute reprojection error
    mean_error = 0
    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(
            objpoints[i],
            rvecs[i],
            tvecs[i],
            K,
            dist
        )
        error = cv2.norm(
            imgpoints[i],
            projected,
            cv2.NORM_L2
        ) / len(projected)
        mean_error += error

    mean_error /= len(objpoints)

    print(f"[Calibration] Reprojection error: {mean_error:.4f}")

    # Optional save
    if output_path is not None:
        output_path = make_absolute(output_path)

        np.savez(
            output_path,
            intrinsics=K,
            distCoeffs=dist,
            image_size=image_size
        )

        print(f"[Calibration] Saved to {output_path}")

    return K, dist, image_size


def load_intrinsics(path):

    data = np.load(path)
    K = data["intrinsics"]
    dist = data["distCoeffs"]
    image_size = tuple(data["image_size"])
    return K, dist, image_size
