import cv2
import numpy as np


def dense_reconstruction(images,
                         camera_poses,
                         K,
                         distCoeffs):

    all_points_world = []

    frame_ids = sorted(camera_poses.keys())

    for i in range(len(frame_ids) - 1):

        f1 = frame_ids[i]
        f2 = frame_ids[i + 1]

        R1, t1 = camera_poses[f1]
        R2, t2 = camera_poses[f2]

        img1 = images[f1]
        img2 = images[f2]

        # Baseline check
        C1 = -R1.T @ t1
        C2 = -R2.T @ t2
        baseline = np.linalg.norm(C1 - C2)

        if baseline < 0.001:
            print("baseline too small")
            continue

        # Rotation check
        R_rel = R2 @ R1.T
        angle = np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1))

        if angle > np.deg2rad(10):
            print("rotation too big")
            continue

        # Relative pose for stereoRectify
        R = R2 @ R1.T
        t = t2 - R @ t1

        h, w = img1.shape[:2]
        image_size = (w, h)

        R1_rect, R2_rect, P1, P2, Q, _, _ = cv2.stereoRectify(
            K, distCoeffs,
            K, distCoeffs,
            image_size,
            R, t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0
        )

        map1x, map1y = cv2.initUndistortRectifyMap(
            K, distCoeffs, R1_rect, P1, image_size, cv2.CV_32FC1
        )

        map2x, map2y = cv2.initUndistortRectifyMap(
            K, distCoeffs, R2_rect, P2, image_size, cv2.CV_32FC1
        )

        img1_rect = cv2.remap(img1, map1x, map1y, cv2.INTER_LINEAR)
        img2_rect = cv2.remap(img2, map2x, map2y, cv2.INTER_LINEAR)

        gray1 = img1_rect#cv2.cvtColor(img1_rect, cv2.COLOR_BGR2GRAY)
        gray2 = img2_rect#cv2.cvtColor(img2_rect, cv2.COLOR_BGR2GRAY)

        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,
            blockSize=7,
            P1=8 * 3 * 7**2,
            P2=32 * 3 * 7**2,
            uniquenessRatio=12,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        disparity = stereo.compute(gray1, gray2).astype(np.float32) / 16.0

        mask = disparity > 1
        points_3d = cv2.reprojectImageTo3D(disparity, Q)
        points_3d = points_3d[mask]

        if len(points_3d) == 0:
            continue

        # -------------------------------------------------
        # Transform from rectified cam1 → original cam1
        # -------------------------------------------------
        points_cam1 = (R1_rect.T @ points_3d.T).T

        # -------------------------------------------------
        # Transform cam1 → world
        # -------------------------------------------------
        points_world = (R1.T @ (points_cam1.T - t1)).T

        # Depth sanity
        Z = points_world[:, 2]
        condition1 = Z > np.percentile(Z, 0.1) #(Z > 0)
        condition2 = Z < np.percentile(Z, 95) #(Z < 150)
        valid = condition1 & condition2
        points_world = points_world[valid]

        all_points_world.append(points_world)

    if not all_points_world:
        return None

    return np.vstack(all_points_world)