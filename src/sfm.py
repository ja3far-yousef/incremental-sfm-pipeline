import numpy as np

from .features import extract_features
from .matching import match_descriptors, matches_to_points
from .pose import estimate_relative_pose
from .pnp import solve_pnp
from .triangulation import triangulate_point, cheirality_filter, triangulation_angle
from .bundle_adjustment import sliding_window_ba


def incremental_sfm(images, K, step: int = 1, type='sift'):

    camera_poses = {}
    all_keypoints = {}
    all_descriptors = {}

    points_3d = []
    observations = {}


    kp1, desc1 = extract_features(images[0], type)
    kp2, desc2 = extract_features(images[step], type)

    all_keypoints[0] = kp1
    all_descriptors[0] = desc1
    all_keypoints[step] = kp2
    all_descriptors[step] = desc2

    matches = match_descriptors(desc1, desc2, type)
    pts1, pts2 = matches_to_points(kp1, kp2, matches)

    R, t, inlier_mask = estimate_relative_pose(pts1, pts2, K)

    camera_poses[0] = (np.eye(3), np.zeros((3, 1)))
    camera_poses[step] = (R, t)

    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = K @ np.hstack((R, t))

    # Triangulate initial points
    for i, m in enumerate(matches):

        if not inlier_mask[i]:
            continue

        x1 = np.array(pts1[i])
        x2 = np.array(pts2[i])

        X = triangulate_point(P1, P2, x1, x2)

        # Depth sanity
        if np.linalg.norm(X) > 50:
            continue

        # Cheirality
        if not cheirality_filter(X, camera_poses[0][0], camera_poses[0][1], R, t):
            continue

        point_id = len(points_3d)
        points_3d.append(X)

        observations[(0, m.queryIdx)] = point_id
        observations[(step, m.trainIdx)] = point_id



    frame_id = step * 2

    while frame_id < len(images):

        kp_new, desc_new = extract_features(images[frame_id], type)

        last_frame = max(camera_poses.keys())

        kp_prev = all_keypoints[last_frame]
        desc_prev = all_descriptors[last_frame]
        R1, t1 = camera_poses[last_frame][0], camera_poses[last_frame][1]

        matches = match_descriptors(desc_prev, desc_new, type)

        pts3d = []
        pts2d = []

        for m in matches:
            if (last_frame, m.queryIdx) in observations:
                point_id = observations[(last_frame, m.queryIdx)]
                pts3d.append(points_3d[point_id])
                pts2d.append(kp_new[m.trainIdx].pt)

        if len(pts3d) < 6:
            print(f"Skipping frame {frame_id} — not enough PnP points")
            frame_id += 1
            continue

        pts3d = np.array(pts3d)
        pts2d = np.array(pts2d)

        R2, t2, inliers = solve_pnp(pts3d, pts2d, K)

        if R2 is None:
            print(f"PnP failed for frame {frame_id}")
            frame_id += 1
            continue


        P_prev = K @ np.hstack(camera_poses[last_frame])
        P_new = K @ np.hstack((R2, t2))

        # Baseline check
        C_prev = -R1.T @ t1
        C_new = -R2.T @ t2
        baseline = np.linalg.norm(C_prev - C_new)

        if baseline < 0.001:
            print(f"Baseline too small — skipping triangulation for frame {frame_id}")
            frame_id += 1
            continue

        # Triangulate new points
        for m in matches:

            if (last_frame, m.queryIdx) in observations:
                continue

            x1 = np.array(kp_prev[m.queryIdx].pt)
            x2 = np.array(kp_new[m.trainIdx].pt)

            X = triangulate_point(P_prev, P_new, x1, x2)

            # Depth sanity
            if np.linalg.norm(X) > 50:
                continue

            # Cheirality
            if not cheirality_filter(X, R1, t1, R2, t2):
                continue

            point_id = len(points_3d)
            points_3d.append(X)

            observations[(last_frame, m.queryIdx)] = point_id
            observations[(frame_id, m.trainIdx)] = point_id

        print(f"Registered frame {frame_id}")

        camera_poses[frame_id] = (R2, t2)
        all_keypoints[frame_id] = kp_new
        all_descriptors[frame_id] = desc_new

        # Sliding window BA
        if len(camera_poses) % 5 == 0:
            sliding_window_ba(
                camera_poses,
                points_3d,
                observations,
                all_keypoints,
                K,
                window_size=5
            )

        frame_id += step

    return points_3d, camera_poses, observations, all_keypoints


