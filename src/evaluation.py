import numpy as np


def project_point(X, R, t, K):
    """
    Projects a 3D point X (world) into a camera.
    """
    X_cam = R @ X + t.flatten()

    if X_cam[2] <= 0:
        return None  # behind camera

    x_proj = K @ X_cam
    x_proj = x_proj[:2] / x_proj[2]

    return x_proj


def reprojection_error(points_3d, camera_poses, observations, keypoints, K):

    total_error = 0.0
    total_squared = 0.0
    count = 0

    points_3d = np.asarray(points_3d)

    for (frame_id, kp_idx), point_id in observations.items():

        if frame_id not in camera_poses:
            continue

        R, t = camera_poses[frame_id]
        X = points_3d[point_id]

        x_proj = project_point(X, R, t, K)

        if x_proj is None:
            continue

        x_obs = np.array(keypoints[frame_id][kp_idx].pt)

        error = np.linalg.norm(x_proj - x_obs)

        total_error += error
        total_squared += error ** 2
        count += 1

    if count == 0:
        return 0.0, 0.0, 0

    mean_error = total_error / count
    rmse = np.sqrt(total_squared / count)

    return mean_error, rmse, count


def reconstruction_statistics(points_3d, camera_poses, observations):

    track_lengths = {}

    for (f, k), pid in observations.items():
        track_lengths.setdefault(pid, 0)
        track_lengths[pid] += 1

    lengths = list(track_lengths.values())
    points_3d = np.asarray(points_3d)

    stats = {
        "num_points": len(points_3d),
        "num_cameras": len(camera_poses),
        "min_coord": points_3d.min(axis=0),
        "max_coord": points_3d.max(axis=0),
        "mean_norm": np.mean(np.linalg.norm(points_3d, axis=1)),
        "Mean track length:": np.mean(lengths),
        "Median track length:": np.median(lengths)

    }

    return stats

