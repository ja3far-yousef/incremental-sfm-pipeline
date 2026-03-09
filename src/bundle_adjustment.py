import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def sliding_ba_residuals(params,
                         n_cams,
                         n_points,
                         cam_indices,
                         point_indices,
                         points_2d,
                         K):

    camera_params = params[:n_cams * 6].reshape((n_cams, 6))
    points_3d = params[n_cams * 6:].reshape((n_points, 3))

    residuals = []

    for i in range(points_2d.shape[0]):

        cam_id = cam_indices[i]
        pt_id = point_indices[i]

        rvec = camera_params[cam_id][:3]
        tvec = camera_params[cam_id][3:].reshape(3, 1)

        R, _ = cv2.Rodrigues(rvec)

        X = points_3d[pt_id]
        X_cam = R @ X + tvec.flatten()

        # Depth safety check
        if X_cam[2] <= 1e-6:
            residuals.extend([1000, 1000])
            continue

        x_proj = K @ X_cam
        x_proj = x_proj[:2] / x_proj[2]

        residuals.extend(x_proj - points_2d[i])

    return np.array(residuals)


def sliding_window_ba(camera_poses,
                      points_3d,
                      observations,
                      keypoints,
                      K,
                      type='local',
                      window_size=5,
                      ):

    frames = sorted(camera_poses.keys())
    window_frames = frames[-window_size:]

    if len(window_frames) < 2:
        return camera_poses, points_3d

    # -------------------------------------------------
    # Gauge stabilization: fix first camera in window
    # -------------------------------------------------

    fixed_frame = window_frames[0]
    opt_frames = window_frames[1:]

    cam_id_map = {fid: i for i, fid in enumerate(opt_frames)}

    cam_params = []
    point_map = {}
    points_list = []
    cam_indices = []
    point_indices = []
    points_2d = []

    # Collect camera parameters (excluding fixed frame)
    for fid in opt_frames:
        R, t = camera_poses[fid]
        rvec, _ = cv2.Rodrigues(R)
        cam_params.append(np.hstack((rvec.flatten(), t.flatten())))

    cam_params = np.array(cam_params)

    # Collect points observed in window
    for (fid, kp_idx), pid in observations.items():

        if fid not in window_frames:
            continue

        if pid not in point_map:
            point_map[pid] = len(points_list)
            points_list.append(points_3d[pid])

        if fid != fixed_frame:
            cam_indices.append(cam_id_map[fid])
            point_indices.append(point_map[pid])
            points_2d.append(keypoints[fid][kp_idx].pt)

    if len(points_list) == 0:
        return camera_poses, points_3d

    points_list = np.array(points_list)
    points_2d = np.array(points_2d)

    n_cams = len(cam_params)
    n_points = len(points_list)


    x0 = np.hstack((cam_params.ravel(), points_list.ravel()))

    # Build sparse Jacobian
    m = len(points_2d)
    A = lil_matrix((m * 2, n_cams * 6 + n_points * 3), dtype=int)

    i = np.arange(m)

    for s in range(6):
        A[2 * i, np.array(cam_indices) * 6 + s] = 1
        A[2 * i + 1, np.array(cam_indices) * 6 + s] = 1

    for s in range(3):
        A[2 * i, n_cams * 6 + np.array(point_indices) * 3 + s] = 1
        A[2 * i + 1, n_cams * 6 + np.array(point_indices) * 3 + s] = 1


    num_iterations = 10000
    if(type == 'global'):
        num_iterations = 500

    # Optimize
    result = least_squares(
        sliding_ba_residuals,
        x0,
        jac_sparsity=A,
        max_nfev=num_iterations,
        method='trf',
        loss='huber',
        f_scale=1.0,
        ftol=1e-7,
        verbose=0,
        workers=2,
        args=(n_cams,
              n_points,
              np.array(cam_indices),
              np.array(point_indices),
              points_2d,
              K)
    )

    opt = result.x
    cam_opt = opt[:n_cams * 6].reshape((n_cams, 6))
    pts_opt = opt[n_cams * 6:].reshape((n_points, 3))

    # -------------------------------------------------
    # Update camera poses (excluding fixed one)
    # -------------------------------------------------

    for fid in opt_frames:
        i = cam_id_map[fid]
        rvec = cam_opt[i][:3]
        tvec = cam_opt[i][3:].reshape(3, 1)
        R, _ = cv2.Rodrigues(rvec)
        camera_poses[fid] = (R, tvec)

    # Update 3D points
    for pid, idx in point_map.items():
        points_3d[pid] = pts_opt[idx]

    return camera_poses, points_3d