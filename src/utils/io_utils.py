import numpy as np
import cv2


def save_reconstruction(
    filename,
    camera_poses,
    points_3d,
    observations,
    all_keypoints
):

    frame_ids = sorted(camera_poses.keys())

    Rs = []
    ts = []

    for fid in frame_ids:
        R, t = camera_poses[fid]
        Rs.append(R)
        ts.append(t)

    Rs = np.array(Rs)
    ts = np.array(ts)

    # Convert keypoints to simple arrays
    keypoints_array = {}
    for fid, kps in all_keypoints.items():
        keypoints_array[fid] = np.array([(kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id) for kp in kps])

    # Convert observations dict to arrays
    obs_array = []
    for (fid, kp_idx), pid in observations.items():
        obs_array.append([fid, kp_idx, pid])
    obs_array = np.array(obs_array)

    np.savez(
        filename,
        frame_ids=frame_ids,
        Rs=Rs,
        ts=ts,
        points_3d=points_3d,
        observations=obs_array,
        keypoints=keypoints_array,
    )


def load_reconstruction(filename):

    data = np.load(filename, allow_pickle=True)

    frame_ids = data["frame_ids"]
    Rs = data["Rs"]
    ts = data["ts"]
    points_3d = data["points_3d"]
    obs_array = data["observations"]
    keypoints_array = data["keypoints"].item()



    all_keypoints = {}
    for fid in keypoints_array.keys():
        kps = []
        for kp in keypoints_array[fid]:
            kps.append(cv2.KeyPoint(kp[0], kp[1], kp[2], kp[3], kp[4], int(kp[5]), int(kp[6])))

        all_keypoints[fid] = np.array(kps)


    camera_poses = {}
    for i, fid in enumerate(frame_ids):
        camera_poses[int(fid)] = (Rs[i], ts[i])

    observations = {}
    for fid, kp_idx, pid in obs_array:
        observations[(int(fid), int(kp_idx))] = int(pid)

    return points_3d, camera_poses, observations, all_keypoints


def export_to_ply(points_3d, filename="points.ply"):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)
    o3d.io.write_point_cloud(filename, pcd)

