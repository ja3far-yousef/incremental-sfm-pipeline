import numpy as np
import cv2


def estimate_relative_pose(pts1, pts2, K, ransac_threshold=1.0):

    if len(pts1) < 5:
        raise ValueError("Not enough correspondences.")

    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=ransac_threshold
    )

    if E is None:
        raise ValueError("Essential matrix estimation failed.")

    _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K)

    final_mask = (mask.ravel() > 0) & (pose_mask.ravel() > 0)

    return R, t, final_mask



def compose_pose(R_prev, t_prev, R_rel, t_rel):

    R_new = R_prev @ R_rel
    t_new = R_prev @ t_rel + t_prev
    
    return R_new, t_new

