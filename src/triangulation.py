import cv2
import numpy as np

def to_world(points_3d, R, t):
    return (R @ points_3d.T + t).T


def triangulate_point(P1, P2, x1, x2):
	x1 = x1.reshape(2,1)
	x2 = x2.reshape(2,1)

	X_h = cv2.triangulatePoints(P1, P2, x1, x2)
	X = (X_h[:3] / X_h[3]).flatten()
	return X


def triangulate_points(P1, P2, pts1, pts2):

    points_4d = cv2.triangulatePoints(
        P1, P2,
        pts1.T,
        pts2.T
    )

    points_3d = (points_4d[:3] / points_4d[3]).T
    return points_3d


def cheirality_filter(X, R1, t1, R2, t2):

    X_cam1 = R1 @ X + t1.flatten()
    X_cam2 = R2 @ X + t2.flatten()

    return X_cam1[2] > 0 and X_cam2[2] > 0


def triangulation_angle(X, C1, C2):
    v1 = X - C1.flatten()
    v2 = X - C2.flatten()

    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)

    cos_angle = np.clip(np.dot(v1, v2), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))

    return angle