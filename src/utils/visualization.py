import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d


# ---------------------------------------------------------
# Basic 3D scatter (Matplotlib)
# ---------------------------------------------------------

def plot_map(points_3d, camera_poses):

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    points_3d = np.asarray(points_3d)

    ax.scatter(
        points_3d[:, 0],
        points_3d[:, 1],
        points_3d[:, 2],
        s=1
    )

    for R, t in camera_poses.values():
        C = -R.T @ t
        ax.scatter(C[0], C[1], C[2], c='r', s=20)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])

    plt.show()


# ---------------------------------------------------------
# Open3D sparse reconstruction viewer
# ---------------------------------------------------------

def visualize_reconstruction(points_3d, camera_poses):

    points_3d = np.asarray(points_3d)

    # points_3d = points_3d[points_3d[:, 2] < 2.7]
    # points_3d = points_3d[points_3d[:, 2] > -0.5]
    # mask = (points_3d[:, 0] < 0.) & (points_3d[:, 0] > -1)
    # points_3d = points_3d[mask]


    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)
    pcd.paint_uniform_color([0.8, 0.8, 0.8])

    # Camera centers
    camera_centers = []
    for R, t in camera_poses.values():
        C = -R.T @ t
        camera_centers.append(C.flatten())

    camera_centers = np.array(camera_centers)

    cam_pcd = o3d.geometry.PointCloud()
    cam_pcd.points = o3d.utility.Vector3dVector(camera_centers)
    cam_pcd.paint_uniform_color([1, 0, 0])

    o3d.visualization.draw_geometries([pcd, cam_pcd])


# ---------------------------------------------------------
# Dense cloud viewer (cleaned + filtered)
# ---------------------------------------------------------

def visualize_dense(points,
                    voxel_size=0.02,
                    remove_outliers=True):

    points = np.asarray(points)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if voxel_size is not None:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    if remove_outliers:

        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=2.0,
        )

    o3d.visualization.draw_geometries([pcd])


# ---------------------------------------------------------
# Surface reconstruction (Poisson)
# ---------------------------------------------------------

def surface_reconstruction(points_3d,
                           normal_radius=0.1,
                           poisson_depth=9):

    points_3d = np.asarray(points_3d)
    print(points_3d.shape)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)

    # Estimate normals
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=30
        )
    )

    pcd.orient_normals_consistent_tangent_plane(k=30)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=poisson_depth
    )

    # Crop to original bounding box
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)

    o3d.visualization.draw_geometries([mesh])

    return mesh