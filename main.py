import argparse
import os
import numpy as np

# Core
from src.sfm import incremental_sfm
from src.bundle_adjustment import sliding_window_ba

# Evaluation
from src.evaluation import reprojection_error, reconstruction_statistics

# Dense
from src.dense import dense_reconstruction

# Utils
from src.utils.image_utils import load_images
from src.utils.io_utils import *
from src.utils.visualization import *

# Calibration
from src.calibration import run_calibration


# ---------------------------------------------------------
# Pipeline
# ---------------------------------------------------------

def run_pipeline(data_path,
                 K,
                 distCoeffs,
                 run_ba=True,
                 run_dense=False,
                 sparse_file=None,
                 visualize=True,
                 step=1):

    print("Loading images...")
    images = load_images(data_path)

    #K = np.array([
    #    [600, 0., 400.],
    #    [0., 600, 225.],  #computed manually from EXIF
    #    [0., 0., 1.]
    #    ]).astype(np.float64)


    print("========== INCREMENTAL SFM ==========")
    if(sparse_file is None):
        points_3d, camera_poses, observations, keypoints = incremental_sfm(images, K, step) 

    else:
        points_3d, camera_poses, observations, keypoints = load_reconstruction(sparse_file)


    mean_err, rmse, n = reprojection_error(
        points_3d,
        camera_poses,
        observations,
        keypoints,
        K
    )

    print(f"Initial mean reprojection error: {mean_err:.4f}px | RMSE: {rmse:.4f}px")

    # -----------------------------------------------------
    # Bundle Adjustment
    # -----------------------------------------------------

    if run_ba:
        print("========== BUNDLE ADJUSTMENT ==========")

        camera_poses, points_3d = sliding_window_ba(
            camera_poses,
            points_3d,
            observations,
            keypoints,
            K,
            'global',
            len(camera_poses)
        )

        mean_err, rmse, n = reprojection_error(
            points_3d,
            camera_poses,
            observations,
            keypoints,
            K
        )

        print(f"After BA mean reprojection error: {mean_err:.4f}px | RMSE: {rmse:.4f}px")

    # -----------------------------------------------------
    # Stats
    # -----------------------------------------------------

    stats = reconstruction_statistics(points_3d, camera_poses, observations)

    print("\nReconstruction statistics:")
    for k, v in stats.items():
        print(f"{k}: {v}")

    # -----------------------------------------------------
    # Save sparse reconstruction
    # -----------------------------------------------------

    os.makedirs("results", exist_ok=True)

    save_reconstruction(
        "results/pointcloud/sparse_reconstruction.npz",
        camera_poses,
        points_3d,
        observations,
        keypoints
    )

    # -----------------------------------------------------
    # Dense
    # -----------------------------------------------------

    if run_dense:
        print("========== DENSE RECONSTRUCTION ==========")

        dense_cloud = dense_reconstruction(
            images,
            camera_poses,
            K,
            distCoeffs
        )

        if dense_cloud is not None:
            np.save("results/pointcloud/dense_cloud.npy", dense_cloud)

    # -----------------------------------------------------
    # Visualization
    # -----------------------------------------------------

    if visualize:
        #plot_map(points_3d, camera_poses)
        visualize_reconstruction(points_3d, camera_poses)
        if(run_dense):
            surface_reconstruction(dense_cloud)

    print("Pipeline completed successfully.")


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(description="Full SfM Pipeline")

    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset folder"
    )

    parser.add_argument(
        "--intrinsics",
        type=str,
        default=None,
        help="Path to intrinsics .npz file"
    )

    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run camera calibration using calibration images"
    )

    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Frame sampling step (default=1)"
    )

    parser.add_argument("--no_ba", action="store_true")
    parser.add_argument(
        "--sparse",
        required=False,
        help="Path to dataset folder"
    )
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--no_vis", action="store_true")

    args = parser.parse_args()

    # -----------------------------------------------------
    # Intrinsics handling
    # -----------------------------------------------------

    if args.intrinsics:
        print("Loading intrinsics...")
        data = np.load(args.intrinsics)
        K = data["intrinsics"]
        distCoeffs = data["distCoeffs"]

    elif args.calibrate:
        print("Calibrating camera...")
        K, distCoeffs, image_size = run_calibration(args.data, './results/calibration/camera_calibration.npz')


    else:
        raise ValueError(
            "You must provide --intrinsics or use --calibrate"
        )


    # -----------------------------------------------------

    print(f"Intrinsics: \n {K}")

    run_pipeline(
        data_path=args.data,
        K=K,
        distCoeffs=distCoeffs,
        run_ba=not args.no_ba,
        run_dense=args.dense,
        sparse_file=args.sparse,
        visualize=not args.no_vis,
        step=args.step
    )


if __name__ == "__main__":
    main()