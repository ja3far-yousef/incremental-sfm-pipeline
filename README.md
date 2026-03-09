# Incremental Structure from Motion (SfM) Pipeline

---

## Description

A modular and extensible **Incremental Structure from Motion (SfM)** pipeline implemented in Python using OpenCV and SciPy.

This project reconstructs a sparse 3D scene from an image sequence and optionally performs dense reconstruction.

---

## Pipeline Overview

1. Camera calibration
2. Feature detection
3. Feature matching
4. Essential matrix estimation
5. Pose recovery
6. Initial triangulation
7. Incremental camera addition
8. PnP pose estimation
9. Triangulation of new points
10. Local bundle adjustment
11. Optional global bundle adjustment
12. Optional dense reconstruction
13. Optional Visualization

---

## Algorithms

1. **Feature Extraction**  
   ORB and SIFT,
   SIFT is used by default since runtime efficiency is not a primary constraint and it provides scale-invariant features.

2. **Feature Matching**  
   - Descriptors are matched between consecutive frames.
   - Matches are filtered using a descriptor similarity threshold of 75%.

3. **Relative Pose Estimation**  
   - Essential matrix estimation using RANSAC
   - Pose recovery (R, t)

4. **Triangulation**  
   - Linear triangulation  
   - Cheirality filtering to remove invalid 3D points

5. **Incremental Registration**  
   - Perspective-n-Point (PnP)

6. **Bundle Adjustment**  
   - Sliding window optimization with default window size 5-frames  
   - Robust Huber loss
   - sparse Jacobian using lil_matrix  
   - Gauge stabilization by fixing the first camera in each window
   - The nonlinear least-squares problem is solved using the Trust Region Reflective (TRF) algorithm.

---

## Technical Highlights
   - Incremental Structure-from-Motion pipeline
   - Sliding-window bundle adjustment for scalability
   - Sparse Jacobian construction for efficient optimization
   - Gauge fixing for numerical stability
   - Robust pose estimation with RANSAC
   - Poisson surface reconstruction for dense modeling

---

## Results

### Sparse Reconstruction

[Input images](./data/images/samples/tawela.jpg) --> [sparse reconstruction](./results/screenshots/tawela1.png), [sparse_screenshots](./results/screenshots/tawela2.png)

[Input images](./data/images/samples/statue.jpg) --> [sparse reconstruction](./results/screenshots/statue1.png), [sparse_screenshots](./results/screenshots/statue2.png), [sparse_screenshots](./results/screenshots/statue3.png)


### Dense Reconstruction

   - Dense reconstruction results will be added soon.

---

## Evaluation

| dataset | statue | tawela |
| -------- | ------- | ------- |
| number of images | 30 | 8 (captured 30 but step 4 because the baseline was too small for adjacent images) |
| reprojection error before/after | 2.38/2.22 | 0.79/0.79 |
| approximate runtime | ~1.25 hours (local BA: 1e4 iterations, global BA: 500 iterations) | less than 30 minutes |

---

## Limitations

   - sensitive to small baselines
   - performance depends on number of observed points for statue dataset the images has many details outside the statue leading to heavy BA
   - dense reconstruction requires more viewpoints like 360 degree around the object that we want to reconstruct

---

## Project Structure

```
   .
├── data/
│   ├── calibration/
│   ├── images/
│   │   ├── samples/
│
├── results/
│   ├── calibration/
│   ├── pointcloud/
│   ├── screenshots/
│
├── src/
│   ├── bundle_adjustment.py
│   ├── calibration.py
│   ├── dense.py
│   ├── evaluation.py
│   ├── features.py
│   ├── matching.py
│   ├── pnp.py
│   ├── pose.py
│   ├── sfm.py
│   ├── triangulation.py
│   └── utils/
│       ├── image_utils.py
│       ├── io_utils.py
│       └── visualization.py
│
├── main.py
└── README.md
```

---

## Future Improvements

   - nice to explore [paper Power Bundle Adjustment for Large-Scale 3D Reconstruction](https://openaccess.thecvf.com/content/CVPR2023/papers/Weber_Power_Bundle_Adjustment_for_Large-Scale_3D_Reconstruction_CVPR_2023_paper.pdf)
   - consider replacing RANSAC with MSAC for more robustness to outliers since scenes with high texture would show a lot of scattered points around the targeted object


---

## Usage

Basic sparse reconstruction:
```
python main.py --data data/images/etc --intrinsics results/calibration/your_camera_calibration.npz
```

Disable BA because sometimes it would be faster to use just local BA in my case it was sufficient:
```
python main.py --data data/images/etc --intrinsics results/calibration/your_camera_calibration.npz --no_ba
```

Enable dense reconstruction:
```
python main.py --data data/images/etc --intrinsics results/calibration/your_camera_calibration.npz --dense
```

If the baseline was too small you can jump over the images by step:
```
python main.py --data data/images/etc --intrinsics results/calibration/your_camera_calibration.npz --step 1
```

---

