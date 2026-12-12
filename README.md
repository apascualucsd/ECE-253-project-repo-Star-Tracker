# ECE 253 – Smartphone Astrophotography Image Processing

## Project Overview

This project implements four image-enhancement and noise-reduction methods for low-light smartphone astrophotography:

1. **Aitchison Denoising (Miller et al.)** – Multi-resolution denoising using Aitchison coefficients and covariance estimation.
2. **Selective Enhancement and Joint Bilateral Filtering (Zhang et al.)** – Dark-channel-guided selective enhancement followed by joint bilateral filtering.
3. **Adaptive Kernel Deblurring (Krishnan et al.)** - Sparsity measurement based kernel estimation that gradually increases in size ad the algorithms runs.  
4. **Prior Based Deblurring (Shan et al.)** - MAP probabilistic latent image and kernel estimation.

The project also includes a DAOStarFinder-based detection script to compare star candidates across the Original, Zhang, and Aitchison images.

## File Descriptions

### 1. Aitchison Denoising

| File | Description |
|---|---|
| `Aitchison_demo2.m` | Runs the Aitchison denoising algorithm on a single image. |
| `Aitchison_demo3.m` | Runs the Aitchison denoising algorithm on five images. |

### 2. Zhang Selective Enhancement and Joint Bilateral Filtering

| File | Description |
|---|---|
| `Bilateral_demo2.m` | Runs the modified Zhang enhancement and joint bilateral filtering algorithm on a single image. |
| `Bilateral_demo3.m` | Runs the modified Zhang enhancement and joint bilateral filtering algorithm on five images. |

### 3. Deblurring 

Instructions for running the deblurring algorithms is located in `Deblurring/Instructions.pdf`

`image_blurring.py` is used to generate synthetic blur.

### 4. Star Detection

| File | Description |
|---|---|
| `test_centroids_DAO.py` | Uses Photutils DAOStarFinder to detect star candidates across the Original, Zhang, and Aitchison image folders. |

### 5. Aitchison Helper Functions

These MATLAB functions support the multi-resolution Aitchison decomposition, denoising, and reconstruction process.

| File | Description |
|---|---|
| `horizontal_decomposition.m` | Performs horizontal Aitchison decomposition. |
| `vertical_decomposition.m` | Performs vertical Aitchison decomposition. |
| `diagonal_decomposition.m` | Performs diagonal Aitchison decomposition. |
| `three_orientation_reconstruction.m` | Reconstructs the image using the horizontal, vertical, and diagonal coefficients. |
| `fast_aitchison_denoise.m` | Performs fast Aitchison coefficient denoising using the observations, covariance estimates, and prior parameters. |

### 6. Low-light Condition dataset

| File | Description |
|---|---|
| `astro_dataset` | 46 images of the night sky taken with a smartphone. |

## Running the Project

### Aitchison Denoising
- Run `Aitchison_demo2.m` to process a single image.
- Run `Aitchison_demo3.m` to process five images.

### Zhang Enhancement
- Run `Bilateral_demo2.m` to process a single image.
- Run `Bilateral_demo3.m` to process five images.

### Deblurring

Instructions for running the deblurring algorithms is located in `Deblurring/Instructions.pdf`

### Star Detection
- Run `test_centroids_DAO.py` to compare detected star candidates across the Original, Zhang, and Aitchison image folders.
- Ensure the required Python packages, including OpenCV, NumPy, Matplotlib, Photutils, and scikit-image, are installed.

## Notes

- Update image paths in the MATLAB and Python scripts to match your local project directory.
- Update loops for different sets of images within dataset, currently set to process images 11-15
- The MATLAB helper functions must remain accessible in the MATLAB working directory or on the MATLAB search path.
- The Original, Zhang, and Aitchison image folders must contain the corresponding images expected by the DAO detection script.
- Use consistent image dimensions and detection parameters when comparing the three image-processing approaches.
