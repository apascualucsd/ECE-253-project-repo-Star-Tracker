
import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt

from photutils.detection import DAOStarFinder
from skimage.metrics import structural_similarity as compare_ssim


# ============================================================
# 1. CONFIGURATION
# ============================================================

base_folder = r"C:\Users\cryba\MATLAB Drive\ECE_253_Project"

image_versions = [
    (
        "Original",
        os.path.join(base_folder, "Aitchison_PNG_Results3"),
        "_original.png",
        ["original"]
    ),
    (
        "Zhang",
        os.path.join(base_folder, "Zhang_PNG_Results3"),
        "_enhanced.png",
        ["enhanced", "zhang"]
    ),
    (
        "Aitchison",
        os.path.join(base_folder, "Aitchison_PNG_Results3"),
        "_denoised.png",
        ["denoised", "aitchison"]
    )
]

image_numbers = range(11, 16)

output_folder = os.path.join(
    base_folder,
    "Centroid_Diagnostics_Nights3_DAO"
)

os.makedirs(output_folder, exist_ok=True)

print("Output folder:", output_folder)
print("Folder exists:", os.path.isdir(output_folder))


# ============================================================
# 2. DAO STAR FINDER PARAMETERS
# ============================================================

threshold = 15.0
fwhm = 5.0

ratio = 1.0
theta = 0.0
sigma_radius = 1.5

sharplo = 0.05
sharphi = 1.5

roundlo = -1.0
roundhi = 1.0

exclude_border = False
peakmax = None
brightest = None


# ============================================================
# 3. CREATE DAO STAR FINDER
# ============================================================

def create_dao_finder():

    return DAOStarFinder(
        threshold=threshold,
        fwhm=fwhm,
        ratio=ratio,
        theta=theta,
        sigma_radius=sigma_radius,
        sharplo=sharplo,
        sharphi=sharphi,
        roundlo=roundlo,
        roundhi=roundhi,
        exclude_border=exclude_border,
        peakmax=peakmax,
        brightest=brightest
    )


# ============================================================
# 4. IMAGE QUALITY METRICS
# ============================================================

def mse(img1, img2):

    difference = (
        img1.astype(np.float64) -
        img2.astype(np.float64)
    )

    return np.mean(difference ** 2)


def normalized_mse(img1, img2):

    return mse(img1, img2) / (255.0 ** 2)


def compare_images(img1, img2, name1, name2):

    print(f"\nComparing {name1} and {name2}")

    mse_value = mse(img1, img2)

    nmse_value = normalized_mse(img1, img2)

    psnr_value = cv2.PSNR(img1, img2)

    img1_grey = cv2.cvtColor(
        img1,
        cv2.COLOR_BGR2GRAY
    )

    img2_grey = cv2.cvtColor(
        img2,
        cv2.COLOR_BGR2GRAY
    )

    ssim_value, _ = compare_ssim(
        img1_grey,
        img2_grey,
        full=True,
        data_range=255
    )

    print(f"MSE (8-bit):        {mse_value:.6f}")
    print(f"Normalized MSE:     {nmse_value:.8f}")
    print(f"PSNR:               {psnr_value:.4f} dB")
    print(f"SSIM:               {ssim_value:.6f}")

    return {
        "MSE": mse_value,
        "NMSE": nmse_value,
        "PSNR": psnr_value,
        "SSIM": ssim_value
    }


# ============================================================
# 5. FIND IMAGE FILE
# ============================================================

def find_image(folder, image_number, expected_suffix, keywords):

    expected_name = f"night{image_number}{expected_suffix}"

    expected_path = os.path.join(
        folder,
        expected_name
    )

    if os.path.isfile(expected_path):
        return expected_path

    if not os.path.isdir(folder):

        print("Folder does not exist:", folder)
        return None

    candidates = [
        filename
        for filename in os.listdir(folder)
        if filename.lower().startswith(
            f"night{image_number}"
        )
        and filename.lower().endswith(
            (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        )
    ]

    matching = [
        filename
        for filename in candidates
        if any(
            keyword in filename.lower()
            for keyword in keywords
        )
    ]

    if len(matching) == 1:

        print("Using:", matching[0])

        return os.path.join(
            folder,
            matching[0]
        )

    if len(candidates) == 1:

        print("Using alternative filename:", candidates[0])

        return os.path.join(
            folder,
            candidates[0]
        )

    print(f"Could not uniquely identify Night {image_number}.")
    print("Folder:", folder)
    print("Expected:", expected_name)
    print("Candidates:", candidates)

    return None


# ============================================================
# 6. LOAD IMAGES
# ============================================================

def load_images(image_number):

    images = {}

    for method, folder, suffix, keywords in image_versions:

        image_path = find_image(
            folder,
            image_number,
            suffix,
            keywords
        )

        if image_path is None:
            return None

        print(f"\nLoading {method}: {image_path}")

        img = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if img is None:

            print("Could not read:", image_path)
            return None

        images[method] = img

    return images


# ============================================================
# 7. MATCH IMAGE DIMENSIONS
# ============================================================

def match_image_dimensions(images):

    target_height, target_width = images["Original"].shape[:2]

    print("\nReference dimensions:")
    print(f"Original: {target_width} x {target_height}")

    for method in images:

        img = images[method]

        print(
            f"{method}: "
            f"{img.shape[1]} x {img.shape[0]}"
        )

        if img.shape[:2] != (target_height, target_width):

            print(f"Resizing {method} to Original dimensions.")

            images[method] = cv2.resize(
                img,
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR
            )

    return images


# ============================================================
# 8. SELECT ROI AND CREATE MASK
# ============================================================

def select_mask(image, image_number):

    display_image = image.copy()

    window_name = f"Select Star Patch - Night {image_number}"

    print("\n" + "=" * 60)
    print("SELECT ROI FOR NIGHT", image_number)
    print("=" * 60)

    print("Drag a rectangle around the region to analyze.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C or ESC to cancel.")

    height, width = image.shape[:2]

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window_name,
        min(width, 1200),
        min(height, 850)
    )

    roi = cv2.selectROI(
        window_name,
        display_image,
        showCrosshair=False,
        fromCenter=False
    )

    cv2.destroyWindow(window_name)

    x, y, roi_width, roi_height = roi

    if roi_width == 0 or roi_height == 0:

        print("No ROI selected.")
        return None, None

    # True = excluded
    # False = included

    mask = np.ones(
        image.shape[:2],
        dtype=bool
    )

    mask[
        y:y + roi_height,
        x:x + roi_width
    ] = False

    print(
        f"ROI: x={x}, y={y}, "
        f"width={roi_width}, height={roi_height}"
    )

    return mask, roi


# ============================================================
# 9. DETECT STARS
# ============================================================

def detect_stars(image, mask):

    dao = create_dao_finder()

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = gray.astype(np.float64)

    sources = dao(
        gray,
        mask=mask
    )

    annotated_image = image.copy()

    number_of_stars = 0
    star_positions = []

    if sources is None or len(sources) == 0:

        print("No detections found.")

    else:

        x_column = (
            "x_centroid"
            if "x_centroid" in sources.colnames
            else "xcentroid"
        )

        y_column = (
            "y_centroid"
            if "y_centroid" in sources.colnames
            else "ycentroid"
        )

        for source in sources:

            x_float = float(source[x_column])
            y_float = float(source[y_column])

            x_coord = int(round(x_float))
            y_coord = int(round(y_float))

            star_positions.append(
                (x_float, y_float)
            )

            cv2.circle(
                annotated_image,
                (x_coord, y_coord),
                4,
                (0, 0, 255),
                2
            )

        number_of_stars = len(sources)

    return (
        annotated_image,
        number_of_stars,
        star_positions
    )


# ============================================================
# 10. CALCULATE STAR-TO-BACKGROUND CONTRAST
# ============================================================

def calculate_star_background_contrast(
    image,
    mask,
    star_positions
):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    ).astype(np.float64)

    # ROI pixels are False in the exclusion mask.
    roi_pixels = ~mask

    if not np.any(roi_pixels):

        return np.nan

    # Create a mask for detected stellar regions.
    star_mask = np.zeros(
        gray.shape,
        dtype=np.uint8
    )

    aperture_radius = max(
        2,
        int(round(fwhm / 2.0))
    )

    for x_float, y_float in star_positions:

        x = int(round(x_float))
        y = int(round(y_float))

        cv2.circle(
            star_mask,
            (x, y),
            aperture_radius,
            1,
            -1
        )

    # Only include pixels inside the selected ROI.
    star_pixels_mask = (
        (star_mask == 1) &
        roi_pixels
    )

    # Background excludes all detected stellar apertures.
    background_pixels_mask = (
        (star_mask == 0) &
        roi_pixels
    )

    star_pixels = gray[star_pixels_mask]
    background_pixels = gray[background_pixels_mask]

    if star_pixels.size == 0 or background_pixels.size == 0:

        print("Could not calculate star-background contrast.")

        return np.nan

    mean_star_intensity = np.mean(star_pixels)
    mean_background_intensity = np.mean(background_pixels)

    # Normalize the intensity difference to the 0-255 scale.
    contrast = (
        mean_star_intensity - mean_background_intensity
    ) / 255.0

    print(
        f"Mean star-region intensity: {mean_star_intensity:.4f}"
    )

    print(
        f"Mean background intensity: {mean_background_intensity:.4f}"
    )

    print(
        f"Star-background contrast: {contrast:.6f}"
    )

    return contrast


# ============================================================
# 11. DRAW ROI
# ============================================================

def draw_roi(image, roi):

    annotated = image.copy()

    x, y, width, height = roi

    image_height, image_width = annotated.shape[:2]

    # Keep rectangle coordinates within image boundaries.
    x1 = max(0, min(int(x), image_width - 1))
    y1 = max(0, min(int(y), image_height - 1))

    x2 = max(0, min(int(x + width - 1), image_width - 1))
    y2 = max(0, min(int(y + height - 1), image_height - 1))

    # Draw a thick magenta rectangle for visibility.
    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (255, 0, 255),
        4,
        cv2.LINE_8
    )

    # Add a visible ROI label.
    label_y = max(22, y1 - 8)

    cv2.putText(
        annotated,
        "ROI",
        (x1 + 5, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 255),
        2,
        cv2.LINE_AA
    )

    return annotated


# ============================================================
# 12. SAVE ANNOTATED IMAGE
# ============================================================

def save_annotated_image(image, image_number, method):

    output_path = os.path.join(
        output_folder,
        f"night{image_number}_{method.lower()}_DAO.png"
    )

    success = cv2.imwrite(
        output_path,
        image
    )

    if success:

        print("Saved:", output_path)

    else:

        print("ERROR: Could not save:", output_path)

    return success


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

def display_image(image, image_number, method, count, contrast):

    plt.figure(figsize=(14, 9))

    plt.imshow(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
    )

    if np.isfinite(contrast):

        contrast_text = f"{contrast:.5f}"

    else:

        contrast_text = "N/A"

    plt.title(
        f"Night {image_number} - {method}\n"
        f"Detections: {count} | "
        f"Star-background contrast: {contrast_text}"
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ============================================================
# 14. SAVE NIGHTLY CSV
# ============================================================

def save_nightly_csv(results, metric_results):

    csv_path = os.path.join(
        output_folder,
        "DAO_detection_summary.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Night",

            "Original_Stars",
            "Zhang_Stars",
            "Aitchison_Stars",

            "Original_Contrast",
            "Zhang_Contrast",
            "Aitchison_Contrast",

            "Original_Zhang_NMSE",
            "Original_Zhang_PSNR",
            "Original_Zhang_SSIM",

            "Original_Aitchison_NMSE",
            "Original_Aitchison_PSNR",
            "Original_Aitchison_SSIM",

            "Zhang_Aitchison_NMSE",
            "Zhang_Aitchison_PSNR",
            "Zhang_Aitchison_SSIM"
        ])

        processed_nights = sorted(
            set(row[0] for row in results)
        )

        for night in processed_nights:

            counts = {
                row[1]: row[2]
                for row in results
                if row[0] == night
            }

            contrasts = {
                row[1]: row[3]
                for row in results
                if row[0] == night
            }

            metrics = {
                row[1]: row[2:]
                for row in metric_results
                if row[0] == night
            }

            oz = metrics.get(
                "Original vs Zhang",
                [np.nan] * 3
            )

            oa = metrics.get(
                "Original vs Aitchison",
                [np.nan] * 3
            )

            za = metrics.get(
                "Zhang vs Aitchison",
                [np.nan] * 3
            )

            writer.writerow([
                night,

                counts.get("Original", np.nan),
                counts.get("Zhang", np.nan),
                counts.get("Aitchison", np.nan),

                contrasts.get("Original", np.nan),
                contrasts.get("Zhang", np.nan),
                contrasts.get("Aitchison", np.nan),

                *oz,
                *oa,
                *za
            ])

    print("\nNightly CSV saved:", csv_path)

    return csv_path


# ============================================================
# 15. SAVE AVERAGE CSV
# ============================================================

def save_average_csv(results, metric_results):

    csv_path = os.path.join(
        output_folder,
        "DAO_final_averages.csv"
    )

    comparisons = [
        "Original vs Zhang",
        "Original vs Aitchison",
        "Zhang vs Aitchison"
    ]

    metric_names = [
        ("Normalized_MSE", 0),
        ("PSNR_dB", 1),
        ("SSIM", 2)
    ]

    methods = [
        "Original",
        "Zhang",
        "Aitchison"
    ]

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        # ----------------------------------------------------
        # IMAGE QUALITY METRIC AVERAGES
        # ----------------------------------------------------

        writer.writerow([
            "Metric",
            "Original_vs_Zhang",
            "Original_vs_Aitchison",
            "Zhang_vs_Aitchison"
        ])

        for metric_name, index in metric_names:

            averages = []

            for comparison in comparisons:

                values = [
                    row[index + 2]
                    for row in metric_results
                    if row[1] == comparison
                    and np.isfinite(row[index + 2])
                ]

                averages.append(
                    np.mean(values) if values else np.nan
                )

            writer.writerow([
                metric_name,
                *averages
            ])

        # ----------------------------------------------------
        # STAR DETECTION AND CONTRAST AVERAGES
        # ----------------------------------------------------

        writer.writerow([])

        writer.writerow([
            "Metric",
            "Original",
            "Zhang",
            "Aitchison"
        ])

        # Average number of detections.
        star_averages = []

        for method in methods:

            counts = [
                row[2]
                for row in results
                if row[1] == method
            ]

            star_averages.append(
                np.mean(counts) if counts else np.nan
            )

        writer.writerow([
            "Average_Stars_Detected",
            *star_averages
        ])

        # Average star-to-background contrast.
        contrast_averages = []

        for method in methods:

            contrasts = [
                row[3]
                for row in results
                if row[1] == method
                and np.isfinite(row[3])
            ]

            contrast_averages.append(
                np.mean(contrasts) if contrasts else np.nan
            )

        writer.writerow([
            "Average_Star_Background_Contrast",
            *contrast_averages
        ])

    print("\nAverage CSV saved:", csv_path)

    return csv_path


# ============================================================
# 16. MAIN PROCESSING FUNCTION
# ============================================================

def main():

    results = []
    metric_results = []

    print("\n" + "=" * 65)
    print("DAO STAR DETECTION WITH ROI MASK")
    print("=" * 65)

    print("\nDAO PARAMETERS")
    print("Threshold:", threshold)
    print("FWHM:", fwhm)
    print("Ratio:", ratio)
    print("Theta:", theta)
    print("Sigma radius:", sigma_radius)
    print("Sharpness:", sharplo, sharphi)
    print("Roundness:", roundlo, roundhi)
    print("Exclude border:", exclude_border)
    print("Peak maximum:", peakmax)
    print("Brightest:", brightest)

    # --------------------------------------------------------
    # PROCESS EACH NIGHT
    # --------------------------------------------------------

    for image_number in image_numbers:

        print("\n")
        print("=" * 65)
        print(f"PROCESSING NIGHT {image_number}")
        print("=" * 65)

        # ----------------------------------------------------
        # LOAD IMAGES
        # ----------------------------------------------------

        images = load_images(image_number)

        if images is None:

            print(f"Skipping Night {image_number}.")
            continue

        # ----------------------------------------------------
        # MATCH DIMENSIONS
        # ----------------------------------------------------

        images = match_image_dimensions(images)

        original = images["Original"]
        zhang = images["Zhang"]
        aitchison = images["Aitchison"]

        # ----------------------------------------------------
        # SELECT ROI
        # ----------------------------------------------------

        print("\nSTAR ANALYSIS")

        mask, roi = select_mask(
            original,
            image_number
        )

        if mask is None:

            print(f"Skipping Night {image_number}.")
            continue

        # ----------------------------------------------------
        # IMAGE QUALITY METRICS
        # ----------------------------------------------------

        print("\nIMAGE QUALITY METRICS")

        oz = compare_images(
            original,
            zhang,
            "Original",
            "Zhang"
        )

        oa = compare_images(
            original,
            aitchison,
            "Original",
            "Aitchison"
        )

        za = compare_images(
            zhang,
            aitchison,
            "Zhang",
            "Aitchison"
        )

        # ----------------------------------------------------
        # DETECT STARS
        # ----------------------------------------------------

        print("\nDetecting Original stars...")

        (
            original_annotated,
            num_stars_original,
            original_positions
        ) = detect_stars(
            original,
            mask
        )

        print("\nDetecting Zhang stars...")

        (
            zhang_annotated,
            num_stars_zhang,
            zhang_positions
        ) = detect_stars(
            zhang,
            mask
        )

        print("\nDetecting Aitchison stars...")

        (
            aitchison_annotated,
            num_stars_aitchison,
            aitchison_positions
        ) = detect_stars(
            aitchison,
            mask
        )

        # ----------------------------------------------------
        # CALCULATE STAR-TO-BACKGROUND CONTRAST
        # ----------------------------------------------------

        print("\nSTAR-TO-BACKGROUND CONTRAST")

        contrast_original = calculate_star_background_contrast(
            original,
            mask,
            original_positions
        )

        contrast_zhang = calculate_star_background_contrast(
            zhang,
            mask,
            zhang_positions
        )

        contrast_aitchison = calculate_star_background_contrast(
            aitchison,
            mask,
            aitchison_positions
        )

        # ----------------------------------------------------
        # DRAW ROI
        # ----------------------------------------------------

        original_annotated = draw_roi(
            original_annotated,
            roi
        )

        zhang_annotated = draw_roi(
            zhang_annotated,
            roi
        )

        aitchison_annotated = draw_roi(
            aitchison_annotated,
            roi
        )

        # ----------------------------------------------------
        # SAVE ANNOTATED IMAGES
        # ----------------------------------------------------

        save_annotated_image(
            original_annotated,
            image_number,
            "Original"
        )

        save_annotated_image(
            zhang_annotated,
            image_number,
            "Zhang"
        )

        save_annotated_image(
            aitchison_annotated,
            image_number,
            "Aitchison"
        )

        # ----------------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------------

        display_results = [
            (
                "Original",
                original_annotated,
                num_stars_original,
                contrast_original
            ),
            (
                "Zhang",
                zhang_annotated,
                num_stars_zhang,
                contrast_zhang
            ),
            (
                "Aitchison",
                aitchison_annotated,
                num_stars_aitchison,
                contrast_aitchison
            )
        ]

        for method, annotated_img, count, contrast in display_results:

            display_image(
                annotated_img,
                image_number,
                method,
                count,
                contrast
            )

        # ----------------------------------------------------
        # PRINT STAR COUNTS AND CONTRAST
        # ----------------------------------------------------

        print("\nNIGHT", image_number, "RESULTS")

        print(
            f"Original: {num_stars_original} detections, "
            f"contrast = {contrast_original:.6f}"
        )

        print(
            f"Zhang: {num_stars_zhang} detections, "
            f"contrast = {contrast_zhang:.6f}"
        )

        print(
            f"Aitchison: {num_stars_aitchison} detections, "
            f"contrast = {contrast_aitchison:.6f}"
        )

        # ----------------------------------------------------
        # STORE STAR DETECTION AND CONTRAST RESULTS
        # ----------------------------------------------------

        results.extend([
            [
                image_number,
                "Original",
                num_stars_original,
                contrast_original
            ],
            [
                image_number,
                "Zhang",
                num_stars_zhang,
                contrast_zhang
            ],
            [
                image_number,
                "Aitchison",
                num_stars_aitchison,
                contrast_aitchison
            ]
        ])

        # ----------------------------------------------------
        # STORE IMAGE QUALITY METRICS
        # ----------------------------------------------------

        metric_results.extend([
            [
                image_number,
                "Original vs Zhang",
                oz["NMSE"],
                oz["PSNR"],
                oz["SSIM"]
            ],
            [
                image_number,
                "Original vs Aitchison",
                oa["NMSE"],
                oa["PSNR"],
                oa["SSIM"]
            ],
            [
                image_number,
                "Zhang vs Aitchison",
                za["NMSE"],
                za["PSNR"],
                za["SSIM"]
            ]
        ])

    # ========================================================
    # SAVE CSV FILES
    # ========================================================

    nightly_csv = save_nightly_csv(
        results,
        metric_results
    )

    average_csv = save_average_csv(
        results,
        metric_results
    )

    # ========================================================
    # PRINT STAR DETECTION SUMMARY
    # ========================================================

    print("\n")
    print("=" * 65)
    print("FINAL DAO DETECTION SUMMARY")
    print("=" * 65)

    print(
        f"{'Night':<12}"
        f"{'Method':<15}"
        f"{'Detections':<15}"
        f"{'Contrast':<15}"
    )

    print("-" * 60)

    for row in results:

        print(
            f"{row[0]:<12}"
            f"{row[1]:<15}"
            f"{row[2]:<15}"
            f"{row[3]:<15.6f}"
        )

    # ========================================================
    # PRINT AVERAGE STAR DETECTIONS
    # ========================================================

    print("\nAVERAGE DETECTIONS")
    print("-" * 45)

    for method in ["Original", "Zhang", "Aitchison"]:

        counts = [
            row[2]
            for row in results
            if row[1] == method
        ]

        if counts:

            print(
                f"{method:<15}: "
                f"{np.mean(counts):.2f}"
            )

        else:

            print(f"{method:<15}: No results")

    # ========================================================
    # PRINT AVERAGE STAR-TO-BACKGROUND CONTRAST
    # ========================================================

    print("\nAVERAGE STAR-TO-BACKGROUND CONTRAST")
    print("-" * 45)

    for method in ["Original", "Zhang", "Aitchison"]:

        contrasts = [
            row[3]
            for row in results
            if row[1] == method
            and np.isfinite(row[3])
        ]

        if contrasts:

            print(
                f"{method:<15}: "
                f"{np.mean(contrasts):.6f}"
            )

        else:

            print(f"{method:<15}: No valid contrast results")

    # ========================================================
    # PRINT AVERAGE IMAGE QUALITY METRICS
    # ========================================================

    print("\nAVERAGE IMAGE QUALITY METRICS")
    print("-" * 65)

    for comparison in [
        "Original vs Zhang",
        "Original vs Aitchison",
        "Zhang vs Aitchison"
    ]:

        rows = [
            row
            for row in metric_results
            if row[1] == comparison
        ]

        if rows:

            print(f"\n{comparison}")

            print(
                "Normalized MSE:",
                f"{np.mean([row[2] for row in rows]):.8f}"
            )

            print(
                "PSNR:",
                f"{np.mean([row[3] for row in rows]):.4f} dB"
            )

            print(
                "SSIM:",
                f"{np.mean([row[4] for row in rows]):.6f}"
            )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 65)
    print("PROCESSING COMPLETE")
    print("=" * 65)

    print("Output folder:", output_folder)
    print("Nightly summary:", nightly_csv)
    print("Average summary:", average_csv)


# ============================================================
# 17. RUN
# ============================================================

if __name__ == "__main__":
    main()
