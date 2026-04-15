"""
Smart Document Scanner
======================
A production-ready document scanning pipeline using OpenCV.

Pipeline:
    1. Pre-processing  -> Grayscale + Gaussian Blur
    2. Edge Detection   -> Canny with automatic thresholding
    3. Contour Detection -> Largest quadrilateral extraction
    4. Perspective Correction -> 4-point warp to bird's-eye view
    5. Auto-Enhancement -> Adaptive / Otsu thresholding for a clean scan

Author : Satya Mohit Rayudu
Libraries: opencv-python, numpy, imutils
"""

import cv2
import numpy as np
import imutils
import sys
import os


# ──────────────────────────────────────────────────────────────────────────────
# 0.  DIP UTILITIES — Advanced Image Processing Techniques
# ──────────────────────────────────────────────────────────────────────────────
class DIPUtils:
    @staticmethod
    def detect_blur_fft(image: np.ndarray, size: int = 60, threshold: int = 10) -> tuple[float, bool]:
        """
        Topic 8: Frequency Domain Image Processing
        Detects if an image is blurry using the Fast Fourier Transform (FFT).
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        (h, w) = gray.shape
        (cX, cY) = (int(w / 2.0), int(h / 2.0))

        # Compute the FFT and shift the zero frequency component to the center
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)

        # Zero out the center of the FFT (low frequencies) to keep only high frequencies
        fft_shift[cY - size:cY + size, cX - size:cX + size] = 0
        fft_ishift = np.fft.ifftshift(fft_shift)
        recon = np.fft.ifft2(fft_ishift)

        # Compute the magnitude spectrum and then the mean value (blur score)
        magnitude = 20 * np.log(np.abs(recon))
        mean_val = np.mean(magnitude)

        return mean_val, mean_val <= threshold

    @staticmethod
    def apply_clahe(image: np.ndarray) -> np.ndarray:
        """
        Topic 7: Spatial Domain Image Processing
        Apply Contrast Limited Adaptive Histogram Equalization.
        """
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            return clahe.apply(image)

    @staticmethod
    def white_balance_gray_world(image: np.ndarray) -> np.ndarray:
        """
        Topic 11: Colour Image Processing
        Simple Gray World assumption for white balance.
        """
        result = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        avg_a = np.average(result[:, :, 1])
        avg_b = np.average(result[:, :, 2])
        result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
        result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

    @staticmethod
    def unsharp_mask(image: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
        """
        Topic 9: Image Restoration
        Sharpen the image using unsharp masking.
        """
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
        return sharpened



# ──────────────────────────────────────────────────────────────────────────────
# 1.  UTILITY — Consistent corner ordering
# ──────────────────────────────────────────────────────────────────────────────
def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order a set of 4 points as: [top-left, top-right, bottom-right, bottom-left].

    The algorithm works by exploiting two properties of the coordinate sums
    and differences:
        • Top-left     has the *smallest* sum   (x + y).
        • Bottom-right has the *largest*  sum   (x + y).
        • Top-right    has the *smallest* diff  (y - x).
        • Bottom-left  has the *largest*  diff  (y - x).

    Parameters
    ----------
    pts : np.ndarray
        Array of shape (4, 2) containing the four corner coordinates.

    Returns
    -------
    np.ndarray
        Ordered array of shape (4, 2) — [TL, TR, BR, BL].
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect


# ──────────────────────────────────────────────────────────────────────────────
# 2.  PERSPECTIVE TRANSFORM — 4-point warp
# ──────────────────────────────────────────────────────────────────────────────
def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply a perspective warp to obtain a top-down (bird's-eye) view of an ROI
    defined by four corner points.

    Steps:
        1. Order the four points consistently.
        2. Compute the width and height of the destination rectangle using the
           maximum Euclidean distance between relevant corners.
        3. Build the destination coordinate matrix.
        4. Compute the perspective transform matrix (cv2.getPerspectiveTransform)
           and warp the image (cv2.warpPerspective).

    Parameters
    ----------
    image : np.ndarray
        Source image (BGR).
    pts : np.ndarray
        Four corner points of the region to warp.

    Returns
    -------
    np.ndarray
        Warped (flattened) image.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # --- Compute the width of the new image ---
    width_top = np.linalg.norm(br - bl)
    width_bottom = np.linalg.norm(tr - tl)
    max_width = max(int(width_top), int(width_bottom))

    # --- Compute the height of the new image ---
    height_left = np.linalg.norm(tr - br)
    height_right = np.linalg.norm(tl - bl)
    max_height = max(int(height_left), int(height_right))

    # --- Destination points for the warp ---
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    # --- Perspective transform & warp ---
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))

    return warped


# ──────────────────────────────────────────────────────────────────────────────
# 3.  AUTO-CANNY — Adaptive Canny edge thresholds
# ──────────────────────────────────────────────────────────────────────────────
def auto_canny(image: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """
    Apply Canny edge detection with *automatically computed* thresholds
    based on the median pixel intensity.

    The lower and upper thresholds are derived as:
        lower = max(0,   (1.0 - sigma) * median)
        upper = min(255, (1.0 + sigma) * median)

    Parameters
    ----------
    image : np.ndarray
        Single-channel (grayscale) image.
    sigma : float, optional
        Percentage away from the median used to set thresholds (default=0.33).

    Returns
    -------
    np.ndarray
        Binary edge map.
    """
    v = np.median(image)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(image, lower, upper)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  FIND DOCUMENT CONTOUR — largest quadrilateral
# ──────────────────────────────────────────────────────────────────────────────
def find_document_contour(edged: np.ndarray) -> np.ndarray | None:
    """
    Find the largest quadrilateral contour in the edge map — this is assumed
    to be the document boundary.

    Algorithm:
        1. Find all external contours.
        2. Sort them by area (descending).
        3. For each contour, approximate the polygon with cv2.approxPolyDP.
        4. Return the first approximation that has exactly 4 vertices.

    Parameters
    ----------
    edged : np.ndarray
        Binary edge map (output of Canny).

    Returns
    -------
    np.ndarray | None
        Array of 4 corner points if found, else None (fallback signal).
    """
    contours = cv2.findContours(
        edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = imutils.grab_contours(contours)

    if not contours:
        return None

    # Sort contours by area, largest first
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    doc_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        # A document should be a quadrilateral
        if len(approx) == 4:
            doc_contour = approx
            break

    return doc_contour


# ──────────────────────────────────────────────────────────────────────────────
# 5.  ENHANCE — Adaptive thresholding for a clean "scanned" look
# ──────────────────────────────────────────────────────────────────────────────
def enhance_scan(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """
    Topic 12: Morphological Image Processing & Topic 13: Segmentation
    Convert the warped document image into a crisp scan based on the selected mode.

    Modes:
        - "bw"      : Black & White (Adaptive/Otsu)
        - "gray"    : Enhanced Grayscale (CLAHE)
        - "color"   : Vibrant Color (White Balance + CLAHE)

    Parameters
    ----------
    image : np.ndarray
        Warped document image (BGR).
    mode : str, optional
        Enhancement style (default is "bw").

    Returns
    -------
    np.ndarray
        Enhanced image.
    """
    # 1. White Balance Correction (Colour Processing)
    image = DIPUtils.white_balance_gray_world(image)

    if mode == "color":
        # Enhance colors using CLAHE in LAB space
        return DIPUtils.apply_clahe(image)

    # Convert to grayscale for other modes
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if mode == "gray":
        return DIPUtils.apply_clahe(gray)

    # --- Mode: "bw" (Default) ---
    # Strategy 1: Otsu binarization
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Strategy 2: Adaptive Gaussian Thresholding
    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,
        C=10
    )

    # Pick the cleaner result
    enhanced = otsu if np.mean(otsu) >= np.mean(adaptive) else adaptive

    # Morphological Noise Removal (Topic 12)
    # Use opening to remove small dots (noise)
    kernel = np.ones((1, 1), np.uint8)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel, iterations=1)

    return enhanced


# ──────────────────────────────────────────────────────────────────────────────
# 6.  MAIN PIPELINE — process_image
# ──────────────────────────────────────────────────────────────────────────────
def process_image(image_path: str, mode: str = "bw", quality: int = 95, show: bool = True) -> None:
    """
    End-to-end document scanning pipeline with DIP enhancements.

    Steps
    -----
    1. Load & resize.
    2. Quality Check: FFT-based blur detection (Topic 8).
    3. Pre-process: CLAHE (Topic 7) + Gaussian blur.
    4. Edge detection: automatic Canny.
    5. Contour detection: find largest quadrilateral (Topic 13).
    6. Perspective correction: 4-point transform (Topic 6).
    7. Enhancement: Mode-based (B&W, Gray, Color) + Morphological cleanup (Topic 12).
    8. Restoration: Unsharp masking (Topic 9).
    9. Compression: Save with specified quality (Topic 10).
    """

    # ── Load image ──────────────────────────────────────────────────────
    original = cv2.imread(image_path)
    if original is None:
        print(f"[ERROR] Could not read image: {image_path}")
        sys.exit(1)

    # Keep a copy of the original for the final warp (full resolution)
    orig_copy = original.copy()

    # ── Resize for faster contour detection ─────────────────────────────
    # We record the ratio so we can scale the contour back to original size.
    target_height = 500
    ratio = original.shape[0] / target_height
    resized = imutils.resize(original, height=target_height)

    # ── Quality Check (Topic 8: Frequency Domain) ──────────────────────
    blur_score, is_blurry = DIPUtils.detect_blur_fft(resized)
    print(f"[INFO] Image Quality Check: Blur Score = {blur_score:.2f}")
    if is_blurry:
        print("[WARNING] Image appears to be blurry. Scan quality may be affected.")

    # ── Step 1: Pre-processing ──────────────────────────────────────────
    # Apply CLAHE to improve contour detection in poor lighting
    enhanced_resized = DIPUtils.apply_clahe(resized)
    gray = cv2.cvtColor(enhanced_resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # ── Step 2: Edge detection ──────────────────────────────────────────
    edged = auto_canny(blurred)

    # Dilate edges slightly to close small gaps in the document boundary
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edged = cv2.dilate(edged, kernel, iterations=1)

    # ── Step 3: Contour detection ───────────────────────────────────────
    doc_contour = find_document_contour(edged)

    if doc_contour is not None:
        # Scale contour coordinates back to the original image size
        doc_contour_orig = doc_contour.reshape(4, 2) * ratio

        # Draw detected contour on the resized copy for visualisation
        contour_display = resized.copy()
        cv2.drawContours(contour_display, [doc_contour], -1, (0, 255, 0), 2)

        # ── Step 4: Perspective correction ──────────────────────────────
        warped = four_point_transform(orig_copy, doc_contour_orig)

        # ── Step 5: Enhancement & Restoration ───────────────────────────
        # Apply sharpening (Topic 9) before final enhancement
        warped = DIPUtils.unsharp_mask(warped)
        scanned = enhance_scan(warped, mode=mode)

        print("[INFO] Document contour found — perspective correction applied.")
    else:
        # ── Fallback: no contour found ──────────────────────────────────
        print("[WARNING] No document contour detected. "
              "Falling back to enhancing the original image.")
        contour_display = resized.copy()
        scanned = enhance_scan(orig_copy, mode=mode)

    # Resize all outputs to a common height for neat side-by-side display.
    display_height = 600

    original_display = imutils.resize(resized, height=display_height)
    edge_display = imutils.resize(
        cv2.cvtColor(edged, cv2.COLOR_GRAY2BGR), height=display_height
    )

    # Convert scanned output to BGR for display if it's currently grayscale (bw/gray modes)
    if len(scanned.shape) == 2:
        scanned_bgr = cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)
    else:
        scanned_bgr = scanned.copy()

    scan_display = imutils.resize(scanned_bgr, height=display_height)

    # ── Show each stage in its own window ───────────────────────────────
    if show:
        cv2.imshow("1 - Original", original_display)
        cv2.imshow("2 - Edge Map", edge_display)
        cv2.imshow("3 - Scanned Output", scan_display)

        print("[INFO] Press any key on an image window to close all windows.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ── Save the final scan to disk (Topic 10: Compression) ──────────────
    output_dir = os.path.dirname(image_path) or "."
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_{mode}_scanned.jpg")

    # Save as JPEG with specified compression quality
    cv2.imwrite(output_path, scanned, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    print(f"[INFO] Scanned output saved -> {output_path} (Quality: {quality})")


# ──────────────────────────────────────────────────────────────────────────────
# 7.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Advanced DIP Document Scanner")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--mode", choices=["bw", "gray", "color"], default="bw",
                        help="Enhancement mode: bw (default), gray, or color")
    parser.add_argument("--quality", type=int, default=95,
                        help="Output JPEG quality (1-100, default=95)")
    parser.add_argument("--no-display", action="store_false", dest="show",
                        help="Do not display GUI windows")

    args = parser.parse_args()

    process_image(args.image, mode=args.mode, quality=args.quality, show=args.show)
