import cv2
import numpy as np
import imutils

class DIPUtils:
    @staticmethod
    def detect_blur_fft(image: np.ndarray, size: int = 60, threshold: int = 10) -> tuple[float, bool]:
        """Topic 8: Frequency Domain - Detects if an image is blurry using FFT."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        (h, w) = gray.shape
        (cX, cY) = (int(w / 2.0), int(h / 2.0))
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        fft_shift[cY - size:cY + size, cX - size:cX + size] = 0
        fft_ishift = np.fft.ifftshift(fft_shift)
        recon = np.fft.ifft2(fft_ishift)
        magnitude = 20 * np.log(np.abs(recon))
        mean_val = np.mean(magnitude)
        return mean_val, mean_val <= threshold

    @staticmethod
    def apply_clahe(image: np.ndarray) -> np.ndarray:
        """Topic 7: Spatial Domain - Adaptive Histogram Equalization."""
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
        """Topic 11: Colour Processing - Gray World White Balance."""
        result = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        avg_a = np.average(result[:, :, 1])
        avg_b = np.average(result[:, :, 2])
        result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
        result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

    @staticmethod
    def unsharp_mask(image: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
        """Topic 9: Restoration - Sharpen the image."""
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)

class ScannerService:
    @staticmethod
    def order_points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @staticmethod
    def four_point_transform(image, pts):
        rect = ScannerService.order_points(pts)
        (tl, tr, br, bl) = rect
        width_top = np.linalg.norm(br - bl)
        width_bottom = np.linalg.norm(tr - tl)
        max_width = max(int(width_top), int(width_bottom))
        height_left = np.linalg.norm(tr - br)
        height_right = np.linalg.norm(tl - bl)
        max_height = max(int(height_left), int(height_right))
        dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, M, (max_width, max_height))

    @staticmethod
    def auto_canny(image, sigma=0.33):
        v = np.median(image)
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        return cv2.Canny(image, lower, upper)

    @staticmethod
    def find_document_contour(edged):
        contours = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = imutils.grab_contours(contours)
        if not contours: return None
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4: return approx
        return None

    @staticmethod
    def enhance_scan(image, mode="bw"):
        image = DIPUtils.white_balance_gray_world(image)
        if mode == "color": return DIPUtils.apply_clahe(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if mode == "gray": return DIPUtils.apply_clahe(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
        enhanced = otsu if np.mean(otsu) >= np.mean(adaptive) else adaptive
        kernel = np.ones((1, 1), np.uint8)
        return cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel, iterations=1)

    @classmethod
    def scan_image(cls, original_image, mode="bw"):
        original = original_image.copy()
        target_height = 500
        ratio = original.shape[0] / target_height
        resized = imutils.resize(original, height=target_height)
        
        # DIP Enhancements for detection
        enhanced_resized = DIPUtils.apply_clahe(resized)
        gray = cv2.cvtColor(enhanced_resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cls.auto_canny(blurred)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edged = cv2.dilate(edged, kernel, iterations=1)

        doc_contour = cls.find_document_contour(edged)
        
        if doc_contour is not None:
            doc_contour_orig = doc_contour.reshape(4, 2) * ratio
            warped = cls.four_point_transform(original, doc_contour_orig)
            warped = DIPUtils.unsharp_mask(warped)
            scanned = cls.enhance_scan(warped, mode=mode)
            return scanned, True
        else:
            # Fallback
            scanned = cls.enhance_scan(original, mode=mode)
            return scanned, False
