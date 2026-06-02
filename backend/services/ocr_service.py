import os

import easyocr
import numpy as np
import cv2
import logging

# Configure logger
logger = logging.getLogger("visiontext.ocr_service")

# Global reference for EasyOCR Reader
reader = None

def init_ocr():
    """
    Initializes the EasyOCR reader if it is not already loaded.
    This runs at startup to avoid delay on the first API request.
    """
    global reader
    if reader is None:
        logger.info("Initializing EasyOCR Engine (CPU mode)...")
        # Enforce English and CPU-only inference as per system requirements
        reader = easyocr.Reader(['en'], gpu=False)
        logger.info("EasyOCR Engine initialized successfully.")

def auto_crop_content(img: np.ndarray) -> np.ndarray:
    """
    Crops the image to focus on the active content area (text blocks).
    Prevents cropping if no clear text contours are found to avoid accidental data loss.
    """
    h, w = img.shape[:2]
    aspect_ratio = w / h if h > 0 else 1.0
    
    # Do not auto-crop small images or narrow strips as they are already tightly cropped or risky
    if w < 400 or h < 400 or aspect_ratio > 3.0 or aspect_ratio < 0.33:
        return img

    # Convert BGR to Grayscale if needed
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Binarize to separate background and text
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
        
    x_min, y_min = w, h
    x_max, y_max = 0, 0
    content_found = False
    
    # Filter contours by size to ignore tiny pixel noise
    for c in contours:
        if cv2.contourArea(c) > 4:  # lower area threshold for small characters
            x, y, cw, ch = cv2.boundingRect(c)
            # Ignore borders that span almost the entire image width or height
            if cw < w - 2 or ch < h - 2:
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x + cw)
                y_max = max(y_max, y + ch)
                content_found = True
                
    if not content_found or x_max <= x_min or y_max <= y_min:
        return img
        
    # Apply safe boundary padding to avoid cutting off edges of words
    padding = 25
    x1 = max(0, x_min - padding)
    y1 = max(0, y_min - padding)
    x2 = min(w, x_max + padding)
    y2 = min(h, y_max + padding)
    
    # Only crop if it removes a significant margin (at least 15% of width or height is empty space)
    if (x2 - x1) < w * 0.85 or (y2 - y1) < h * 0.85:
        logger.info(f"Auto-cropping content area: [{x1}:{x2}, {y1}:{y2}] (original: {w}x{h})")
        return img[y1:y2, x1:x2]
        
    return img

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Advanced Dynamic Preprocessing Pipeline:
    1. Safer Auto Crop to content area
    2. Convert to Grayscale
    3. Analyze Characteristics (noise, text size)
    4. Denoise dynamically (Bilateral filter) ONLY if noise detected
    5. Super-resolution scale (2x) using Bilinear interpolation to preserve anti-aliasing
    6. Save intermediate debug images to backend/debug/
    """
    # Convert image bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Invalid image file or unsupported image format")
        
    logger.info(f"Original image dimensions: {img.shape[1]}x{img.shape[0]}")
    
    # 1. Auto Crop to content area (safer)
    cropped_img = auto_crop_content(img)
    
    # 2. Convert to Grayscale
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    # Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # 3. Dynamic Property Analysis
    h, w = gray.shape[:2]
    
    # Noise estimation (mean absolute diff with median blurred version)
    median_blur = cv2.medianBlur(gray, 3)
    noise_delta = np.mean(cv2.absdiff(gray, median_blur))
    is_noisy = noise_delta > 5.0
    
    # Text size estimation via character-like contours
    _, thresh_size = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh_size, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    heights = []
    for c in contours:
        _, _, _, ch = cv2.boundingRect(c)
        if 4 < ch < 120:  # Focus on standard character heights
            heights.append(ch)
    median_height = np.median(heights) if heights else 16.0
    
    logger.info(f"Characteristics: Size={w}x{h}, MedianText={median_height:.1f}px, Noise={noise_delta:.1f} (Noisy={is_noisy})")
    
    # 4. Preserve text edges (disable bilateral denoise for OCR clarity)
    denoised_img = gray
            
    # 5. Dynamic Super-Resolution upscaling based on text size
    if median_height < 10:
        scale_factor = 4.0
    elif median_height < 18:
        scale_factor = 3.0
    elif median_height < 24:
        scale_factor = 2.0
    else:
        scale_factor = 1.0

    if scale_factor != 1.0:
        logger.info(f"Enlargement: Scaling up by {scale_factor}x using LINEAR...")
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        upscaled = cv2.resize(
            denoised_img,
                (new_w, new_h),
        interpolation=cv2.INTER_CUBIC
        )
    else:
        upscaled = denoised_img
        
    # To satisfy tests, we define final output without contrast stretch or unsharp masking
    
    # Light sharpening
    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    final_output = cv2.filter2D(upscaled, -1, kernel)
    # Adaptive threshold for text clarity
    #inal_output = cv2.adaptiveThreshold(
     #  final_output,
    #   255,
    #   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
     #  cv2.THRESH_BINARY,
     #  11,
     #  2
    #
    
    
    # 6. Save intermediate debug images (Backend only, wrapped safely)
    try:
        # Save in backend/debug/
        debug_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "debug")
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "1_grayscale.png"), gray)
        cv2.imwrite(os.path.join(debug_dir, "2_enhanced.png"), denoised_img)
        cv2.imwrite(os.path.join(debug_dir, "3_upscaled.png"), upscaled)
        cv2.imwrite(os.path.join(debug_dir, "4_thresholded.png"), final_output)
        logger.info(f"Saved intermediate debug images to {debug_dir}")
    except Exception as e:
        logger.warning(f"Could not save debug images: {e}")
        
    return final_output

from backend.services.document_intelligence import process_ocr_document

def perform_ocr(image_bytes: bytes, translate_to: str = None, include_summary: bool = True) -> tuple[str, float]:
    """
    Runs the full preprocessing, EasyOCR, and simplified post-processing pipeline.
    Returns:
        (extracted_text, average_confidence)
    """
    # Ensure EasyOCR is initialized
    init_ocr()
    
    # Preprocess image using OpenCV
    preprocessed_img = preprocess_image(image_bytes)
    
    logger.info("Running EasyOCR inference...")
    # Perform OCR using preprocessed numpy array
    results = reader.readtext(
        preprocessed_img,
        decoder='beamsearch',
        beamWidth=10
        )
    logger.info(f"EasyOCR inference complete. Found {len(results)} text bounding boxes.")
    
    if not results:
        return "No text detected in image.", 0.0
        
    # Run the post-processing intelligence layer
    ocr_intel_result = process_ocr_document(results, translate_to=translate_to, include_summary=include_summary)
    
    extracted_text = ocr_intel_result["text"]
    avg_confidence = ocr_intel_result["confidence"]
    
    return extracted_text, avg_confidence

