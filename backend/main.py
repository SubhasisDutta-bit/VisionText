import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.services.ocr_service import init_ocr, perform_ocr

# Configure logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("visiontext.main")

# Setup uploads directory path
UPLOADS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan manager for startup and shutdown procedures.
    Enforces pre-loading of EasyOCR models at startup.
    """
    logger.info("Starting up VisionText backend...")
    
    # Ensure uploads directory exists
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    logger.info(f"Uploads cache directory configured: {UPLOADS_DIR}")
    
    # Initialize and cache EasyOCR model
    try:
        init_ocr()
    except Exception as e:
        logger.error(f"Failed to initialize OCR models on startup: {str(e)}", exc_info=True)
        
    yield
    logger.info("Shutting down VisionText backend...")

# Instantiate FastAPI application
app = FastAPI(
    title="VisionText OCR Backend",
    description="Python API for EasyOCR + OpenCV pipeline",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows requests from local files and any local development client
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP verbs (POST, GET, OPTIONS, etc.)
    allow_headers=["*"],  # Allows all standard and custom headers
)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "VisionText API is functional and ready for requests."
    }

@app.post("/api/ocr")
async def process_ocr(file: UploadFile = File(...), translate_to: str = None, include_summary: bool = True):
    """
    Accepts multipart image file upload, processes it using OpenCV,
    performs OCR via EasyOCR, and returns extracted text and confidence.
    """
    logger.info(f"Received OCR request for file: {file.filename} (translate_to: {translate_to}, include_summary: {include_summary})")
    
    # Validate MIME type
    if not file.content_type.startswith("image/"):
        logger.warning(f"Rejected non-image file upload: {file.filename} (type: {file.content_type})")
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{file.filename}' is not a valid image format."
        )

    try:
        # Read uploaded image file bytes
        image_bytes = await file.read()
        
        # Save copy of uploaded file for record/debug (optional utility)
        saved_file_path = os.path.join(UPLOADS_DIR, file.filename)
        with open(saved_file_path, "wb") as buffer:
            buffer.write(image_bytes)
        logger.info(f"Saved uploaded image for trace: {saved_file_path}")
        
        # Run image preprocessing, EasyOCR and post-processing document intelligence pipeline
        extracted_text, confidence = perform_ocr(image_bytes, translate_to=translate_to, include_summary=include_summary)
        
        logger.info(f"OCR successfully completed for {file.filename} (Confidence: {confidence:.2f}%)")
        
        return {
            "status": "success",
            "text": extracted_text,
            "confidence": confidence
        }
        
    except Exception as e:
        logger.error(f"OCR processing failed for file {file.filename}: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error executing OCR inference: {str(e)}"
        )
