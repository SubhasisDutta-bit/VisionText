# VisionText

Image-to-text extractor with a web UI and Python API. Upload PNG, JPG, or WEBP images to extract text using OCR, with optional translation and summarization.

## Features

- Drag-and-drop web UI
- OpenCV preprocessing + EasyOCR (English)
- Spell correction and layout-aware text ordering
- Optional translation (Spanish, French, German, Italian, Portuguese, Japanese, Chinese, Russian)
- Auto-summary for longer text (>100 words)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r backend/requirements.txt
pip install pyspellchecker
```

## Run

**Backend** (from project root):

```bash
uvicorn backend.main:app --reload --port 8000
```

**Frontend:** open `index.html` in your browser.

## API

- `GET /` — health check  
- `POST /api/ocr` — upload image (`file`), optional `translate_to`, `include_summary`

Docs: http://127.0.0.1:8000/docs

## Stack

FastAPI · EasyOCR · OpenCV · HTML/CSS/JS
