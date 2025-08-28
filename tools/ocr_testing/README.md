# OCR Testing Tools

This directory contains tools for testing and debugging OCR functionality.

## Scripts

### capture_test_frames.py
Captures frames from the camera and saves them as PNG files for testing.

**Usage:**
```bash
cd tools/ocr_testing
python3 capture_test_frames.py
```

- Shows live preview window
- Press 'S' to save current frame
- Press 'Q' to quit
- Saves frames to `test_frames/` directory

### test_ocr_pipeline.py
Tests the OCR pipeline on saved frames with various preprocessing options.

**Usage:**
```bash
cd tools/ocr_testing
python3 test_ocr_pipeline.py
```

**Requirements:**
- Run `capture_test_frames.py` first to create test frames
- Processes all PNG files in `test_frames/` directory
- Outputs result images with bounding boxes and confidence levels
- Tests multiple OCR preprocessing approaches

## Dependencies

Make sure to install dependencies from the main requirements.txt:
```bash
pip install -r ../../requirements.txt
```