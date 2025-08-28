#!/usr/bin/env python3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract
import os
import glob

def apply_filter(frame, filter_name, strength=1.0):
    """Same filter function as main app"""
    if filter_name == 'Original':
        return frame
    elif filter_name == 'Grayscale':
        gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        gray_frame = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
        return (frame * (1 - strength) + gray_frame * strength).astype(np.uint8)
    elif filter_name == 'High Contrast Text':
        gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        threshold = 127 + (strength - 0.5) * 100
        thresh = (gray > threshold).astype(np.uint8) * 255
        return np.stack([thresh, thresh, thresh], axis=-1).astype(np.uint8)
    elif filter_name == 'Inverted Color':
        inverted = 255 - frame
        return (frame * (1 - strength) + inverted * strength).astype(np.uint8)
    elif filter_name == 'Inverted Grayscale':
        gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        inverted = 255 - gray
        inverted_frame = np.stack([inverted, inverted, inverted], axis=-1).astype(np.uint8)
        return (frame * (1 - strength) + inverted_frame * strength).astype(np.uint8)
    return frame

def process_ocr_pipeline(frame, filter_name='Original', filter_strength=1.0, flip_index=1):
    """Same OCR pipeline as main app"""
    # Apply filter
    processed_frame = apply_filter(frame, filter_name, filter_strength)
    
    # Apply flip
    if flip_index == 1:  # Horizontal
        processed_frame = np.fliplr(processed_frame)
    elif flip_index == 2:  # Vertical
        processed_frame = np.flipud(processed_frame)
    elif flip_index == 3:  # Both
        processed_frame = np.flipud(np.fliplr(processed_frame))
    
    # OCR processing
    img = Image.fromarray(processed_frame)
    
    # Try multiple OCR approaches
    approaches = [
        (lambda x: x, 'original'),
        (lambda x: x.convert('L'), 'grayscale'),
        (lambda x: x.convert('L').point(lambda p: 255 if p > 128 else 0), 'binary'),
        (lambda x: x.resize((x.width*2, x.height*2), Image.LANCZOS), 'scaled')
    ]
    
    best_text = ""
    best_data = None
    best_img = img
    
    for approach, name in approaches:
        try:
            test_img = approach(img)
            test_text = pytesseract.image_to_string(test_img).strip()
            clean_text = ''.join(c for c in test_text if c.isprintable()).strip()
            if len(clean_text) > len(best_text) and any(c.isalnum() for c in clean_text):
                best_text = clean_text
                best_data = pytesseract.image_to_data(test_img, output_type=pytesseract.Output.DICT)
                best_img = test_img
                if len(best_text) > 10:
                    break
        except:
            continue
    
    text = best_text
    data = best_data if best_data else {'text': [], 'conf': [], 'left': [], 'top': [], 'width': [], 'height': []}
    img = best_img
    
    # Extract bounding boxes with filtering
    boxes = []
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 50:
            text_item = data['text'][i].strip()
            if text_item and any(c.isalnum() for c in text_item) and len(text_item) > 1:
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                conf = int(data['conf'][i])
                boxes.append((x, y, w, h, text_item, conf))
    
    return text, boxes, np.array(img)

def draw_bounding_boxes(img_array, boxes):
    """Draw bounding boxes on image"""
    img = Image.fromarray(img_array)
    draw = ImageDraw.Draw(img)
    
    for x, y, w, h, text, conf in boxes:
        # Draw green rectangle
        draw.rectangle([x, y, x+w, y+h], outline='green', width=2)
        
        # Scale font to fit bounding box
        if text:
            # Start with estimated size and iterate to find best fit
            font_size = h
            for size in range(h, 1, -1):
                try:
                    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
                except:
                    font = ImageFont.load_default()
                text_bbox = draw.textbbox((0, 0), text, font=font)
                text_w = text_bbox[2] - text_bbox[0]
                text_h = text_bbox[3] - text_bbox[1]
                if text_w <= w and text_h <= h:
                    font_size = size
                    break
        else:
            font_size = 12
            try:
                font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', font_size)
            except:
                font = ImageFont.load_default()
        
        # Draw detected text overlaid on the detected area
        text_x = x + w//2
        text_y = y + h//2
        # Draw background for text visibility with margin
        bbox = draw.textbbox((text_x, text_y), text, font=font, anchor='mm')
        margin = 3
        expanded_bbox = (bbox[0], bbox[1] - margin, bbox[2], bbox[3] + margin)
        draw.rectangle(expanded_bbox, fill='white', outline='black')
        # Draw the detected text centered in the box
        draw.text((text_x, text_y), text, fill='black', font=font, anchor='mm')
        # Draw confidence in corner
        draw.text((x, y-15), f"({conf}%)", fill='red')
    
    return np.array(img)

def test_frame(filename):
    """Test OCR pipeline on a single frame"""
    print(f"\n=== Testing {filename} ===")
    
    # Load frame
    img = Image.open(filename)
    frame = np.array(img)
    
    print(f"Original frame shape: {frame.shape}")
    
    # Test different configurations
    configs = [
        ('Original', 1.0, 0),
        ('Original', 1.0, 1),
        ('Grayscale', 1.0, 1),
        ('High Contrast Text', 1.0, 1),
    ]
    
    for filter_name, strength, flip_idx in configs:
        print(f"\nTesting: {filter_name}, strength={strength}, flip={flip_idx}")
        
        text, boxes, processed_img = process_ocr_pipeline(frame, filter_name, strength, flip_idx)
        
        print(f"OCR Result: '{text}'")
        print(f"Bounding boxes: {len(boxes)}")
        
        # Save processed image with boxes
        if len(boxes) > 0:
            img_with_boxes = draw_bounding_boxes(processed_img, boxes)
            output_name = f"ocr_test_{os.path.basename(filename)}_{filter_name}_{flip_idx}.png"
            Image.fromarray(img_with_boxes).save(output_name)
            print(f"Saved result: {output_name}")

def main():
    # Find all test frames
    frame_files = glob.glob('test_frames/*.png')
    
    if not frame_files:
        print("No test frames found. Run capture_test_frames.py first.")
        return
    
    print(f"Found {len(frame_files)} test frames")
    
    for frame_file in sorted(frame_files):
        test_frame(frame_file)

if __name__ == "__main__":
    main()