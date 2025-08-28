#!/usr/bin/env python3
from linuxpy.video.device import Device, iter_video_capture_devices
import pygame
import numpy as np
import json
import os
import threading
import time
import io
import argparse
from PIL import Image
import pytesseract
import pyttsx3
from queue import Queue

def find_cameras():
    return [dev.index for dev in iter_video_capture_devices()]

def get_v4l2_formats(camera_id):
    try:
        with Device(f'/dev/video{camera_id}') as device:
            formats = {}
            for fmt in device.info.formats:
                pixel_format = fmt.pixel_format.name if hasattr(fmt.pixel_format, 'name') else str(fmt.pixel_format)
                formats[pixel_format] = {
                    'description': fmt.description,
                    'sizes': {}
                }
                for fs in fmt.frame_sizes:
                    size_key = f"{fs.width}x{fs.height}"
                    fps_list = [round(1/fi.duration, 1) for fi in fs.frame_intervals if fi.duration > 0]
                    formats[pixel_format]['sizes'][size_key] = fps_list
            return formats
    except:
        return {}

def get_v4l2_controls(camera_id):
    try:
        with Device(f'/dev/video{camera_id}') as device:
            controls = {}
            for name, ctrl in device.controls.items():
                controls[name] = {
                    'section': 'Camera Controls',
                    'type': ctrl.type.name if hasattr(ctrl.type, 'name') else str(ctrl.type),
                    'fields': {
                        'min': getattr(ctrl, 'minimum', 0),
                        'max': getattr(ctrl, 'maximum', 100),
                        'value': ctrl.value
                    }
                }
            return controls
    except:
        return {}

def get_camera_info(device, camera_id, v4l2_cache):
    current_format = device.get_format(1)
    
    info = [
        f"Camera {camera_id} (linuxpy):",
        f"Resolution: {current_format.width}x{current_format.height}",
        f"Format: {current_format.pixel_format}",
        ""
    ]
    
    formats = get_v4l2_formats(camera_id)
    controls = get_v4l2_controls(camera_id)
    
    if formats:
        info.append("Supported Formats:")
        for fmt, data in formats.items():
            info.append(f"  {fmt} ({data['description']})")
            for size, fps_list in data['sizes'].items():
                max_fps = max(fps_list) if fps_list else 0
                info.append(f"    {size} @ {max_fps:.1f} fps")
        info.append("")
    
    if controls:
        info.append("Camera Controls:")
        for name, data in controls.items():
            control_line = f"  {name} ({data['type']})"
            if 'min' in data['fields'] and 'max' in data['fields']:
                control_line += f" min={data['fields']['min']} max={data['fields']['max']}"
            if 'value' in data['fields']:
                control_line += f" value={data['fields']['value']}"
            info.append(control_line)
    
    return info

def load_settings():
    try:
        with open('camera_settings.json', 'r') as f:
            return json.load(f)
    except:
        return {}

def save_settings(settings):
    try:
        with open('camera_settings.json', 'w') as f:
            json.dump(settings, f, indent=2)
    except Exception as e:
        print(f"Failed to save settings: {e}")

def load_keybindings():
    try:
        with open('keybindings.json', 'r') as f:
            return json.load(f)
    except:
        # Default keybindings
        defaults = {
            'quit': 'q', 'fullscreen': 'f', 'zoom': 'backslash', 'pan_up': 'up', 'pan_down': 'down',
            'pan_left': 'left', 'pan_right': 'right', 'center_view': 'lshift', 'controls': 'backquote',
            'brightness_dec': 'q', 'brightness_inc': 'w', 'contrast_dec': 'a', 'contrast_inc': 's',
            'saturation_dec': 'z', 'saturation_inc': 'x', 'gamma_dec': 'e', 'gamma_inc': 'r',
            'gain_dec': 'd', 'gain_inc': 'f', 'sharpness_dec': 't', 'sharpness_inc': 'y',
            'hue_dec': 'g', 'hue_inc': 'h', 'wb_temp_dec': 'v', 'wb_temp_inc': 'b',
            'aspect_ratio': '1', 'fill_viewport': '2', 'switch_camera': '3', 'fps_display': 'equals',
            'resolution_list': 'minus', 'filter_prev': 'leftbracket', 'filter_next': 'rightbracket',
            'flip_mode': 'm', 'freeze_frame': 'space', 'res_prev': 'comma', 'res_next': 'period',
            'format_switch': 'slash', 'reset_settings': 'backspace', 'ocr_read': 'o'
        }
        save_keybindings(defaults)
        return defaults

def save_keybindings(keybindings):
    try:
        with open('keybindings.json', 'w') as f:
            json.dump(keybindings, f, indent=2)
    except Exception as e:
        print(f"Failed to save keybindings: {e}")

def apply_v4l2_setting(camera_id, control_name, value):
    try:
        with Device(f'/dev/video{camera_id}') as device:
            if control_name in device.controls:
                device.controls[control_name] = value
    except:
        pass

class OCRProcessor:
    def __init__(self):
        self.tts_engine = None
        self.processing = False
        self.last_text = ""
        self.text_boxes = []
        self.ocr_image = None
        try:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
            print("TTS engine initialized")
        except Exception as e:
            print(f"TTS not available: {e}")
        
    def process_frame(self, frame):
        if self.processing:
            return
        self.processing = True
        try:
            img = Image.fromarray(frame)
            
            # Try multiple OCR approaches
            approaches = [
                # 1. Original color
                (lambda x: x, 'original'),
                # 2. Grayscale
                (lambda x: x.convert('L'), 'grayscale'),
                # 3. High contrast
                (lambda x: x.convert('L').point(lambda p: 255 if p > 128 else 0), 'binary'),
                # 4. Scaled up 2x
                (lambda x: x.resize((x.width*2, x.height*2), Image.LANCZOS), 'scaled'),
                # 5. Auto contrast
                (lambda x: ImageOps.autocontrast(x.convert('L')), 'autocontrast')
            ]
            
            best_text = ""
            best_data = None
            best_img = img
            
            from PIL import ImageOps
            
            for approach, name in approaches:
                try:
                    test_img = approach(img)
                    test_text = pytesseract.image_to_string(test_img).strip()
                    # Filter out garbage text
                    clean_text = ''.join(c for c in test_text if c.isprintable()).strip()
                    if len(clean_text) > len(best_text) and any(c.isalnum() for c in clean_text):
                        best_text = clean_text
                        best_data = pytesseract.image_to_data(test_img, output_type=pytesseract.Output.DICT)
                        best_img = test_img
                        if len(best_text) > 10:  # Good enough result
                            break
                except:
                    continue
            
            text = best_text
            data = best_data if best_data else {'text': [], 'conf': [], 'left': [], 'top': [], 'width': [], 'height': []}
            img = best_img
            
            # Extract bounding boxes for detected text with filtering
            boxes = []
            for i in range(len(data['text'])):
                if int(data['conf'][i]) >= 70:  # Higher confidence threshold
                    text_item = data['text'][i].strip()
                    # Filter out non-text (must contain letters/numbers)
                    if text_item and any(c.isalnum() for c in text_item) and len(text_item) > 1:
                        x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                        boxes.append((x, y, w, h, text_item))
            
            self.text_boxes = boxes
            self.last_text = text
            # Store processed image for display
            self.ocr_image = np.array(img)
            if text:
                print(f"OCR Text: {text}")
                # Only speak if not in continuous mode
                if self.tts_engine and text and not getattr(self, '_continuous_mode', False):
                    self.speak_text(text)
        except Exception as e:
            print(f"OCR Error: {e}")
        finally:
            self.processing = False
    
    def stop_tts(self):
        if self.tts_engine:
            self.tts_engine.stop()
    
    def set_continuous_mode(self, enabled):
        self._continuous_mode = enabled
    
    def speak_text(self, text):
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")

# Global overlay cache
_overlay_cache = {'surface': None, 'hash': None}

def apply_filter(frame, filter_name, strength=1.0):
    if filter_name == 'Original':
        return frame
    elif filter_name == 'Grayscale':
        gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        gray_frame = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
        return (frame * (1 - strength) + gray_frame * strength).astype(np.uint8)
    elif filter_name == 'High Contrast Text':
        gray = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140])
        threshold = 127 + (strength - 0.5) * 100  # Adjust threshold based on strength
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

def draw_controls_overlay(screen, device, current_camera, maintain_aspect, fill_viewport, zoom_levels, zoom_index, current_format_index=0, current_filter_index=0, filters=None):
    # Create hash of current state to detect changes
    current_format = device.get_format(1)
    w_res = current_format.width
    h_res = current_format.height
    fps_val = 30  # Default FPS since linuxpy doesn't expose this directly
    
    state_hash = hash((current_camera, maintain_aspect, fill_viewport, zoom_index, current_format_index, w_res, h_res, int(fps_val)))
    
    # Use cached overlay if nothing changed
    if _overlay_cache['surface'] and _overlay_cache['hash'] == state_hash:
        screen.blit(_overlay_cache['surface'], (0, 0))
        return
    
    font = pygame.font.Font(None, 36)
    w, h = screen.get_size()
    
    # Create new overlay surface
    overlay = pygame.Surface((w, h))
    overlay.set_alpha(180)
    overlay.fill((0, 0, 0))
    
    y_offset = 50
    
    # Title
    title = font.render("Camera Controls", True, (255, 255, 255))
    overlay.blit(title, (50, y_offset))
    y_offset += 60
    
    # Separator
    separator = font.render("-" * 50, True, (255, 255, 255))
    overlay.blit(separator, (50, y_offset))
    y_offset += 45
    
    # Get v4l2 controls
    v4l2_controls = get_v4l2_controls(current_camera)
    
    # Key bindings for common controls
    key_bindings = {
        'brightness': ('q', 'w'),
        'contrast': ('a', 's'), 
        'saturation': ('z', 'x'),
        'gamma': ('e', 'r'),
        'gain': ('d', 'f'),
        'sharpness': ('t', 'y'),
        'hue': ('g', 'h'),
        'white_balance_temperature': ('v', 'b')
    }
    
    # Display key bindings and current values
    for control_name, (dec_key, inc_key) in key_bindings.items():
        if control_name in v4l2_controls:
            data = v4l2_controls[control_name]
            if 'value' in data['fields']:
                current_val = data['fields']['value']
                min_val = data['fields'].get('min', 'N/A')
                max_val = data['fields'].get('max', 'N/A')
                display_name = control_name.replace('_', ' ')
                line = f"({dec_key}/{inc_key}) {display_name} = {current_val} (min {min_val} / max {max_val})"
                text = font.render(line, True, (255, 255, 255))
                overlay.blit(text, (50, y_offset))
                y_offset += 38
    
    # Display other controls without key bindings
    other_controls = [name for name in v4l2_controls.keys() if name not in key_bindings]
    for name in other_controls[:5]:  # Limit to 5 additional controls
        data = v4l2_controls[name]
        if 'value' in data['fields']:
            current_val = data['fields']['value']
            display_name = name.replace('_', ' ')
            line = f"{display_name} = {current_val}"
            text = font.render(line, True, (255, 255, 255))
            overlay.blit(text, (50, y_offset))
            y_offset += 38
    
    # Resolution and formats with key bindings
    res_line = f"(,/.) Resolution = {w_res}x{h_res}@{fps_val:.0f}"
    text = font.render(res_line, True, (255, 255, 255))
    overlay.blit(text, (50, y_offset))
    y_offset += 38
    
    # Show supported formats with key binding
    v4l2_formats = get_v4l2_formats(current_camera)
    if v4l2_formats:
        format_list = list(v4l2_formats.keys())
        current_format = format_list[current_format_index % len(format_list)] if format_list else 'MJPG'
        formats_line = f"(/) Format = {current_format} ({len(v4l2_formats)} available)"
        text = font.render(formats_line, True, (255, 255, 255))
        overlay.blit(text, (50, y_offset))
        y_offset += 75
    else:
        y_offset += 37
    
    # Application Controls
    app_title = font.render("Application Controls", True, (255, 255, 255))
    overlay.blit(app_title, (50, y_offset))
    y_offset += 45
    
    app_separator = font.render("-" * 50, True, (255, 255, 255))
    overlay.blit(app_separator, (50, y_offset))
    y_offset += 45
    
    # Application settings with key bindings
    aspect_line = f"(1) Maintain Aspect Ratio = {maintain_aspect}"
    fill_line = f"(2) Fill View = {fill_viewport}"
    camera_line = f"(3) Camera = /dev/video{current_camera}"
    zoom_line = f"(\\) Zoom = {zoom_levels[zoom_index]}x"
    filter_line = f"([/]) Filter = {filters[current_filter_index] if filters else 'Original'}"
    
    for line in [aspect_line, fill_line, camera_line, zoom_line, filter_line]:
        text = font.render(line, True, (255, 255, 255))
        overlay.blit(text, (50, y_offset))
        y_offset += 38
    
    # Additional controls
    y_offset += 20
    additional_title = font.render("Additional Controls", True, (255, 255, 255))
    overlay.blit(additional_title, (50, y_offset))
    y_offset += 45
    
    additional_separator = font.render("-" * 50, True, (255, 255, 255))
    overlay.blit(additional_separator, (50, y_offset))
    y_offset += 45
    
    additional_controls = [
        "(m) Flip Mode",
        "(Space) Freeze Frame",
        "(=) Toggle FPS Display", 
        "(-) Toggle Resolution List",
        "(Arrow Keys) Pan When Zoomed",
        "(Shift) Center View",
        "(;/') Filter Strength",
        "(o) OCR Read Text",
        "(l) Toggle OCR Overlay",
        "(f) Toggle Fullscreen",
        "(q/Esc) Quit Application",
        "(Backspace) Reset All Settings",
        "(`) Toggle This Help"
    ]
    
    for line in additional_controls:
        text = font.render(line, True, (255, 255, 255))
        overlay.blit(text, (50, y_offset))
        y_offset += 38
    
    # Cache the overlay and display it
    _overlay_cache['surface'] = overlay.copy()
    _overlay_cache['hash'] = state_hash
    screen.blit(overlay, (0, 0))

class FrameCapture:
    def __init__(self, device):
        self.device = device
        self.frame = None
        self.ret = False
        self.running = True
        self.lock = threading.Lock()
        self.capture_fps = 0
        self.capture_count = 0
        self.capture_time = time.time()
        self.thread = threading.Thread(target=self._capture_frames)
        self.thread.daemon = True
        self.thread.start()
    
    def _capture_frames(self):
        print("Starting frame capture thread...")
        try:
            # Start streaming
            for frame in self.device:
                if not self.running:
                    break
                    
                try:
                    # Get frame data from linuxpy Frame object
                    frame_data = bytes(frame)
                    
                    # Try to decode as MJPEG
                    try:
                        img = Image.open(io.BytesIO(frame_data))
                        frame_rgb = np.array(img)
                    except:
                        # Fallback: assume raw format and reshape
                        fmt = self.device.get_format(1)
                        frame_array = np.frombuffer(frame_data, dtype=np.uint8)
                        if len(frame_array) >= fmt.width * fmt.height * 3:
                            frame_rgb = frame_array[:fmt.width * fmt.height * 3].reshape((fmt.height, fmt.width, 3))
                        else:
                            continue
                    
                    with self.lock:
                        self.ret = True
                        self.frame = frame_rgb
                        self.capture_count += 1
                        
                        # Update capture FPS every second
                        current_time = time.time()
                        if current_time - self.capture_time >= 1.0:
                            self.capture_fps = self.capture_count
                            self.capture_count = 0
                            self.capture_time = current_time
                            
                except Exception as e:
                    print(f"Frame processing error: {e}")
                    continue
                    
        except Exception as e:
            print(f"Streaming error: {e}")
            with self.lock:
                self.ret = False
    
    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            else:
                return False, None
    
    def get_capture_fps(self):
        with self.lock:
            return self.capture_fps
    
    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

def show_splash_screen(screen):
    """Display logo on white background for 5 seconds"""
    try:
        logo = pygame.image.load('assets/sitebridge_logo.png')
        screen.fill((255, 255, 255))  # White background
        
        # Center the logo
        logo_rect = logo.get_rect(center=screen.get_rect().center)
        screen.blit(logo, logo_rect)
        
        pygame.display.flip()
        
        # Wait for 5 seconds or until user presses a key
        start_time = pygame.time.get_ticks()
        while pygame.time.get_ticks() - start_time < 5000:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN or event.type == pygame.QUIT:
                    return
            pygame.time.wait(50)
    except Exception as e:
        print(f"Could not load logo: {e}")
        # Show text fallback
        screen.fill((255, 255, 255))
        font = pygame.font.Font(None, 72)
        text = font.render("SightBridge", True, (0, 0, 0))
        text_rect = text.get_rect(center=screen.get_rect().center)
        screen.blit(text, text_rect)
        pygame.display.flip()
        pygame.time.wait(2000)

def main(windowed=False):
    cameras = find_cameras()
    if not cameras:
        print("No camera found")
        return
    
    # Initialize pygame first for splash screen
    pygame.init()
    info = pygame.display.Info()
    screen_size = (info.current_w, info.current_h)
    
    fullscreen = not windowed
    if fullscreen:
        screen = pygame.display.set_mode(screen_size, pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((800, 600), pygame.RESIZABLE)
    pygame.display.set_caption('SightBridge Camera')
    
    # Show splash screen
    show_splash_screen(screen)
    
    # Load keybindings
    keybindings = load_keybindings()
    
    # Initialize OCR processor
    ocr_processor = OCRProcessor()
    show_ocr_boxes = False
    ocr_boxes_time = 0
    show_ocr_overlay = False
    
    current_camera = cameras[0]
    maintain_aspect = True
    fill_viewport = False
    show_controls = False
    show_fps = False
    show_resolutions = False
    zoom_levels = [1, 2, 5, 10]
    zoom_index = 0
    
    # Image filters
    filters = ['Original', 'Grayscale', 'High Contrast Text', 'Inverted Color', 'Inverted Grayscale']
    current_filter_index = 0
    filter_strengths = {f: 1.0 for f in filters}
    
    # Flip modes: 0=normal, 1=horizontal, 2=vertical, 3=both
    flip_modes = ['Normal', 'Horizontal', 'Vertical', 'Both']
    flip_index = 1  # Default to horizontal flip
    
    # Freeze frame
    freeze_frame = False
    frozen_surface = None
    frozen_raw_frame = None  # Store raw frame data for filter reprocessing
    
    pan_x, pan_y = 0, 0
    status_text = ""
    status_time = 0
    zoom_overlay_time = 0
    device = Device(f'/dev/video{current_camera}')
    device.open()
    
    # Set highest resolution for main device too
    try:
        resolutions = [
            (1920, 1080), (1280, 720), (1024, 768), (800, 600), (640, 480)
        ]
        
        for width, height in resolutions:
            try:
                device.set_format(1, width=width, height=height, pixel_format='MJPG')
                print(f"Main device set to {width}x{height}")
                break
            except:
                continue
    except Exception as e:
        print(f"Failed to set format on main device: {e}")
    frame_capture = FrameCapture(device)
    fps_counter = 0
    fps_time = pygame.time.get_ticks()
    
    # Get available formats and resolutions
    v4l2_formats = get_v4l2_formats(current_camera)
    print(f"\n=== Supported Formats Dictionary for Camera {current_camera} ===")
    print(f"Raw v4l2_formats: {v4l2_formats}")
    available_formats = list(v4l2_formats.keys()) if v4l2_formats else ['MJPG']
    current_format_index = 0
    
    # Build resolution list from formats
    available_resolutions = []
    if v4l2_formats:
        print("\n=== Processing Formats ===")
        for fmt, fmt_data in v4l2_formats.items():
            print(f"Format: {fmt} - {fmt_data['description']}")
            for size, fps_list in fmt_data['sizes'].items():
                print(f"  Size: {size} - FPS options: {fps_list}")
                if fps_list:
                    max_fps = max(fps_list)
                    res_entry = f"{size}@{max_fps:.0f}"
                    print(f"    Adding resolution: {res_entry}")
                    if res_entry not in available_resolutions:
                        available_resolutions.append(res_entry)
        print(f"\nFinal available_resolutions: {available_resolutions}")
    if not available_resolutions:
        available_resolutions = ['1920x1080@30', '1280x720@30', '640x480@30']
        print(f"Using fallback resolutions: {available_resolutions}")
    
    # Set current resolution index to match what was actually set on device
    current_format = device.get_format(1)
    current_res_str = f"{current_format.width}x{current_format.height}@30"
    try:
        current_resolution_index = available_resolutions.index(current_res_str)
    except ValueError:
        current_resolution_index = 0
    print(f"\n=== Camera Setup Complete ===")
    print(f"Available formats: {available_formats}")
    print(f"Available resolutions: {available_resolutions}")
    print(f"Current format index: {current_format_index}")
    print(f"Current resolution index: {current_resolution_index}")
    print("=" * 50)
    
    # Load saved settings
    saved_settings = load_settings()
    camera_settings = saved_settings.get(str(current_camera), {})
    
    # Load application settings from saved data
    maintain_aspect = camera_settings.get('maintain_aspect', maintain_aspect)
    fill_viewport = camera_settings.get('fill_viewport', fill_viewport)
    zoom_index = camera_settings.get('zoom_index', zoom_index)
    current_filter_index = camera_settings.get('filter_index', current_filter_index)
    filter_strengths.update(camera_settings.get('filter_strengths', {}))
    if 'flip_index' not in camera_settings:
        # Use default flip_index (1 = horizontal) for new cameras
        flip_index = 1
    else:
        flip_index = camera_settings.get('flip_index', flip_index)
    
    # Pygame already initialized for splash screen
    
    clock = pygame.time.Clock()
    
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            elif event.type == pygame.KEYDOWN:
                key_name = pygame.key.name(event.key)
                if key_name == keybindings['quit']:
                    return
                elif key_name == keybindings['fullscreen']:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode(screen_size, pygame.FULLSCREEN)
                    else:
                        screen = pygame.display.set_mode((800, 600), pygame.RESIZABLE)
                elif event.key == pygame.K_z:
                    zoom_index = (zoom_index + 1) % len(zoom_levels)
                    pan_x, pan_y = 0, 0
                    status_text = f"Zoom: {zoom_levels[zoom_index]}x"
                    status_time = pygame.time.get_ticks()
                    zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_UP:
                    if zoom > 1:
                        max_pan = (frame_size[1] - frame_size[1] // zoom) // 2
                        pan_y = max(pan_y - 50, -max_pan)
                        zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_DOWN:
                    if zoom > 1:
                        max_pan = (frame_size[1] - frame_size[1] // zoom) // 2
                        pan_y = min(pan_y + 50, max_pan)
                        zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_LEFT:
                    if zoom > 1:
                        max_pan = (frame_size[0] - frame_size[0] // zoom) // 2
                        pan_x = max(pan_x - 50, -max_pan)
                        zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_RIGHT:
                    if zoom > 1:
                        max_pan = (frame_size[0] - frame_size[0] // zoom) // 2
                        pan_x = min(pan_x + 50, max_pan)
                        zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_LSHIFT or event.key == pygame.K_RSHIFT:
                    pan_x, pan_y = 0, 0
                    status_text = "Centered view"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_BACKQUOTE:
                    show_controls = not show_controls
                # Camera control key bindings
                elif event.key == pygame.K_q:  # Decrease brightness
                    apply_v4l2_setting(current_camera, 'brightness', camera_settings.get('brightness', 0) - 10)
                    camera_settings['brightness'] = camera_settings.get('brightness', 0) - 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Brightness decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_w:  # Increase brightness
                    apply_v4l2_setting(current_camera, 'brightness', camera_settings.get('brightness', 0) + 10)
                    camera_settings['brightness'] = camera_settings.get('brightness', 0) + 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Brightness increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_a:  # Decrease contrast
                    apply_v4l2_setting(current_camera, 'contrast', camera_settings.get('contrast', 32) - 5)
                    camera_settings['contrast'] = camera_settings.get('contrast', 32) - 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Contrast decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_s:  # Increase contrast
                    apply_v4l2_setting(current_camera, 'contrast', camera_settings.get('contrast', 32) + 5)
                    camera_settings['contrast'] = camera_settings.get('contrast', 32) + 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Contrast increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_z:  # Decrease saturation
                    apply_v4l2_setting(current_camera, 'saturation', camera_settings.get('saturation', 64) - 10)
                    camera_settings['saturation'] = camera_settings.get('saturation', 64) - 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Saturation decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_x:  # Increase saturation
                    apply_v4l2_setting(current_camera, 'saturation', camera_settings.get('saturation', 64) + 10)
                    camera_settings['saturation'] = camera_settings.get('saturation', 64) + 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Saturation increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_e:  # Decrease gamma
                    apply_v4l2_setting(current_camera, 'gamma', camera_settings.get('gamma', 100) - 10)
                    camera_settings['gamma'] = camera_settings.get('gamma', 100) - 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Gamma decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_r:  # Increase gamma
                    apply_v4l2_setting(current_camera, 'gamma', camera_settings.get('gamma', 100) + 10)
                    camera_settings['gamma'] = camera_settings.get('gamma', 100) + 10
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Gamma increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_d:  # Decrease gain
                    apply_v4l2_setting(current_camera, 'gain', camera_settings.get('gain', 0) - 5)
                    camera_settings['gain'] = camera_settings.get('gain', 0) - 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Gain decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_f:  # Increase gain
                    apply_v4l2_setting(current_camera, 'gain', camera_settings.get('gain', 0) + 5)
                    camera_settings['gain'] = camera_settings.get('gain', 0) + 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Gain increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_t:  # Decrease sharpness
                    apply_v4l2_setting(current_camera, 'sharpness', camera_settings.get('sharpness', 50) - 5)
                    camera_settings['sharpness'] = camera_settings.get('sharpness', 50) - 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Sharpness decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_y:  # Increase sharpness
                    apply_v4l2_setting(current_camera, 'sharpness', camera_settings.get('sharpness', 50) + 5)
                    camera_settings['sharpness'] = camera_settings.get('sharpness', 50) + 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Sharpness increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_g:  # Decrease hue
                    apply_v4l2_setting(current_camera, 'hue', camera_settings.get('hue', 0) - 5)
                    camera_settings['hue'] = camera_settings.get('hue', 0) - 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Hue decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_h:  # Increase hue
                    apply_v4l2_setting(current_camera, 'hue', camera_settings.get('hue', 0) + 5)
                    camera_settings['hue'] = camera_settings.get('hue', 0) + 5
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "Hue increased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_v:  # Decrease white balance temperature
                    apply_v4l2_setting(current_camera, 'white_balance_temperature', camera_settings.get('white_balance_temperature', 4000) - 100)
                    camera_settings['white_balance_temperature'] = camera_settings.get('white_balance_temperature', 4000) - 100
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "White balance temp decreased"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_b:  # Increase white balance temperature
                    apply_v4l2_setting(current_camera, 'white_balance_temperature', camera_settings.get('white_balance_temperature', 4000) + 100)
                    camera_settings['white_balance_temperature'] = camera_settings.get('white_balance_temperature', 4000) + 100
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = "White balance temp increased"
                    status_time = pygame.time.get_ticks()
                # Application control key bindings
                elif event.key == pygame.K_1:  # Toggle maintain aspect ratio
                    maintain_aspect = not maintain_aspect
                    camera_settings['maintain_aspect'] = maintain_aspect
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Maintain aspect: {maintain_aspect}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_2:  # Toggle fill viewport
                    fill_viewport = not fill_viewport
                    camera_settings['fill_viewport'] = fill_viewport
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Fill viewport: {fill_viewport}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_3:  # Switch camera
                    if len(cameras) > 1:
                        current_index = cameras.index(current_camera)
                        next_index = (current_index + 1) % len(cameras)
                        # Save current camera settings
                        saved_settings[str(current_camera)] = camera_settings
                        save_settings(saved_settings)
                        # Switch to next camera
                        frame_capture.stop()
                        device.close()
                        current_camera = cameras[next_index]
                        device = Device(f'/dev/video{current_camera}')
                        device.open()
                        frame_capture = FrameCapture(device)
                        camera_settings = saved_settings.get(str(current_camera), {})
                        # Update formats and resolutions for new camera
                        v4l2_formats = get_v4l2_formats(current_camera)
                        available_formats = list(v4l2_formats.keys()) if v4l2_formats else ['MJPG']
                        current_format_index = 0
                        available_resolutions = []
                        if v4l2_formats:
                            for fmt_data in v4l2_formats.values():
                                for size, fps_list in fmt_data['sizes'].items():
                                    if fps_list:
                                        max_fps = max(fps_list)
                                        res_entry = f"{size}@{max_fps:.0f}"
                                        if res_entry not in available_resolutions:
                                            available_resolutions.append(res_entry)
                        if not available_resolutions:
                            available_resolutions = ['640x480@30', '1280x720@30', '1920x1080@30']
                        current_resolution_index = 0
                        status_text = f"Switched to camera {current_camera}"
                        status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_BACKSLASH:  # Toggle zoom
                    zoom_index = (zoom_index + 1) % len(zoom_levels)
                    # Scale pan values when changing zoom
                    if zoom_levels[zoom_index] > 1:
                        pan_x = pan_x // zoom_levels[zoom_index]
                        pan_y = pan_y // zoom_levels[zoom_index]
                    else:
                        pan_x, pan_y = 0, 0
                    camera_settings['zoom_index'] = zoom_index
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Zoom: {zoom_levels[zoom_index]}x"
                    status_time = pygame.time.get_ticks()
                    zoom_overlay_time = pygame.time.get_ticks()
                elif event.key == pygame.K_EQUALS:  # Toggle FPS display
                    show_fps = not show_fps
                    status_text = f"FPS display: {show_fps}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_MINUS:  # Toggle resolution list
                    show_resolutions = not show_resolutions
                    status_text = f"Resolution list: {show_resolutions}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_LEFTBRACKET:  # Previous filter
                    current_filter_index = (current_filter_index - 1) % len(filters)
                    camera_settings['filter_index'] = current_filter_index
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Filter: {filters[current_filter_index]}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_RIGHTBRACKET:  # Next filter
                    current_filter_index = (current_filter_index + 1) % len(filters)
                    camera_settings['filter_index'] = current_filter_index
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Filter: {filters[current_filter_index]}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_m:  # Toggle flip mode
                    flip_index = (flip_index + 1) % len(flip_modes)
                    camera_settings['flip_index'] = flip_index
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"Flip: {flip_modes[flip_index]}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_SPACE:  # Toggle freeze frame
                    freeze_frame = not freeze_frame
                    status_text = f"Freeze: {'ON' if freeze_frame else 'OFF'}"
                    status_time = pygame.time.get_ticks()
                # Resolution and format controls
                elif event.key == pygame.K_COMMA:  # Previous resolution
                    current_resolution_index = (current_resolution_index - 1) % len(available_resolutions)
                    res_fps = available_resolutions[current_resolution_index]
                    if '@' in res_fps:
                        res_part, fps_part = res_fps.split('@')
                        w, h = map(int, res_part.split('x'))
                        fps = float(fps_part)
                        # Properly stop and restart camera
                        frame_capture.stop()
                        time.sleep(0.1)  # Give time for thread to stop
                        try:
                            device.set_format(1, width=w, height=h, pixel_format='MJPG')
                            print(f"Set resolution to {w}x{h}")
                            frame_capture = FrameCapture(device)
                        except Exception as e:
                            print(f"Failed to set resolution {w}x{h}: {e}")
                            # Restart with current format on failure
                            frame_capture = FrameCapture(device)
                    status_text = f"Resolution: {res_fps}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_PERIOD:  # Next resolution
                    current_resolution_index = (current_resolution_index + 1) % len(available_resolutions)
                    res_fps = available_resolutions[current_resolution_index]
                    if '@' in res_fps:
                        res_part, fps_part = res_fps.split('@')
                        w, h = map(int, res_part.split('x'))
                        fps = float(fps_part)
                        # Properly stop and restart camera
                        frame_capture.stop()
                        time.sleep(0.1)  # Give time for thread to stop
                        try:
                            device.set_format(1, width=w, height=h, pixel_format='MJPG')
                            print(f"Set resolution to {w}x{h}")
                            frame_capture = FrameCapture(device)
                        except Exception as e:
                            print(f"Failed to set resolution {w}x{h}: {e}")
                            # Restart with current format on failure
                            frame_capture = FrameCapture(device)
                    status_text = f"Resolution: {res_fps}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_SLASH:  # Switch video format
                    if available_formats:
                        current_format_index = (current_format_index + 1) % len(available_formats)
                        new_format = available_formats[current_format_index]
                        # Restart camera with new format
                        frame_capture.stop()
                        device.close()
                        device = Device(f'/dev/video{current_camera}')
                        # Try to set the new format
                        try:
                            current_fmt = device.get_format(1)
                            device.open()
                        except:
                            device.open()
                        frame_capture = FrameCapture(device)
                        status_text = f"Format: {new_format}"
                        status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_BACKSPACE:  # Reset all settings
                    # Reset application settings to defaults
                    maintain_aspect = True
                    fill_viewport = False
                    zoom_index = 0
                    current_filter_index = 0
                    filter_strengths = {f: 1.0 for f in filters}
                    flip_index = 1
                    pan_x, pan_y = 0, 0
                    # Delete saved settings file
                    try:
                        os.remove('camera_settings.json')
                    except:
                        pass
                    saved_settings = {}
                    camera_settings = {}
                    status_text = "All settings reset to defaults"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_SEMICOLON:  # Decrease filter strength
                    current_filter = filters[current_filter_index]
                    filter_strengths[current_filter] = max(0.0, filter_strengths[current_filter] - 0.1)
                    camera_settings['filter_strengths'] = filter_strengths
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"{current_filter} strength: {filter_strengths[current_filter]:.1f}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_QUOTE:  # Increase filter strength
                    current_filter = filters[current_filter_index]
                    filter_strengths[current_filter] = min(1.0, filter_strengths[current_filter] + 0.1)
                    camera_settings['filter_strengths'] = filter_strengths
                    saved_settings[str(current_camera)] = camera_settings
                    save_settings(saved_settings)
                    status_text = f"{current_filter} strength: {filter_strengths[current_filter]:.1f}"
                    status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_o:  # OCR and TTS
                    # Stop any current TTS
                    ocr_processor.stop_tts()
                    # Scan for text
                    if not freeze_frame:
                        ret, ocr_frame = frame_capture.read()
                        if ret and ocr_frame is not None:
                            # Use original unflipped frame for OCR (flip_index=0 works best)
                            processed_frame = apply_filter(ocr_frame, 'Original', 1.0)
                            threading.Thread(target=ocr_processor.process_frame, args=(processed_frame,), daemon=True).start()
                            show_ocr_boxes = True
                            ocr_boxes_time = pygame.time.get_ticks()
                            status_text = "Reading text..."
                            status_time = pygame.time.get_ticks()
                    else:
                        if frozen_raw_frame is not None:
                            # Use original unflipped frame for OCR (flip_index=0 works best)
                            processed_frame = apply_filter(frozen_raw_frame, 'Original', 1.0)
                            threading.Thread(target=ocr_processor.process_frame, args=(processed_frame,), daemon=True).start()
                            show_ocr_boxes = True
                            ocr_boxes_time = pygame.time.get_ticks()
                            status_text = "Reading text..."
                            status_time = pygame.time.get_ticks()
                elif event.key == pygame.K_l:  # Toggle OCR overlay
                    show_ocr_overlay = not show_ocr_overlay
                    ocr_processor.set_continuous_mode(show_ocr_overlay)
                    if show_ocr_overlay:
                        # Start continuous OCR processing
                        def continuous_ocr():
                            last_freeze_state = None
                            while show_ocr_overlay:
                                if not freeze_frame:
                                    ret, ocr_frame = frame_capture.read()
                                    if ret and ocr_frame is not None:
                                        processed_frame = apply_filter(ocr_frame, 'Original', 1.0)
                                        ocr_processor.process_frame(processed_frame)
                                    last_freeze_state = False
                                else:
                                    # Only process frozen frame once when freeze state changes
                                    if last_freeze_state != True and frozen_raw_frame is not None:
                                        processed_frame = apply_filter(frozen_raw_frame, 'Original', 1.0)
                                        ocr_processor.process_frame(processed_frame)
                                    last_freeze_state = True
                                time.sleep(0.1)  # Limit to ~10 FPS for OCR
                        threading.Thread(target=continuous_ocr, daemon=True).start()
                    status_text = f"OCR overlay: {'ON' if show_ocr_overlay else 'OFF'}"
                    status_time = pygame.time.get_ticks()
        
        # Handle freeze frame
        if freeze_frame and frozen_raw_frame is not None:
            # Use frozen raw frame and apply current filters
            frame = frozen_raw_frame.copy()
            frame = apply_filter(frame, filters[current_filter_index], filter_strengths[filters[current_filter_index]])
            
            # Apply flip based on flip_index
            if flip_index == 1:  # Horizontal
                frame = np.fliplr(frame)
            elif flip_index == 2:  # Vertical
                frame = np.flipud(frame)
            elif flip_index == 3:  # Both
                frame = np.flipud(np.fliplr(frame))
            
            frame = np.rot90(frame)
            frame = pygame.surfarray.make_surface(frame)
        else:
            # Get new frame (either not frozen or first freeze)
            try:
                ret, frame = frame_capture.read()
                if not ret or frame is None:
                    continue
            except Exception:
                continue
            
            # Store raw frame if freeze was just activated
            if freeze_frame and frozen_raw_frame is None:
                frozen_raw_frame = frame.copy()
            elif not freeze_frame:
                frozen_raw_frame = None
            
            # Apply filter and flip
            frame = apply_filter(frame, filters[current_filter_index], filter_strengths[filters[current_filter_index]])
            
            if flip_index == 1:  # Horizontal
                frame = np.fliplr(frame)
            elif flip_index == 2:  # Vertical
                frame = np.flipud(frame)
            elif flip_index == 3:  # Both
                frame = np.flipud(np.fliplr(frame))
            
            frame = np.rot90(frame)
            frame = pygame.surfarray.make_surface(frame)
        
        # Apply K-times zooming algorithm
        target_size = screen.get_size()
        zoom = zoom_levels[zoom_index]
        frame_size = frame.get_size()
        
        screen.fill((0, 0, 0))
        
        if zoom > 1:
            # K-times zoom: Calculate zoom region center with pan offset
            center_x = frame_size[0] // 2 + pan_x
            center_y = frame_size[1] // 2 + pan_y
            
            # Calculate zoom window size (1/K of original)
            zoom_w = frame_size[0] // zoom
            zoom_h = frame_size[1] // zoom
            
            # Clamp zoom center to keep window within bounds
            center_x = max(zoom_w // 2, min(frame_size[0] - zoom_w // 2, center_x))
            center_y = max(zoom_h // 2, min(frame_size[1] - zoom_h // 2, center_y))
            
            # Extract zoom region
            zoom_x = center_x - zoom_w // 2
            zoom_y = center_y - zoom_h // 2
            zoom_rect = pygame.Rect(zoom_x, zoom_y, zoom_w, zoom_h)
            zoom_surface = pygame.Surface((zoom_w, zoom_h))
            zoom_surface.blit(frame, (0, 0), zoom_rect)
            
            # K-times interpolation: Scale to target size
            if maintain_aspect:
                if fill_viewport:
                    scale = max(target_size[0]/zoom_w, target_size[1]/zoom_h)
                else:
                    scale = min(target_size[0]/zoom_w, target_size[1]/zoom_h)
                new_size = (int(zoom_w * scale), int(zoom_h * scale))
                scaled_frame = pygame.transform.smoothscale(zoom_surface, new_size)
                x = (target_size[0] - new_size[0]) // 2
                y = (target_size[1] - new_size[1]) // 2
            else:
                scaled_frame = pygame.transform.smoothscale(zoom_surface, target_size)
                x, y = 0, 0
            
            screen.blit(scaled_frame, (x, y))
        else:
            # No zoom - normal scaling
            if maintain_aspect:
                if fill_viewport:
                    scale = max(target_size[0]/frame_size[0], target_size[1]/frame_size[1])
                else:
                    scale = min(target_size[0]/frame_size[0], target_size[1]/frame_size[1])
                new_size = (int(frame_size[0] * scale), int(frame_size[1] * scale))
                scaled_frame = pygame.transform.smoothscale(frame, new_size)
                x = (target_size[0] - new_size[0]) // 2 + pan_x
                y = (target_size[1] - new_size[1]) // 2 + pan_y
            else:
                scaled_frame = pygame.transform.smoothscale(frame, target_size)
                x, y = pan_x, pan_y
            
            screen.blit(scaled_frame, (x, y))
        if show_controls:
            draw_controls_overlay(screen, device, current_camera, maintain_aspect, fill_viewport, zoom_levels, zoom_index, current_format_index, current_filter_index, filters)
        
        # Display FPS in top right corner
        if show_fps:
            fps_counter += 1
            current_time = pygame.time.get_ticks()
            if current_time - fps_time >= 1000:  # Update every second
                render_fps = fps_counter
                fps_counter = 0
                fps_time = current_time
            else:
                render_fps = fps_counter if 'render_fps' not in locals() else render_fps
            
            # Get additional FPS info
            capture_fps = frame_capture.get_capture_fps()
            
            fps_font = pygame.font.Font(None, 32)
            fps_lines = [
                f"Render: {render_fps} fps",
                f"Capture: {capture_fps} fps", 
                f"Device: 30.0 fps"
            ]
            
            y_start = 20
            for i, line in enumerate(fps_lines):
                fps_text = fps_font.render(line, True, (255, 255, 255))
                fps_rect = fps_text.get_rect(topright=(screen.get_width() - 20, y_start + i * 25))
                pygame.draw.rect(screen, (0, 0, 0), fps_rect.inflate(10, 5))
                pygame.draw.rect(screen, (255, 255, 255), fps_rect.inflate(10, 5), 1)
                screen.blit(fps_text, fps_rect)
        
        # Display available resolutions in bottom right corner
        if show_resolutions:
            res_font = pygame.font.Font(None, 32)
            y_start = screen.get_height() - len(available_resolutions) * 25 - 20
            
            for i, res in enumerate(available_resolutions):
                color = (255, 255, 0) if i == current_resolution_index else (255, 255, 255)
                res_text = res_font.render(res, True, color)
                res_rect = res_text.get_rect(topright=(screen.get_width() - 20, y_start + i * 25))
                pygame.draw.rect(screen, (0, 0, 0), res_rect.inflate(10, 5))
                pygame.draw.rect(screen, (255, 255, 255), res_rect.inflate(10, 5), 1)
                screen.blit(res_text, res_rect)
        
        # Display zoom overlay when zoomed in (for 3 seconds after zoom/pan)
        if zoom > 1 and pygame.time.get_ticks() - zoom_overlay_time < 3000:
            max_overlay_size = 480
            overlay_x = screen.get_width() - max_overlay_size - 80
            overlay_y = 80
            
            # Calculate aspect ratio and actual overlay size
            aspect_ratio = frame_size[0] / frame_size[1]
            if aspect_ratio > 1:
                overlay_w = max_overlay_size
                overlay_h = int(max_overlay_size / aspect_ratio)
            else:
                overlay_w = int(max_overlay_size * aspect_ratio)
                overlay_h = max_overlay_size
            
            # Green rectangle for full image
            pygame.draw.rect(screen, (0, 255, 0), (overlay_x, overlay_y, overlay_w, overlay_h), 6)
            
            # Red rectangle for zoom area
            zoom_w = frame_size[0] // zoom
            zoom_h = frame_size[1] // zoom
            center_x = frame_size[0] // 2 + pan_x
            center_y = frame_size[1] // 2 + pan_y
            
            # Scale to overlay coordinates
            scale_x = overlay_w / frame_size[0]
            scale_y = overlay_h / frame_size[1]
            
            red_w = int(zoom_w * scale_x)
            red_h = int(zoom_h * scale_y)
            red_x = overlay_x + int((center_x - zoom_w//2) * scale_x)
            red_y = overlay_y + int((center_y - zoom_h//2) * scale_y)
            
            pygame.draw.rect(screen, (255, 0, 0), (red_x, red_y, red_w, red_h), 6)
        
        # Display OCR overlay text
        if show_ocr_overlay and ocr_processor.text_boxes:
            zoom = zoom_levels[zoom_index]
            
            for x, y, w, h, text in ocr_processor.text_boxes:
                if zoom > 1:
                    # Calculate zoom region
                    center_x = frame_size[0] // 2 + pan_x
                    center_y = frame_size[1] // 2 + pan_y
                    zoom_w = frame_size[0] // zoom
                    zoom_h = frame_size[1] // zoom
                    # Clamp center to keep window within bounds
                    center_x = max(zoom_w // 2, min(frame_size[0] - zoom_w // 2, center_x))
                    center_y = max(zoom_h // 2, min(frame_size[1] - zoom_h // 2, center_y))
                    # Calculate zoom region bounds
                    zoom_x1 = center_x - zoom_w // 2
                    zoom_y1 = center_y - zoom_h // 2
                    zoom_x2 = zoom_x1 + zoom_w
                    zoom_y2 = zoom_y1 + zoom_h
                    
                    # Check if text box is within zoom region
                    if not (x + w > zoom_x1 and x < zoom_x2 and y + h > zoom_y1 and y < zoom_y2):
                        continue  # Skip text outside zoom area
                    
                    # Adjust coordinates relative to zoom region
                    rel_x = x - zoom_x1
                    rel_y = y - zoom_y1
                    # Scale to screen
                    scale_x = screen.get_width() / zoom_w
                    scale_y = screen.get_height() / zoom_h
                else:
                    # No zoom - use full frame
                    rel_x = x
                    rel_y = y
                    scale_x = screen.get_width() / frame_size[0]
                    scale_y = screen.get_height() / frame_size[1]
                
                text_x = int((rel_x + w//2) * scale_x)
                text_y = int((rel_y + h//2) * scale_y)
                
                # Scale font to fit bounding box
                scaled_w = int(w * scale_x)
                scaled_h = int(h * scale_y)
                if text:
                    font_size = scaled_h
                    for size in range(scaled_h, 8, -1):
                        font = pygame.font.Font(None, size)
                        text_surface = font.render(text, True, (0, 0, 0))
                        if text_surface.get_width() <= scaled_w and text_surface.get_height() <= scaled_h:
                            font_size = size
                            break
                    
                    # Draw white background with margin
                    font = pygame.font.Font(None, font_size)
                    text_surface = font.render(text, True, (0, 0, 0))
                    text_rect = text_surface.get_rect(center=(text_x, text_y))
                    margin = 3
                    bg_rect = text_rect.inflate(0, margin * 2)
                    pygame.draw.rect(screen, (255, 255, 255), bg_rect)
                    pygame.draw.rect(screen, (0, 0, 0), bg_rect, 1)
                    screen.blit(text_surface, text_rect)
        
        # Display OCR bounding boxes
        if show_ocr_boxes and pygame.time.get_ticks() - ocr_boxes_time < 5000:
            # Show bounding boxes
            for x, y, w, h, text in ocr_processor.text_boxes:
                # Scale box coordinates to screen size
                scale_x = screen.get_width() / frame_size[0]
                scale_y = screen.get_height() / frame_size[1]
                box_x = int(x * scale_x)
                box_y = int(y * scale_y)
                box_w = int(w * scale_x)
                box_h = int(h * scale_y)
                pygame.draw.rect(screen, (0, 255, 0), (box_x, box_y, box_w, box_h), 2)
        
        # Display status text
        if status_text and pygame.time.get_ticks() - status_time < 3000:
            font = pygame.font.Font(None, 48)
            text_surface = font.render(status_text, True, (255, 255, 255))
            text_rect = text_surface.get_rect(center=(screen.get_width()//2, screen.get_height()//2))
            pygame.draw.rect(screen, (0, 0, 0), text_rect.inflate(20, 10))
            pygame.draw.rect(screen, (255, 255, 255), text_rect.inflate(20, 10), 2)
            screen.blit(text_surface, text_rect)
        
        pygame.display.flip()
        clock.tick(60)  # Increase FPS cap
    
    # Save settings before exit
    try:
        camera_settings['maintain_aspect'] = maintain_aspect
        camera_settings['fill_viewport'] = fill_viewport
        camera_settings['zoom_index'] = zoom_index
        camera_settings['filter_index'] = current_filter_index
        camera_settings['filter_strengths'] = filter_strengths
        camera_settings['flip_index'] = flip_index
        saved_settings[str(current_camera)] = camera_settings
        save_settings(saved_settings)
    except Exception:
        pass
    
    try:
        frame_capture.stop()
    except Exception:
        pass
    
    try:
        device.close()
    except Exception:
        pass
    
    pygame.quit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Camera App')
    parser.add_argument('--windowed', action='store_true', help='Start in windowed mode instead of fullscreen')
    args = parser.parse_args()
    
    main(windowed=args.windowed)