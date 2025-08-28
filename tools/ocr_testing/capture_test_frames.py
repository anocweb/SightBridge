#!/usr/bin/env python3
from linuxpy.video.device import Device
import numpy as np
from PIL import Image
import io
import os
import pygame
import threading
import time

def capture_test_frames():
    # Create test_frames directory
    os.makedirs('test_frames', exist_ok=True)
    
    # Open camera
    device = Device('/dev/video0')
    device.open()
    
    # Set highest resolution
    resolutions = [(1920, 1080), (1280, 720), (1024, 768), (800, 600), (640, 480)]
    for width, height in resolutions:
        try:
            device.set_format(1, width=width, height=height, pixel_format='MJPG')
            print(f"Camera set to {width}x{height}")
            break
        except:
            continue
    
    # Initialize pygame for display
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption('Frame Capture - Press S to save, Q to quit')
    clock = pygame.time.Clock()
    
    print("Preview window opened. Press 'S' to save frame, 'Q' to quit")
    frame_count = 0
    running = True
    
    try:
        for frame in device:
            if not running:
                break
                
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False
                    elif event.key == pygame.K_s:
                        # Save current frame
                        img = Image.fromarray(frame_rgb)
                        filename = f'test_frames/frame_{frame_count:03d}.png'
                        img.save(filename)
                        print(f"Saved {filename}")
                        frame_count += 1
            
            # Convert frame to image
            frame_data = bytes(frame)
            try:
                img = Image.open(io.BytesIO(frame_data))
                frame_rgb = np.array(img)
            except:
                # Fallback for raw format
                fmt = device.get_format(1)
                frame_array = np.frombuffer(frame_data, dtype=np.uint8)
                if len(frame_array) >= fmt.width * fmt.height * 3:
                    frame_rgb = frame_array[:fmt.width * fmt.height * 3].reshape((fmt.height, fmt.width, 3))
                else:
                    continue
            
            # Display frame
            frame_surface = pygame.surfarray.make_surface(np.rot90(frame_rgb))
            frame_surface = pygame.transform.scale(frame_surface, (800, 600))
            screen.blit(frame_surface, (0, 0))
            pygame.display.flip()
            clock.tick(30)
            
    except KeyboardInterrupt:
        pass
    
    pygame.quit()
    device.close()
    print(f"Captured {frame_count} frames")

if __name__ == "__main__":
    capture_test_frames()