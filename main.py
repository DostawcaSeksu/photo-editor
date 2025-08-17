import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from perlin_noise import PerlinNoise
import random
import datetime
import os

def main():
    input_path = 'jet1.jpg'
    output_dir = 'processed_images'

    CONFIG = {'pixel_sort_enabled': True,
              'pixel_sort_line_probability': 0.35,
              'pixel_sort_threshold_min': 0.20,
              'pixel_sort_threshold_max': 0.80,
    
              'network_enabled': True,
              'node_count': 500,
              'hub_chance': 0.05,
              'connection_count': 400,
              'connection_color': (255, 255, 255),
              'glow_radius': 5,
    
              'disintegration_enabled': True,
              'sand_scale': 5000.0,
              'sand_threshold': 0.5,
              'sand_intensity': 0.1,
    
              'bloom_enabled': True,
              'bloom_threshold': 230,
              'bloom_radius': 5,
    
              'final_desaturation': 0.8,
              'final_contrast': 0.9}

    try:
        original_image = Image.open(input_path).convert('RGB')
    except FileNotFoundError:
        print(f'Error: file {input_path} not found.')
        return

    _apply_pixel_sort = lambda img: apply_pixel_sort(img, CONFIG)
    _apply_synaptic_network = lambda img: apply_synaptic_network(img, CONFIG)
    _apply_particle_disintegration = lambda img: apply_particle_disintegration(img, CONFIG)
    _apply_final_touches = lambda img: apply_final_touches(img, CONFIG)
    _apply_bloom = lambda img: apply_bloom(img, CONFIG)

    print('Application of pixel sorting...')
    processed_image = _apply_pixel_sort(original_image)

    print('Creating a complex synaptic network...')
    processed_image = _apply_synaptic_network(processed_image)

    print('Disintegration of image into particles with a smooth transition...')
    processed_image = _apply_particle_disintegration(processed_image)

    print('Dark color correction...')
    processed_image = _apply_final_touches(processed_image)
    
    print('Adding bloom...')
    processed_image = _apply_bloom(processed_image)
    
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_filename = f'{base_name}_processed_{timestamp}.png'
    output_path = os.path.join(output_dir, output_filename)
    
    os.makedirs(output_dir, exist_ok=True)
    
    processed_image.save(output_path)
    print(f'Processing complete! The result is saved in {output_path}')

def apply_pixel_sort(image, config):
    if not config['pixel_sort_enabled']:
        return image
        
    img_array = np.array(image)
    height, width, _ = img_array.shape
    
    for y in range(height):
        if random.random() > config['pixel_sort_line_probability']:
            continue

        row = img_array[y, :]
        hsv_row = cv2.cvtColor(np.uint8([row]), cv2.COLOR_RGB2HSV)[0]
        brightness = hsv_row[:, 2] / 255.0

        start_col = -1
        for x in range(width):
            if (config['pixel_sort_threshold_min'] < brightness[x] < config['pixel_sort_threshold_max']):
                if start_col == -1: start_col = x
            elif start_col != -1:
                segment = sorted(row[start_col:x], key=lambda p: p[0] + p[1] + p[2])
                row[start_col:x] = segment
                start_col = -1
        
        if start_col != -1:
            segment = sorted(row[start_col:width],
                             key=lambda p: p[0] + p[1] + p[2])
            row[start_col:width] = segment
            
    return Image.fromarray(img_array)

def apply_particle_disintegration(image, config):
    if not config['disintegration_enabled']:
        return image
        
    width, height = image.size
    img_array = np.array(image).astype(np.float32)

    noise_gen = PerlinNoise(octaves=6, seed=random.randint(1, 200))
    noise_map = np.zeros((height, width))
    for y in range(height):
        for x in range(width):
            noise_map[y][x] = noise_gen([x / config['sand_scale'],
                                         y / config['sand_scale']])
    
    noise_map = (noise_map - np.min(noise_map)) / (np.max(noise_map) - np.min(noise_map))

    threshold = config['sand_threshold']
    intensity_map = (noise_map - threshold) / (1.0 - threshold)
    intensity_map = np.clip(intensity_map, 0, 1)

    sand_noise = np.random.randn(height, width, 3) * 255 * config['sand_intensity']
    
    img_array += sand_noise * intensity_map[:, :, np.newaxis]
    img_array = np.clip(img_array, 0, 255)

    return Image.fromarray(img_array.astype(np.uint8))

def apply_synaptic_network(image, config):
    if not config['network_enabled']: return image
    img_cv_gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(img_cv_gray,
                                      config['node_count'],
                                      0.01, 10)
    if corners is None: return image
    nodes = [ (int(c[0][0]), int(c[0][1])) for c in corners ]
    network_layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(network_layer)
    for _ in range(config['connection_count']):
        p1, p2 = random.sample(nodes, 2)
        alpha = random.randint(30, 100)
        draw.line([p1, p2], fill=config['connection_color'] + (alpha,), width=1)
    for node in nodes:
        if random.random() < config['hub_chance']:
            r, alpha = random.randint(2, 4), random.randint(150, 255)
            draw.ellipse((node[0]-r, node[1]-r, node[0]+r, node[1]+r),
                         fill=config['connection_color'] + (alpha,))
        else:
            alpha = random.randint(100, 200)
            draw.point(node, fill=config['connection_color'] + (alpha,))
    if config['glow_radius'] > 0:
        glow_layer = network_layer.filter(ImageFilter.GaussianBlur(radius=config['glow_radius']))
        network_layer = ImageChops.add(network_layer, glow_layer)
    return Image.alpha_composite(image.convert('RGBA'),
                                 network_layer).convert('RGB')

def apply_final_touches(image, config):
    if config['final_desaturation'] > 0:
        grayscale = image.convert('L').convert('RGB')
        image = Image.blend(image, grayscale, config['final_desaturation'])
    if config['final_contrast'] != 1.0:
        img_array = np.array(image, dtype=np.float32)
        mean = np.mean(img_array)
        img_array = (img_array - mean) * config['final_contrast'] + mean
        img_array = np.clip(img_array, 0, 255)
        image = Image.fromarray(img_array.astype(np.uint8))
    return image

def apply_bloom(image, config):
    if not config['bloom_enabled']:
        return image

    grayscale = image.convert('L')
    bright_mask = grayscale.point(lambda p: 255 if p > config['bloom_threshold'] else 0)
    bright_parts = Image.composite(image, Image.new('RGB', image.size, (0,0,0)), bright_mask)
    glow = bright_parts.filter(ImageFilter.GaussianBlur(radius=config['bloom_radius']))

    return ImageChops.add(image, glow)

if __name__ == '__main__':
    main()