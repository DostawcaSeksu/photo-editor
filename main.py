import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from perlin_noise import PerlinNoise
import random
import datetime
import os
import math

def main():
    input_path = 'jet2.jpg'
    output_dir = 'processed_images'

    CONFIG = {
        # Pixel Sorting
        'pixel_sort_enabled': True,
        'pixel_sort_line_probability': 0.15,
        'pixel_sort_threshold_min': 0.2,
        'pixel_sort_threshold_max': 0.8,
        'vertical_sort_enabled': True,

        # Datamoshing
        'datamosh_enabled': True,
        'datamosh_block_size': 16,
        'datamosh_swap_probability': 0.02,

        # Synaptic network & Corrosion
        'network_enabled': True,
        'use_curved_connections': True,
        'node_count': 400,
        'hub_chance': 0.05,
        'connection_count': 350,
        'connection_color': (255, 255, 255),
        'glow_radius': 5,
        'synapse_corrosion_enabled': True,
        'corrosion_strength': 2.0,

        # Particle decay
        'disintegration_enabled': True,
        'sand_scale': 3000.0,
        'sand_threshold': 0.6,
        'sand_intensity': 0.4,

        # Chromatic Depth of Field
        'chromatic_depth_enabled': True,
        'chromatic_depth_colors': 20,
        'chromatic_depth_max_blur': 8,
        'chromatic_depth_focus_percent': 0.95,

        # Bloom
        'bloom_enabled': True,
        'bloom_threshold': 220,
        'bloom_radius': 5,

        # Cinematic Post-Processing
        'vignette_enabled': True,
        'vignette_strength': 0.4,
        'split_toning_enabled': True,
        'shadow_tint': (0.0, 0.05, 0.3),
        'highlight_tint': (0.3, 0.0, 0.0),
        'final_desaturation': 0.2,
    }

    try:
        original_image = Image.open(input_path).convert('RGB')
    except FileNotFoundError:
        print(f'Error: file {input_path} not found.')
        return

    _apply_pixel_sort = lambda img: apply_pixel_sort(img, CONFIG)
    _apply_vertical_pixel_sort = lambda img: apply_vertical_pixel_sort(img, CONFIG)
    _apply_datamosh = lambda img: apply_datamosh(img, CONFIG)
    _apply_synaptic_network = lambda img: apply_synaptic_network(img, CONFIG)
    _apply_particle_disintegration = lambda img, corrosion_map: apply_particle_disintegration(img, CONFIG, corrosion_map)
    _apply_chromatic_depth = lambda img: apply_chromatic_depth(img, CONFIG)
    _apply_bloom = lambda img: apply_bloom(img, CONFIG)
    _apply_cinematic_finishing = lambda img: apply_cinematic_finishing(img, CONFIG)

    print('Applying horizontal pixel sorting...')
    processed_image = _apply_pixel_sort(original_image)

    print('Applying vertical pixel sorting...')
    processed_image = _apply_vertical_pixel_sort(processed_image)

    print('Applying datamoshing...')
    processed_image = _apply_datamosh(processed_image)

    print('Creating a complex synaptic network...')
    network_image, network_mask = _apply_synaptic_network(processed_image)

    print('Disintegration of image into particles...')
    processed_image = _apply_particle_disintegration(network_image, network_mask)
    
    print('Applying chromatic depth of field...')
    processed_image = _apply_chromatic_depth(processed_image)
    print('Adding bloom...')
    processed_image = _apply_bloom(processed_image)
    
    print('Applying cinematic finishing...')
    processed_image = _apply_cinematic_finishing(processed_image)
    
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_filename = f'{base_name}_processed_{timestamp}.png'
    output_path = os.path.join(output_dir, output_filename)
    
    os.makedirs(output_dir, exist_ok=True)
    processed_image.save(output_path)
    print(f'Processing complete! The result is saved in {output_path}')

def apply_vertical_pixel_sort(image, config):
    if not config.get('vertical_sort_enabled', False):
        return image
    img_array = np.array(image).transpose(1, 0, 2)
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
                segment = sorted(row[start_col:x], key=lambda p: sum(p))
                row[start_col:x] = segment
                start_col = -1
        if start_col != -1:
            segment = sorted(row[start_col:width], key=lambda p: sum(p))
            row[start_col:width] = segment
    return Image.fromarray(img_array.transpose(1, 0, 2))

def apply_datamosh(image, config):
    if not config.get('datamosh_enabled', False):
        return image
    
    img_array = np.array(image)
    height, width, _ = img_array.shape
    block_size = config['datamosh_block_size']
    
    block_coords = []
    for y in range(0, height - block_size, block_size):
        for x in range(0, width - block_size, block_size):
            block_coords.append((y, x))
            
    for y, x in block_coords:
        if random.random() < config['datamosh_swap_probability']:
            rand_y, rand_x = random.choice(block_coords)
            
            source_block = img_array[y:y+block_size,
                                     x:x+block_size].copy()
            img_array[y:y+block_size, x:x+block_size] = img_array[rand_y:rand_y+block_size,
                                                                  rand_x:rand_x+block_size]
            img_array[rand_y:rand_y+block_size,
                      rand_x:rand_x+block_size] = source_block

    return Image.fromarray(img_array)

def apply_synaptic_network(image, config):
    if not config['network_enabled']: 
        return image, None
        
    img_cv_gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(img_cv_gray, config['node_count'], 0.01, 10)
    if corners is None: return image, None
    nodes = [ (int(c[0][0]), int(c[0][1])) for c in corners ]
    
    network_layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
    corrosion_mask_layer = Image.new('L', image.size, 0)
    
    draw_network = ImageDraw.Draw(network_layer)
    draw_corrosion = ImageDraw.Draw(corrosion_mask_layer)

    for _ in range(config['connection_count']):
        p1, p2 = random.sample(nodes, 2)
        alpha = random.randint(30, 100)
        color = config['connection_color'] + (alpha,)
        
        if config.get('use_curved_connections', False):
            path = get_curved_path(p1, p2)
            draw_network.line(path, fill=color, width=1)
            draw_corrosion.line(path, fill=255, width=2)
        else:
            draw_network.line([p1, p2], fill=color, width=1)
            draw_corrosion.line([p1, p2], fill=255, width=2)

    for node in nodes:
        if random.random() < config['hub_chance']:
            r, alpha = random.randint(2, 4), random.randint(150, 255)
            draw_network.ellipse((node[0]-r, node[1]-r, node[0]+r, node[1]+r), fill=config['connection_color'] + (alpha,))
        else:
            alpha = random.randint(100, 200)
            draw_network.point(node, fill=config['connection_color'] + (alpha,))

    if config['glow_radius'] > 0:
        network_layer = ImageChops.add(network_layer, network_layer.filter(ImageFilter.GaussianBlur(radius=config['glow_radius'])))
    
    final_image = Image.alpha_composite(image.convert('RGBA'), network_layer).convert('RGB')
    
    return final_image, corrosion_mask_layer

def apply_particle_disintegration(image, config, corrosion_map):
    if not config['disintegration_enabled']:
        return image
    width, height = image.size
    img_array = np.array(image).astype(np.float32)

    noise_gen = PerlinNoise(octaves=6, seed=random.randint(1, 200))
    noise_map = np.zeros((height, width))
    for y in range(height):
        for x in range(width):
            noise_map[y][x] = noise_gen([x / config['sand_scale'], y / config['sand_scale']])
    noise_map = (noise_map - np.min(noise_map)) / (np.max(noise_map) - np.min(noise_map))

    if corrosion_map and config.get('synapse_corrosion_enabled', False):
        corrosion_map = corrosion_map.filter(ImageFilter.GaussianBlur(radius=10))
        corrosion_array = np.array(corrosion_map) / 255.0
        noise_map += corrosion_array * config['corrosion_strength']
        noise_map = (noise_map - np.min(noise_map)) / (np.max(noise_map) - np.min(noise_map))

    threshold = config['sand_threshold']
    intensity_map = np.clip((noise_map - threshold) / (1.0 - threshold), 0, 1)
    sand_noise = np.random.randn(height, width, 3) * 255 * config['sand_intensity']
    img_array += sand_noise * intensity_map[:, :, np.newaxis]
    return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

def apply_chromatic_depth(image, config):
    if not config.get('chromatic_depth_enabled', False):
        return image
    
    img_array = np.array(image)
    pixels = img_array.reshape(-1, 3).astype(np.float32)
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, config['chromatic_depth_colors'], None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    label_counts = np.bincount(labels.flatten())
    total_pixels = len(labels)
    focus_threshold = int(total_pixels * (1.0 - config['chromatic_depth_focus_percent']))
    
    blur_map = np.zeros(labels.shape, dtype=np.float32)
    for i, count in enumerate(label_counts):
        if count < focus_threshold:
            rarity = 1.0 - (count / focus_threshold)
            blur_map[labels == i] = rarity
    
    blur_map = blur_map.reshape(image.height, image.width)
    
    blur_stack = [image]
    num_blur_steps = 4
    for i in range(1, num_blur_steps + 1):
        radius = (config['chromatic_depth_max_blur'] / num_blur_steps) * i
        blur_stack.append(image.filter(ImageFilter.GaussianBlur(radius=radius)))
    
    final_array = np.zeros_like(img_array)
    for i in range(num_blur_steps):
        lower_bound = i / num_blur_steps
        upper_bound = (i + 1) / num_blur_steps
        mask = (blur_map > lower_bound) & (blur_map <= upper_bound)
        final_array[mask] = np.array(blur_stack[i + 1])[mask]
    
    mask_unblurred = blur_map == 0
    final_array[mask_unblurred] = img_array[mask_unblurred]
    
    return Image.fromarray(final_array)

def apply_cinematic_finishing(image, config):
    img_array = np.array(image, dtype=np.float32)

    if config.get('split_toning_enabled', False):
        grayscale_map = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
        shadow_map = 1.0 - np.clip(grayscale_map * 2, 0, 1)
        highlight_map = np.clip((grayscale_map - 0.5) * 2, 0, 1)
        shadow_color = np.array(config['shadow_tint']) * 255
        highlight_color = np.array(config['highlight_tint']) * 255
        img_array += shadow_color * shadow_map[:, :, np.newaxis]
        img_array += highlight_color * highlight_map[:, :, np.newaxis]

    if config.get('vignette_enabled', False):
        height, width, _ = img_array.shape
        x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
        d = np.sqrt(x*x + y*y)
        vignette_map = 1 - (d * config['vignette_strength'])
        img_array *= vignette_map[:, :, np.newaxis]

    final_image = Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    if config.get('final_desaturation', 0) > 0:
        grayscale = final_image.convert('L').convert('RGB')
        final_image = Image.blend(final_image, grayscale, config['final_desaturation'])
        
    return final_image

def get_curved_path(p1, p2, bend_factor=0.5, segments=20):
    mid_point = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    normal = (p1[1] - p2[1], p2[0] - p1[0])
    control_point = (mid_point[0] + normal[0] * bend_factor * (random.random() - 0.5), mid_point[1] + normal[1] * bend_factor * (random.random() - 0.5))
    path = []
    for i in range(segments + 1):
        t = i / segments
        x = (1 - t)**2 * p1[0] + 2 * (1 - t) * t * control_point[0] + t**2 * p2[0]
        y = (1 - t)**2 * p1[1] + 2 * (1 - t) * t * control_point[1] + t**2 * p2[1]
        path.append((x, y))
    return path

def apply_pixel_sort(image, config):
    if not config['pixel_sort_enabled']: return image
    img_array = np.array(image)
    height, width, _ = img_array.shape
    for y in range(height):
        if random.random() > config['pixel_sort_line_probability']: continue
        row = img_array[y, :]
        hsv_row = cv2.cvtColor(np.uint8([row]), cv2.COLOR_RGB2HSV)[0]
        brightness = hsv_row[:, 2] / 255.0
        start_col = -1
        for x in range(width):
            if (config['pixel_sort_threshold_min'] < brightness[x] < config['pixel_sort_threshold_max']):
                if start_col == -1: start_col = x
            elif start_col != -1:
                segment = sorted(row[start_col:x], key=lambda p: sum(p))
                row[start_col:x] = segment
                start_col = -1
        if start_col != -1:
            segment = sorted(row[start_col:width], key=lambda p: sum(p))
            row[start_col:width] = segment
    return Image.fromarray(img_array)

def apply_bloom(image, config):
    if not config['bloom_enabled']: return image
    grayscale = image.convert('L')
    bright_mask = grayscale.point(lambda p: 255 if p > config['bloom_threshold'] else 0)
    bright_parts = Image.composite(image, Image.new('RGB', image.size, (0,0,0)), bright_mask)
    glow = bright_parts.filter(ImageFilter.GaussianBlur(radius=config['bloom_radius']))
    return ImageChops.add(image, glow)

if __name__ == '__main__':
    main()