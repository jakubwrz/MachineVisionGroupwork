# Shared resistor helpers. Crop enhancement adapted from Jakub Wrzyszcz.
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageOps

COLORS = "black brown red orange yellow green blue violet grey white gold silver".split()

def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()

def crop_bounds(box, width, height, margin=0.12):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return (max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy))),
            min(width, int(np.ceil(x2 + dx))), min(height, int(np.ceil(y2 + dy))))

def yolo_line(cls, box, width, height):
    x1, y1, x2, y2 = box
    return f'{cls} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}'

def enhance_resistor_crop(bgr_crop):
    """
    Applies local CLAHE, mild saturation boost (Hue untouched), and unsharp masking
    strictly inside the cropped resistor body so colour bands are sharp and distinct for YOLO.
    """
    # 1. Local CLAHE on luminance to pull dark bands (Brown/Red/Blue/Black) out of shadow
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l_ch)
    contrast_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 2. Boost saturation by 25% without altering Hue
    hsv = cv2.cvtColor(contrast_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    s_boost = np.clip(s_ch.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
    vivid_bgr = cv2.cvtColor(cv2.merge([h_ch, s_boost, v_ch]), cv2.COLOR_HSV2BGR)

    # 3. Unsharp masking to sharpen vertical band edges
    blur = cv2.GaussianBlur(vivid_bgr, (0, 0), sigmaX=1.2)
    sharp_bgr = cv2.addWeighted(vivid_bgr, 1.4, blur, -0.4, 0)
    return sharp_bgr

USE_ENHANCEMENT = True

def enhance(rgb, enabled=True):
    if not enabled or not USE_ENHANCEMENT:
        return rgb
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(enhance_resistor_crop(bgr), cv2.COLOR_BGR2RGB)


def overlap(a, b):
    a, b = (np.asarray(item['polygon'], dtype=np.float32) for item in (a, b))
    area, _ = cv2.intersectConvexConvex(a, b)
    return area / max(1e-6, min(cv2.contourArea(a), cv2.contourArea(b)))

def common_bands(a, b):
    remaining = list(b)
    count = 0
    for band in a:
        hits = [overlap(band, other) for other in remaining]
        if hits and max(hits) >= .55:
            remaining.pop(int(np.argmax(hits)))
            count += 1
    return count

def orient(body):
    bands = [np.asarray(b['polygon']) for b in body['bands']]
    if len(bands) < 2:
        return
    centers = np.array([p.mean(axis=0) for p in bands])
    _, _, axes = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    axis = axes[0]
    cross = np.array([-axis[1], axis[0]])
    long_edges = []
    for p in bands:
        edges = np.roll(p, -1, axis=0) - p
        lengths = np.linalg.norm(edges, axis=1)
        edge = int(lengths.argmax())
        if lengths[edge] > 1.15 * lengths.min():
            long_edges.append(abs(edges[edge] @ cross) / lengths[edge])
    if not long_edges or np.median(long_edges) < .85:
        return
    points = np.concatenate(bands)
    along, across = points @ axis, points @ cross
    x1, y1, x2, y2 = body['box']
    width = np.ptp(across)
    padding = .09 * width
    lo, hi = along.min() - .32 * width, along.max() + .32 * width
    side_lo, side_hi = across.min() - padding, across.max() + padding
    # Recover extra end padding from the detector's bounds when its axis is nearly horizontal or vertical.
    dim = int(np.abs(axis).argmax())
    if abs(axis[dim]) > .88:
        rect = np.array([[x1, y1], [x2, y2]])
        lateral = sorted([side_lo * cross[dim], side_hi * cross[dim]])
        limits = sorted((rect[:, dim] - lateral) / axis[dim])
        lo = min(lo, max(limits[0], lo - .65 * width))
        hi = max(hi, min(limits[1], hi + .65 * width))
    body['polygon'] = [(u * axis + v * cross).tolist()
                       for u, v in [(lo, side_lo), (hi, side_lo), (hi, side_hi), (lo, side_hi)]]

def refine(bodies):
    kept = []
    for body in sorted(bodies, key=lambda item: item['confidence'], reverse=True):
        duplicate = next((other for other in kept
                          if common_bands(body['bands'], other['bands']) >= 2), None)
        if duplicate is None:
            kept.append(body)
        else:
            duplicate['bands'] += body['bands']
    for body in kept:
        bands = []
        for candidate in sorted(body['bands'], key=lambda item: item['confidence'], reverse=True):
            if not any(overlap(candidate, other) >= .60 for other in bands):
                bands.append(candidate)
        body['bands'] = bands
        orient(body)
    return kept

def detect(image, body_model, band_model, body_conf=.25, band_conf=.25, imgsz=960,
           use_enhance=True, device='0', max_bodies=None, use_rectify=False,
           band_agnostic_nms=False, band_iou=.7, band_imgsz=None):
    """Return one record for each detected resistor and its bands.

    Both models predict on BGR arrays. The returned boxes and polygons use
    coordinates in the original image, so the renderer can draw them directly.
    """
    if use_rectify:
        raise ValueError('Rectification is not supported with oriented band predictions')

    height, width = image.shape[:2]
    body_result = body_model.predict(
        source=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        conf=body_conf, iou=.5, imgsz=imgsz, device=device, verbose=False,
    )[0]

    resistors = []
    for index, body in enumerate(body_result.boxes):
        if max_bodies is not None and index >= max_bodies:
            break
        body_box = body.xyxy[0].cpu().tolist()
        left, top, right, bottom = crop_bounds(body_box, width, height)
        if right <= left or bottom <= top:
            continue

        # First crop the resistor. Then apply the enhancement selected by the caller.
        crop = enhance(image[top:bottom, left:right], use_enhance)
        band_result = band_model.predict(
            source=cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
            conf=band_conf, iou=band_iou, agnostic_nms=band_agnostic_nms,
            imgsz=band_imgsz or imgsz, device=device, verbose=False,
        )[0]
        if band_result.obb is None:
            raise ValueError('Band weights must be an oriented bounding box model')

        resistors.append(dict(
            box=body_box,
            confidence=float(body.conf[0]),
            bands=bands_in_image_coordinates(band_result.obb, left, top),
            rectification=None,  # Retained in the prediction JSON for existing readers.
        ))
    # Merge repeated bodies, suppress overlapping bands, and estimate body orientation.
    return refine(resistors)

def bands_in_image_coordinates(oriented_boxes, left, top):
    """Shift each predicted band from crop coordinates back to the full image."""
    bands = []
    for prediction in oriented_boxes:
        color_id = int(prediction.cls[0])
        if color_id >= len(COLORS):
            raise ValueError('Band model class IDs do not match expected colour list')
        corners = prediction.xyxyxyxy[0].cpu().numpy()
        x_min, y_min = map(float, corners.min(axis=0))
        x_max, y_max = map(float, corners.max(axis=0))
        if x_min >= x_max or y_min >= y_max:
            continue
        bands.append(dict(
            color=COLORS[color_id],
            confidence=float(prediction.conf[0]),
            box=[x_min + left, y_min + top, x_max + left, y_max + top],
            polygon=[[float(x + left), float(y + top)] for x, y in corners],
        ))
    return bands

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0

def match_bodies(gt,pred,threshold=.5):
    if not gt or not pred: return []
    overlaps=[[iou(a['box'],b['box']) for b in pred] for a in gt]
    owner={}
    def assign(i,seen):
        candidates=sorted(range(len(pred)),key=lambda j:overlaps[i][j],reverse=True)
        for j in candidates:
            if overlaps[i][j] < threshold or j in seen: continue
            seen.add(j)
            if j not in owner or assign(owner[j],seen): owner[j]=i; return True
        return False
    for i in range(len(gt)): assign(i,set())
    return sorted((i,j) for j,i in owner.items())
