"""Subject detection, multiscale edge measurements and conservative JPG adjustments."""
from __future__ import annotations

import math

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


AIR_SCENES = {"飞行／固定翼", "多机飞行／编队", "飞行／直升机", "飞行／特效"}
AIRBORNE_SCENES = AIR_SCENES | {"飞行／天空航空", "多机飞行／天空航空"}
EMPTY_SKY = "天空空镜"
UNREADABLE_AIRCRAFT = "主体虚化不可辨认"
SHARP_SMOKE = "彩烟与飞机均清楚"
SMOKE_REVIEW = "彩烟可见·飞机待复核"


class SceneModel:
    def __init__(self, session, prototypes):
        self.session = session
        self.labels = list(prototypes)
        self.vectors = np.array(list(prototypes.values()), dtype=np.float32)

    def classify(self, image):
        preview = ImageOps.fit(Image.fromarray(image), (256, 256), Image.Resampling.BILINEAR)
        tensor = np.ascontiguousarray(np.asarray(preview).transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        vector = self.session.run(None, {"pixel_values": tensor})[0][0]
        similarities = self.vectors @ (vector / max(1e-6, np.linalg.norm(vector)))
        best, second = np.argsort(-similarities)[:2]
        return self.labels[best], float(similarities[best]), float(similarities[best] - similarities[second])

def clip(value, low=0., high=1.):
    return float(np.clip(value, low, high))


def resize_to(array, limit):
    height, width = array.shape[:2]
    scale = min(1., limit / max(width, height))
    if scale == 1:
        return array
    return cv.resize(array, (round(width * scale), round(height * scale)), interpolation=cv.INTER_AREA)


def normalized(array):
    vector = np.asarray(array, dtype=np.float32).ravel()
    return (vector / max(1e-6, np.linalg.norm(vector))).round(5).tolist()


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return max(0, right - left) * max(0, bottom - top)


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def bounds(box, w, h):
    x1, y1, x2, y2 = box
    return (max(0, min(w - 1, round(x1))), max(0, min(h - 1, round(y1))),
            max(1, min(w, round(x2))), max(1, min(h, round(y2))))


def detect(session, image, region=None):
    if session is None:
        return []
    h0, w0 = image.shape[:2]
    ox, oy, ex, ey = region or (0, 0, w0, h0)
    view = image[oy:ey, ox:ex]
    h, w = view.shape[:2]
    gain = 640 / max(h, w)
    dw, dh = round(w * gain), round(h * gain)
    dx, dy = (640 - dw) // 2, (640 - dh) // 2
    batch = np.full((640, 640, 3), 114, dtype=np.uint8)
    batch[dy:dy + dh, dx:dx + dw] = cv.resize(view, (dw, dh), interpolation=cv.INTER_LINEAR)
    tensor = np.ascontiguousarray(batch.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
    prediction = session.run(None, {session.get_inputs()[0].name: tensor})[0][0].T
    cls = prediction[:, 4:].argmax(axis=1)
    probabilities = prediction[np.arange(len(cls)), 4 + cls]
    kept = []
    for category, minimum in ((4, .17), (8, .21), (0, .42), (2, .35), (7, .35)):
        indices = np.flatnonzero((cls == category) & (probabilities >= minimum))
        boxes, scores = [], []
        for i in indices:
            cx, cy, bw, bh = prediction[i, :4]
            box = bounds(((cx - bw / 2 - dx) / gain + ox, (cy - bh / 2 - dy) / gain + oy,
                          (cx + bw / 2 - dx) / gain + ox, (cy + bh / 2 - dy) / gain + oy), w0, h0)
            if box[2] - box[0] >= 9 and box[3] - box[1] >= 6:
                boxes.append(box)
                scores.append(float(probabilities[i]))
        if not boxes:
            continue
        rectangles = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]
        picked = cv.dnn.NMSBoxes(rectangles, scores, minimum, .44)
        kept += [(boxes[i], category, scores[i]) for i in picked]
    return kept


def sky_proposals(image):
    """Find coherent foreground shapes against a smooth or low-texture sky."""
    small = resize_to(image, 640)
    h, w = small.shape[:2]
    lab = cv.cvtColor(small, cv.COLOR_RGB2LAB).astype(np.float32)
    gray = lab[:, :, 0]
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3) / 8
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3) / 8
    grad = cv.magnitude(gx, gy)
    hsv = cv.cvtColor(small, cv.COLOR_RGB2HSV)
    blue = ((hsv[:, :, 0] >= 82) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 15)
            & (hsv[:, :, 2] >= 100))
    upper = np.s_[:max(1, int(h * .66)), :]
    smooth = float(np.mean(grad[upper] < 3.0))
    side = np.concatenate((grad[:int(.72 * h), :max(1, w // 12)].ravel(),
                           grad[:int(.72 * h), -max(1, w // 12):].ravel()))
    empty_edge = float(np.mean(side < 2.6))
    sky = (smooth > .82 and empty_edge > .86) or (float(np.mean(blue[upper])) > .58 and smooth > .69)
    if not sky:
        return False, []

    baseline = cv.GaussianBlur(lab, (0, 0), max(5., w * .037))
    delta = lab - baseline
    contrast = np.sqrt(delta[:, :, 0] ** 2 + 2.5 * delta[:, :, 1] ** 2 + 2.5 * delta[:, :, 2] ** 2)
    sky_level = np.median(lab[:, :max(1, w // 9)], axis=1)
    darker_than_sky = sky_level[:, None, 0] - gray
    active = ((contrast > max(13, np.percentile(contrast, 77))) &
              ((grad > 4.2) | (darker_than_sky > 27)))
    # Suppress horizon structure but keep low-flying objects separated from the horizon.
    ground_rows = np.flatnonzero((np.mean(grad > 6, axis=1) > .34) & (np.arange(h) > .60 * h))
    if len(ground_rows):
        active[ground_rows[0]:] = False
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(active.astype(np.uint8), cv.MORPH_CLOSE, kernel)
    mask = cv.dilate(mask, kernel, iterations=1)
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    result = []
    scale = image.shape[1] / w
    for label in range(1, n):
        x, y, bw, bh, pixels = stats[label]
        fraction = bw * bh / (w * h)
        if bw < 8 or bh < 5 or pixels < 24 or not .00012 <= fraction <= .71:
            continue
        if max(bw, bh) / min(bw, bh) > 13:
            continue
        local = labels[y:y + bh, x:x + bw] == label
        strengths = grad[y:y + bh, x:x + bw][local]
        if not len(strengths) or np.percentile(strengths, 86) < 7:
            continue
        edge = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        central = 1 - .82 * min(.8, math.hypot(cx - .50, cy - .47))
        solidity = min(1., pixels / (bw * bh) * 1.7)
        contrast_strength = min(1.2, np.percentile(strengths, 84) / 17)
        rank = pixels ** .53 * central * solidity * contrast_strength / (1 + .58 * edge)
        if y > .84 * h or (edge and bw > .60 * w and cy > .70):
            rank *= .15
        box = bounds(((x - 2) * scale, (y - 2) * scale, (x + bw + 2) * scale, (y + bh + 2) * scale),
                     image.shape[1], image.shape[0])
        result.append((rank, box, edge))
    return True, sorted(result, reverse=True)


def locate(image, session, hint, strength, margin):
    w, h = image.shape[1], image.shape[0]
    sky, candidates = sky_proposals(image)
    detected = detect(session, image)
    semantic_air = hint in AIR_SCENES and strength >= .22
    semantic_ground = hint and hint not in AIR_SCENES and hint != "低细节天空／待辨认" and margin >= .015
    if semantic_ground:
        sky = False
    main = [(b, c, p) for b, c, p in detected if c in (4, 8)]

    def bottom_obstruction(box):
        x1, y1, x2, y2 = box
        return x2 - x1 > .65 * w and y2 > .98 * h and y1 > .46 * h

    if semantic_air:
        useful = [(b, c, p) for b, c, p in main if c == 4 and not bottom_obstruction(b)]
        if useful or hint in {"飞行／特效", "多机飞行／编队"}:
            main = useful
            candidates = [(rank,b,edge) for rank,b,edge in candidates if not bottom_obstruction(b)]
    if (sky or semantic_air) and candidates and (not main or max(p for _, _, p in main) < .43):
        _, proposal, _ = candidates[0]
        px1, py1, px2, py2 = proposal
        cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
        size = min(min(w, h), max(.30 * min(w, h), 2.3 * max(px2 - px1, py2 - py1)))
        left, top = clip(cx - size / 2, 0, w - size), clip(cy - size / 2, 0, h - size)
        crop = bounds((left, top, left + size, top + size), w, h)
        if area(crop) < w * h * .63:
            main.extend((b, c, p * .95) for b, c, p in detect(session, image, crop)
                        if c in (4, 8) and not bottom_obstruction(b) and overlap(b, proposal) > .08 * min(area(b), area(proposal)))
    if main:
        def priority(detection):
            box, category, score = detection
            prominence = math.sqrt(area(box) / (w * h))
            return score + .36 * prominence + (.13 if sky and category == 4 else 0)
        box, cls, probability = max(main, key=priority)
        if cls == 4:
            scene = "飞行／天空航空" if (sky or semantic_air) else "地面／低空航空"
        else:
            scene = "船舶／水面"
        confidence = clip(.42 + .58 * probability)
        if probability < .30 and sky and candidates:
            support = max(overlap(box, b) / max(1, min(area(b), area(box))) for _, b, _ in candidates[:4])
            confidence = min(.63, confidence + .06 * support)
        # Combine disjoint aircraft for shot coverage while measuring detail on one aircraft.
        partners = [b for b, c, p in main if c == cls == 4 and p >= .31
                    and .2 <= area(b) / area(box) <= 4.5 and not overlap(box, b)]
        layout = box
        if partners:
            boxes = [box] + partners
            layout = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes))
            if sky:
                scene = "多机飞行／天空航空"
        return box, layout, scene, "YOLO11n", confidence, sky

    if (sky or semantic_air) and candidates:
        rank, box, edge = candidates[0]
        x1, y1, x2, y2 = box
        relative = area(box) / (w * h)
        # Penalize full-width structures and tiny specks. Give uncertain cases review priority.
        confidence = clip(.49 + .13 * min(1, rank / 23) + .05 * (relative > .008)
                          - .06 * bool(edge), .42, .67)
        if x2 - x1 > .75 * w and y2 > .72 * h:
            confidence = min(confidence, .49)
        layout = box
        companions = [b for rank2, b, edge2 in candidates[1:8] if rank2 >= .49 * rank and not edge2
                      and .20 <= area(b) / area(box) <= 3.5
                      and abs((b[1] + b[3] - y1 - y2) / 2) <= .37 * h]
        if companions:
            layouts = [box] + companions
            layout = (min(b[0] for b in layouts), min(b[1] for b in layouts),
                      max(b[2] for b in layouts), max(b[3] for b in layouts))
        return box, layout, "天空活动／待辨认", "天空前景", confidence, True

    support = max((d for d in detected if d[1] in (0,2,7)),
                  key=lambda d: d[2] * math.sqrt(area(d[0])), default=None)
    if support and area(support[0]) >= .032 * w * h and not sky:
        box, category, score = support
        if category in (0, 2, 7) and score >= .48:
            people = [other for other, cls, prob in detected if cls == category and prob > .50
                      and .40 <= area(other) / area(box) <= 1.6 and other != box
                      and abs(other[3] - box[3]) < .15 * h]
            combined = [box] + people
            layout = (min(b[0] for b in combined), min(b[1] for b in combined),
                      max(b[2] for b in combined), max(b[3] for b in combined))
            return box, layout, "现场人物／地面车辆", "YOLO11n 现场物体", .48 + .25 * score, False

    box = bounds((.20 * w, .18 * h, .80 * w, .82 * h), w, h)
    return box, box, "其他场景／待辨认", "中心参考区", .38, sky


def gradients(gray):
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3) / 8
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3) / 8
    return gx, gy, cv.magnitude(gx, gy)


def smoke_trails(image, airframe=None):
    """Find elongated color deviations from the sky and measure texture in the plume."""
    small = resize_to(image, 960)
    h, w = small.shape[:2]
    lightness, a, b = cv.split(cv.cvtColor(small, cv.COLOR_RGB2LAB).astype(np.float32))
    row_a = np.median(a, axis=1)[:, None]
    row_b = np.median(b, axis=1)[:, None]
    red = (a >= 139) & (a - row_a >= 7)
    yellow = (b >= 139) & (b - row_b >= 7) & (a >= 122)
    blue = (b <= 113) & (row_b - b >= 7)
    highpass = [channel - cv.GaussianBlur(channel, (0, 0), 2.2) for channel in (lightness, a, b)]
    texture = np.sqrt(highpass[0] ** 2 + .55 * highpass[1] ** 2 + .55 * highpass[2] ** 2)
    _, _, light_edge = gradients(lightness)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    eligible = (lightness > 35) & (lightness < 244)
    if airframe:
        sx, sy = w / image.shape[1], h / image.shape[0]
        x, y, right, bottom = airframe
        pad = max(3, round(.06 * max((right - x) * sx, (bottom - y) * sy)))
        x1, y1, x2, y2 = bounds((x*sx-pad, y*sy-pad, right*sx+pad, bottom*sy+pad), w, h)
        eligible[y1:y2, x1:x2] = False
    trails = []
    for color in (red, yellow, blue):
        colored = color & eligible
        mask = cv.morphologyEx(colored.astype(np.uint8), cv.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        for label in range(1, count):
            x, y, width, height, pixels = stats[label]
            if not .0018 <= pixels / (w * h) <= .34 or max(width, height) < .12 * w:
                continue
            region = np.s_[y:y+height, x:x+width]
            local = (labels[region] == label) & colored[region]
            yy, xx = np.nonzero(local)
            if len(yy) < .0016 * w * h:
                continue
            coords = np.column_stack((xx + x, yy + y))
            center = coords.mean(axis=0)
            eigenvalues, eigenvectors = np.linalg.eigh(np.cov(coords, rowvar=False))
            elongation = math.sqrt(eigenvalues[1] / max(1., eigenvalues[0]))
            if elongation < 2.05:
                continue
            axis = eigenvectors[:, 1]
            projected = (coords - center) @ axis
            lo, hi = np.quantile(projected, [.015, .985])
            if hi - lo < .10 * w or (center[1] > .68 * h and y+height > .99 * h):
                continue
            # An interior mask measures turbulence and layering separately from hull edges.
            interior = cv.erode(local.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if np.count_nonzero(interior) < 80:
                interior = local
            fine = float(np.quantile(texture[region][interior], .89))
            outline = float(np.quantile(light_edge[region][local], .88))
            score = round(100 * (.78 * clip((fine - .8) / 4.2) + .22 * clip((outline - 2.) / 10.)), 1)
            ends = [coords[projected <= lo].mean(axis=0), coords[projected >= hi].mean(axis=0)]
            scale = np.array([image.shape[1] / w, image.shape[0] / h])
            trails.append((score, pixels, [tuple(end * scale) for end in ends]))
    return sorted(trails, key=lambda trail: (trail[0], trail[1]), reverse=True)


def aircraft_near_trails(image, model, trails):
    """Give an obscured or tiny aircraft an extra detection pass near plume tips."""
    if not model or not trails or trails[0][0] < 22:
        return None
    h, w = image.shape[:2]
    side = int(.25 * min(h, w))
    if side < 64:
        return None
    search = []
    for _, _, ends in trails[:3]:
        for tx, ty in ends:
            if not (.035 * w < tx < .965 * w and .035 * h < ty < .965 * h):
                continue
            if all(math.hypot(tx - x, ty - y) > .42 * side for x, y in search):
                search.append((tx, ty))
    options = []
    for tx, ty in search[:5]:
        x, y = round(clip(tx - side / 2, 0, w - side)), round(clip(ty - side / 2, 0, h - side))
        for box, category, probability in detect(model, image, (x, y, x+side, y+side)):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            distance = math.hypot(cx - tx, cy - ty) / side
            if category == 4 and probability >= .32 and distance <= .43:
                options.append((probability - .4 * distance, probability, box))
    return max(options, default=None)


def sky_blur_blob(gray):
    """Seek a compact soft mark for the detail crop when a sky view has no aircraft box."""
    small = resize_to(gray, 640)
    h, w = small.shape
    signal = cv.GaussianBlur(small, (0, 0), 12) - cv.GaussianBlur(small, (0, 0), 2)
    threshold = max(3.2, float(np.quantile(signal, .98)) + 1.0)
    count, labels, stats, _ = cv.connectedComponentsWithStats((signal > threshold).astype(np.uint8))
    marks = []
    for label in range(1, count):
        x, y, width, height, pixels = stats[label]
        if not (4 <= width <= .12*w and 4 <= height <= .16*h and pixels >= 14):
            continue
        if max(width, height) > 2.6 * min(width, height) or pixels < .40 * width * height:
            continue
        if not (.10*w < x and x+width < .90*w and .12*h < y and y+height < .80*h):
            continue
        region = signal[y:y+height, x:x+width]
        peak = float(region[labels[y:y+height, x:x+width] == label].max())
        marks.append((peak, (x + width / 2) * gray.shape[1] / w, (y + height / 2) * gray.shape[0] / h))
    return max(marks, default=None)


def airframe_edge_profile(gray, rgb, exclude_color=False):
    """Separate the thickness of projected edges from their absolute contrast."""
    fine = gradients(cv.GaussianBlur(gray, (0, 0), .75))[2]
    coarse = gradients(cv.GaussianBlur(gray, (0, 0), 3.8))[2]
    if exclude_color:
        light, a, b = cv.split(cv.cvtColor(rgb, cv.COLOR_RGB2LAB))
        colored = (light > 38) & ((a >= 140) | (b >= 140) | (b <= 111))
        neutral = ~cv.dilate(colored.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if np.count_nonzero(neutral) >= max(40, .20 * neutral.size):
            fine, coarse = fine[neutral], coarse[neutral]
        else:
            return 0., 0.
    peak = float(np.quantile(fine, .99))
    spread = float(np.quantile(coarse, .99))
    return peak, peak / max(.1, spread)


def patches(gray, size):
    h, w = gray.shape
    stride = max(8, size // 2)
    xs = list(dict.fromkeys([*range(0, max(1, w - size + 1), stride), max(0, w - size)]))
    ys = list(dict.fromkeys([*range(0, max(1, h - size + 1), stride), max(0, h - size)]))
    gx, gy, grad = gradients(gray)
    candidates = []
    for y in ys:
        for x in xs:
            patch = grad[y:y+size, x:x+size]
            # A sharp patch must contain a cluster of meaningful edges, not single noisy pixels.
            strength = float(np.mean(np.minimum(patch, 35) * (patch >= 6)))
            if strength >= .55:
                candidates.append((strength, x, y))
    candidates.sort(reverse=True)
    selected = []
    for strength, x, y in candidates:
        if all(math.hypot(x - xx, y - yy) >= size * .58 for _, xx, yy in selected):
            selected.append((strength, x, y))
        if len(selected) == 14:
            break
    return selected, gx, gy, grad


def assess_edges(gray, box, uncertain):
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if min(crop.shape) < 22:
        return 35., 0., .0, (x1 + (x2-x1)//2, y1 + (y2-y1)//2), "主体像素不足"
    size = int(np.clip(round(.30 * min(crop.shape)), 24, 144))
    selected, gx, gy, grad = patches(crop, size)
    soft = cv.GaussianBlur(crop, (0, 0), sigmaX=1.4)
    _, _, soft_grad = gradients(soft)
    pixel_sum = float(np.sum(grad >= 9)) / grad.size
    if not selected:
        return 31., 0., pixel_sum, ((x1+x2)//2, (y1+y2)//2), "主体缺少可测纹理"
    measurements = []
    for strength, x, y in selected:
        sl = np.s_[y:y+size, x:x+size]
        g = grad[sl]
        threshold = max(8, float(np.percentile(g, 77)))
        mask = g >= threshold
        if np.sum(mask) < 14:
            continue
        # Compare attenuation of coherent edges under a second blur scale.
        ratio = float(np.mean(soft_grad[sl][mask]) / max(1, np.mean(g[mask])))
        contrast = float(np.percentile(g[mask], 70))
        gx1, gy1 = gx[sl][mask], gy[sl][mask]
        xx, yy, xy = np.mean(gx1 * gx1), np.mean(gy1 * gy1), np.mean(gx1 * gy1)
        anisotropy = float(math.hypot(xx - yy, 2 * xy) / max(1, xx + yy))
        smooth = clip((.86 - ratio) / .39)
        support = clip(math.log1p(contrast / 12) / math.log(4))
        score = 100 * (.75 * smooth + .25 * support)
        measurements.append((score, strength, anisotropy, x, y))
    if not measurements:
        return 34., 0., pixel_sum, ((x1+x2)//2, (y1+y2)//2), "主体纹理信号弱"
    scores = [p[0] for p in measurements]
    sharpness = float(.62 * np.percentile(scores, 70) + .38 * np.median(scores))
    direction = float(np.median([p[2] for p in measurements]))
    best = max(measurements, key=lambda p: p[0] * min(1.0, p[1] / 2.25))
    focus = (x1 + best[3] + size // 2, y1 + best[4] + size // 2)
    horizontal = crop.shape[1] >= crop.shape[0] * 2.5
    if sharpness < 49:
        hint = ("主体结构偏软，疑似方向性拖影" if direction > .68 and len(measurements) >= 4
                and not horizontal and not uncertain else "主体结构偏软，失焦／雾霾／热扰动需区分")
    else:
        hint = "主体核心有清晰边缘"
    if uncertain:
        hint += "；定位需确认"
    return sharpness, direction, pixel_sum, focus, hint


def image_features(gray, crop):
    whole = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    dct = cv.dct(whole)[:8, :8].ravel()[1:]
    phash = format(sum((int(v) << k) for k, v in enumerate(dct > np.median(dct))), "016x")
    scene = cv.resize(gray, (24, 20), interpolation=cv.INTER_AREA).round().astype(int).ravel().tolist()
    piece = cv.resize(crop, (48, 32), interpolation=cv.INTER_AREA)
    relative = cv.resize(piece, (24, 16), interpolation=cv.INTER_AREA)
    # Normalize brightness only partly so different smoke/airframe silhouettes remain distinct.
    centered = np.clip(relative + np.clip(128 - relative.mean(), -30, 30), 0, 255)
    gx, gy, mag = gradients(piece)
    angle = (np.arctan2(gy, gx) % np.pi) * 8 / np.pi
    bins = np.minimum(7, np.floor(angle).astype(int))
    hist = np.array([np.bincount(bins[y:y+8, x:x+12].ravel(),
                                weights=mag[y:y+8, x:x+12].ravel(), minlength=8)
                     for y in range(0, 32, 8) for x in range(0, 48, 12)])
    hist = np.sqrt(hist / np.maximum(1e-6, hist.sum(axis=1).max()))
    low = cv.resize(np.minimum(mag, 28), (24, 16), interpolation=cv.INTER_AREA)
    return {"phash": phash, "scene_pixels": scene, "descriptor": normalized(hist),
            "pose_edges": normalized(np.maximum(0, low - 3)),
            "subject_pixels": centered.round().astype(int).ravel().tolist()}


def exposure_adjustment(gray, core, rgb):
    values = core.ravel()
    near_white = float(np.mean(values >= 248))
    near_black = float(np.mean(values <= 8))
    hard_white = float(np.mean(np.all(rgb >= 251, axis=2)))
    median = float(np.median(values))
    spread = float(np.quantile(values, .92) - np.quantile(values, .08))
    score = 93 - min(26, 154 * near_white) - min(25, 148 * near_black)
    score -= max(0, 76 - median) * .33 + max(0, median - 210) * .33
    if spread < 31:
        score -= (31 - spread) * .27
    lift = clip((112 - median) / 17, 0, 5.5)
    overall_p98 = float(np.percentile(gray[::3, ::3], 98))
    pullback = clip((overall_p98 - 232) / 6, 0, 3.2)
    contrast = 1.025 if spread < 90 and near_white < .08 and near_black < .05 else 1.008
    if median > 136:
        lift = 0
    description = f"阴影 +{lift:.1f}／高光 −{pullback:.1f}／中间调对比 +{(contrast - 1) * 100:.1f}%"
    return score, near_white, near_black, hard_white, lift, pullback, contrast, description


def analyse(image, metadata, model, scene_model):
    h, w = image.shape[:2]
    reduced = resize_to(image, 1536)
    rh, rw = reduced.shape[:2]
    hint, strength, margin = scene_model.classify(reduced) if scene_model else ("", 0, 0)
    detected, composed, scene, method, confidence, sky = locate(reduced, model, hint, strength, margin)
    if hint and strength >= .155:
        if (margin >= .013 or (method == "中心参考区" and margin >= .009) or
                (hint == "多机飞行／编队" and scene == "多机飞行／天空航空")):
            scene = hint
        if scene == "舰船及舰上设施" and method == "YOLO11n 现场物体":
            scene = "现场人物／纪实"
        if scene == "多机飞行／天空航空":
            scene = "多机飞行／编队"
    airborne = scene in AIRBORNE_SCENES or (sky and method == "天空前景")
    box = bounds((detected[0] * w / rw, detected[1] * h / rh,
                  detected[2] * w / rw, detected[3] * h / rh), w, h)
    layout = bounds((composed[0] * w / rw, composed[1] * h / rh,
                     composed[2] * w / rw, composed[3] * h / rh), w, h)
    # A paint stripe, badge or rotor marking inside the aircraft envelope is not a plume.
    trails = smoke_trails(image, box if method == "YOLO11n" else None) if airborne else []
    if airborne and (method != "YOLO11n" or confidence < .65):
        tip = aircraft_near_trails(image, model, trails)
        if tip is not None:
            _, probability, box = tip
            layout = box
            method = "YOLO11n 烟迹端点"
            confidence = .42 + .58 * probability
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    subject = gray[y1:y2, x1:x2]
    if scene in AIR_SCENES and area(box) / (w * h) > .20 and box[3] > .985 * h and box[1] > .46 * h:
        confidence = min(confidence, .58)
    if method == "天空前景" and scene in {"飞行／特效", "低细节天空／待辨认"}:
        confidence = min(confidence, .57)
    uncertain = confidence < .60 or method == "中心参考区"
    sharpness, direction, edge_ratio, focus, blur = assess_edges(gray, box, uncertain)
    f_ratio = area(box) / (w * h)
    aircraft_box = method in {"YOLO11n", "YOLO11n 烟迹端点"}
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if aircraft_box:
        # Exclude colored ground or objects far from the detected aircraft.
        nearby = .18 * max(w, h)
        trails = [trail for trail in trails
                  if any(math.hypot(cx-x, cy-y) <= nearby for x, y in trail[2])]
    smoke_score = trails[0][0] if trails else None
    quality_flag = ""
    low_detail_sky = (hint == "低细节天空／待辨认" and strength >= .205 and margin >= .016 and
                      method in {"中心参考区", "天空前景"} and sharpness <= 38)
    if scene_model is None and sky and method == "中心参考区" and np.ptp(gray) < 10:
        low_detail_sky = True
    if low_detail_sky:
        blob = sky_blur_blob(gray)
        if blob or method == "天空前景":
            quality_flag = UNREADABLE_AIRCRAFT
            if blob:
                focus = blob[1:]
            blur = "仅见扩散斑块或模糊轮廓，主体细节不可辨认"
        else:
            quality_flag = EMPTY_SKY
            blur = "天空或云层中未找到可辨认的目标飞机"
    elif airborne and sharpness <= 36 and (aircraft_box or hint in AIRBORNE_SCENES):
        peak, thickness = airframe_edge_profile(subject, image[y1:y2, x1:x2])
        if thickness <= 1.72 and (peak <= 3.5 or (peak <= 4.4 and thickness <= 1.39)):
            quality_flag = UNREADABLE_AIRCRAFT
            blur = "机身边缘扩散，细部与姿态不足以辨认"

    joined_smoke = None
    if aircraft_box and airborne and trails and confidence >= .63 and sharpness >= 62:
        distance_limit = max(.125 * max(w, h), .65 * max(width, height))
        near = []
        for score, _, (first, second) in trails:
            if score < 60:
                continue
            for (x, y), (ox, oy) in ((first, second), (second, first)):
                delta_x, delta_y = cx-x, cy-y
                distance = math.hypot(delta_x, delta_y)
                axial = (delta_x * (x-ox) + delta_y * (y-oy)) / max(1., math.hypot(x-ox, y-oy))
                if distance <= distance_limit and axial >= .45 * distance:
                    near.append(score)
                    break
        if near:
            peak, thickness = airframe_edge_profile(subject, image[y1:y2, x1:x2], exclude_color=True)
            if peak >= 12 and thickness >= 1.72:
                joined_smoke = max(near)
                quality_flag = SHARP_SMOKE
    if not quality_flag and smoke_score is not None and smoke_score >= 34:
        quality_flag = SMOKE_REVIEW
    left, top, right, bottom = layout
    touched = sum((left <= .014 * w, right >= .986 * w, top <= .014 * h, bottom >= .986 * h))
    center_x, center_y = (left + right) / (2 * w), (top + bottom) / (2 * h)
    imbalance = max(0, abs(center_x - .5) - .19) + max(0, abs(center_y - .48) - .19)
    if method == "中心参考区":
        composition = 72
    else:
        composition = 94 - min(23, 330 * imbalance) - min(32, touched * 13)
        if f_ratio < .022:
            composition -= min(24, 7 + 5 * math.log(.022 / max(.00005, f_ratio)))
    inset_x, inset_y = round(width * .09), round(height * .09)
    core = subject[inset_y:height-inset_y, inset_x:width-inset_x]
    exp, bright, dark, hard_white, lift, pullback, contrast, edit = exposure_adjustment(
        gray, core, image[y1+inset_y:y2-inset_y, x1+inset_x:x2-inset_x])
    # Noise is estimated from flat regions, where halos and meaningful edges do not dominate.
    flat_sample = gray[::2, ::2]
    _, _, flat_gradient = gradients(flat_sample)
    residual = flat_sample - cv.GaussianBlur(flat_sample, (0, 0), sigmaX=.85)
    flat = (flat_gradient < 2.8) & (flat_sample > 24) & (flat_sample < 226)
    median_noise = float(np.median(np.abs(residual[flat]))) * 1.4826 if np.any(flat) else 0.
    cleanliness = 95 - min(43, max(0, median_noise - .8) * 10.5)
    if metadata.get("iso") and metadata["iso"] > 3200:
        cleanliness -= 4
    # Optional visual cues only. A human judges maneuver, heat haze and documentary value.
    relative_shape = width / max(1, height)
    moment = 63
    cue = "常规或待辨认，需人工判断"
    if scene in {"多机飞行／编队", "多机飞行／天空航空"}:
        moment, cue = 87, "多机画面线索，查编队、队形变化或交汇"
    elif scene == "飞行／特效":
        moment, cue = 87, "特效画面线索，查彩烟、尾迹或投水等动作"
    elif sky and area(layout) >= .025 * (w * h) and area(layout) > 1.7 * area(box):
        moment, cue = 79, "画面有多个前景形状，查编队、烟迹或特殊动作"
    elif scene in AIR_SCENES | {"飞行／天空航空"} and .035 <= f_ratio <= .73 and relative_shape < 3.7:
        moment, cue = 75, "空中主体明显，查姿态和动作"
    elif scene in {"船舶／水面", "地面／低空航空", "航空静展", "舰船及舰上设施"}:
        moment, cue = 70, "有明确记录主体，查型号、标记和完整性"
    if quality_flag == SHARP_SMOKE:
        moment, cue = 95, "飞机轮廓清楚，邻近彩烟有纹理和层次"
    elif quality_flag == SMOKE_REVIEW:
        cue = "画面有彩烟，需在原像素细节确认机身"
    elif quality_flag in {EMPTY_SKY, UNREADABLE_AIRCRAFT}:
        moment, cue = 0, blur
    small_side = min(680, w, h)
    center_left = round(clip(focus[0] - small_side / 2, 0, w - small_side))
    center_top = round(clip(focus[1] - small_side / 2, 0, h - small_side))
    detail = (center_left, center_top, center_left + small_side, center_top + small_side)
    frame = cv.resize(gray[top:bottom, left:right], (32, 24), interpolation=cv.INTER_AREA)
    _, _, crowd_edges = gradients(frame)
    layout_edges = normalized(np.maximum(0, np.minimum(crowd_edges, 40) - 3))
    return dict(image_width=w, image_height=h, box=box, layout_box=layout, detail_box=detail,
                scene_margin=round(margin, 3), layout_edges=layout_edges,
                scene=scene, method=method, confidence=round(confidence, 2), sky=sky,
                quality_flag=quality_flag, smoke_score=smoke_score, joined_smoke=joined_smoke,
                sharpness=round(sharpness, 1), composition=round(composition, 1),
                exposure_score=round(exp, 1), cleanliness=round(cleanliness, 1), moment=moment,
                moment_cue=cue, noise=round(median_noise, 2), area_pct=round(f_ratio * 100, 2),
                aspect=round(relative_shape, 5), direction=round(direction, 3), edge_ratio=round(edge_ratio, 4),
                bright_pct=round(bright * 100, 2), dark_pct=round(dark * 100, 2),
                hard_white_pct=round(hard_white * 100, 2), touched=touched, blur=blur, edit=edit,
                shadow=lift, highlights=pullback, contrast=contrast, **image_features(gray, subject))


def grade(row):
    sharp, comp, exp, clean, moment = (row[key] for key in
                    ("sharpness", "composition", "exposure_score", "cleanliness", "moment"))
    confidence = row["confidence"]
    base = .49 * sharp + .22 * comp + .14 * exp + .07 * clean + .08 * moment
    flag = row.get("quality_flag", "")
    if flag == EMPTY_SKY:
        return {"grade": "C", "score": round(min(base, 24), 1), "reason": row["blur"]}
    if flag == UNREADABLE_AIRCRAFT:
        return {"grade": "C", "score": round(min(base, 44), 1), "reason": row["blur"]}
    joined_smoke = row.get("joined_smoke")
    bonus = round(clip((joined_smoke - 62) * .40, 0., 11.), 1) if joined_smoke is not None else 0.
    score = round(min(base + bonus, 100), 1)
    why = []
    trustworthy = confidence >= .62 and row["method"] != "中心参考区"
    very_small = row["area_pct"] < .35
    clipped = row["touched"] > 0
    if not trustworthy:
        why.append("主体定位待确认")
    if very_small:
        why.append("主体很小，细节需放大核实")
    if clipped:
        why.append("主体框近边缘，检查是否截断或有意取特写")
    if sharp < 51:
        why.append(row["blur"].split("；")[0])
    elif sharp >= 73:
        why.append("主体多尺度边缘清晰")
    if row["bright_pct"] > 7:
        why.append("主体框内有近白区域，核对涂装、白烟或高光")
    if row["dark_pct"] > 9:
        why.append("主体框内近黑像素较多，检查暗部细节")
    if clean < 77:
        why.append("平坦区噪点偏高")
    if moment >= 82 and sharp < 64:
        why.append("编队或特效线索，优先复核记录价值")
    if flag == SHARP_SMOKE:
        why.append(f"机身与彩烟均有清晰边缘，彩烟层次 {joined_smoke:g}，联合加 {bonus:g} 分")
    elif flag == SMOKE_REVIEW:
        why.append("彩烟有可见纹理，机身清晰度和定位待复核")
    if row["color_note"]:
        why.append(row["color_note"])
    # Only clear defects with credible object localization enter C.
    if trustworthy and not very_small and not clipped and moment < 82 and ((sharp < 38 and score < 64) or
                                           (exp < 54 and score < 67 and sharp < 52)):
        label = "C"
        why.append("可优先搁置，特殊记录价值仍可人工保留")
    elif (flag == SHARP_SMOKE and confidence >= .73 and not clipped and score >= 84 and joined_smoke >= 75):
        label = "S"
        why.append("飞机与彩烟同时满足精品候选门槛")
    elif confidence >= .76 and not very_small and not clipped and score >= 84 and sharp >= 75 and moment >= 70:
        label = "S"
        why.append("清晰度、主体完整性及曝光均达精品候选门槛")
    elif trustworthy and (not very_small or flag == SHARP_SMOKE) and score >= 74 and sharp >= 61 and row["touched"] <= 1:
        label = "A"
        why.append("达到推荐保留门槛")
    else:
        label = "B"
        why.append("结合主体放大图及相邻帧复核")
    return {"grade": label, "score": score, "reason": "；".join(why)}


def simulate_edit(image, row):
    axis = np.arange(256, dtype=np.float32)
    t = axis / 255
    adjusted = ((axis - 128) * row["contrast"] + 128 +
                row["shadow"] * np.sin(np.pi * t) * (1 - t) -
                row["highlights"] * np.maximum(0, (t - .52) / .48) ** 2)
    adjusted[0] = 0
    return image.point(np.clip(adjusted, 0, 255).round().astype(int).tolist() * 3)
