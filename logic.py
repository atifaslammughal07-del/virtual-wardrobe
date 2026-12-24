"""Colour detection and outfit matching."""
import colorsys
import cv2
import numpy as np

NEUTRALS = {"black", "white", "grey", "beige", "navy", "brown"}


def dominant_rgb(data: bytes):
    """Main colour of the centre of a clothing photo."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("This file is not a readable image.")
    h, w = img.shape[:2]
    crop = img[h // 4: max(h * 3 // 4, h // 4 + 1), w // 4: max(w * 3 // 4, w // 4 + 1)]
    pixels = cv2.resize(crop, (80, 80)).reshape(-1, 3).astype(np.float32)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(pixels, 3, None, stop, 3, cv2.KMEANS_PP_CENTERS)
    b, g, r = centres[np.bincount(labels.ravel(), minlength=3).argmax()]
    return int(r), int(g), int(b)


def colour_name(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    h *= 360
    if v < 0.2:
        return "black"
    if s < 0.12:
        return "white" if v > 0.82 else "grey"
    if 200 <= h < 260 and v < 0.5:
        return "navy"
    if 15 <= h < 50:
        if v < 0.6:
            return "brown"
        if s < 0.45:
            return "beige"
    for limit, name in [(15, "red"), (40, "orange"), (70, "yellow"), (165, "green"),
                        (255, "blue"), (300, "purple"), (345, "pink"), (361, "red")]:
        if h < limit:
            return name


GOOD_PAIRS = {frozenset(p) for p in [
    ("blue", "orange"), ("blue", "green"), ("red", "pink"), ("purple", "pink"),
    ("yellow", "blue"), ("green", "yellow"), ("orange", "yellow"), ("blue", "purple")]}


def score(a, b):
    """Higher is a safer colour combination. Returns (score, reason)."""
    if a in NEUTRALS and b in NEUTRALS:
        return (3, "two neutrals, classic look") if a != b else (2, "one tone look")
    if a in NEUTRALS or b in NEUTRALS:
        return 4, "neutral base lets the colour stand out"
    if a == b:
        return 2, "one tone look"
    if frozenset((a, b)) in GOOD_PAIRS:
        return 3, "colours that pair well"
    return 1, "bold mix, try it in a mirror first"


def suggest(selected, items, occasion, limit=3):
    """Best partners for one item among tops or bottoms tagged for the occasion."""
    other = {"top": "bottom", "bottom": "top"}.get(selected["category"])
    found = []
    for item in items:
        if item["category"] == other and occasion in item["occasions"].split(","):
            points, reason = score(selected["colour"], item["colour"])
            found.append((points, item, reason))
    found.sort(key=lambda x: -x[0])
    return [(item, reason) for _, item, reason in found[:limit]]
