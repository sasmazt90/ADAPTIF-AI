"""AdaptifAI resize pipeline v7: decompose once, re-lay out per placement.

A flat ad creative is decomposed into design layers, then every placement is
composed from those layers with aspect-family layout rules - the way a
designer adapts a master layout, instead of cropping/pasting rectangles.

Layers
------
- scene: the background with copy, logo and buttons removed. Badges stay
  on it exactly where the designer placed them relative to the hero, so the
  hero and the offer scale and move together.
- panel: a flat colour band the copy sits on (e.g. the orange block of a
  split layout), detected on the clean background
- scene: the rest of the background, with the hero visual box
- logo / badge sprites: pixel-exact RGBA mattes (never re-typed)
- buttons: measured colour + corner radius, redrawn sharp at any size
- copy: re-set with the measured font size/weight/width/colour so it stays
  sharp and can be re-flowed (e.g. a two-line headline on one line for
  728x90)

Nothing that is not in the source creative is ever added.
"""

from __future__ import annotations

import contextvars
import json
import math
import os
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app import localize_v7 as v7

Box = tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class Sprite:
    image: Image.Image  # RGBA
    box: Box  # position in the source creative


@dataclass
class Button:
    box: Box
    color: tuple[int, int, int]
    radius: float  # relative to button height


@dataclass
class TextLayer:
    element: v7.CopyElement
    calibrations: list[dict[str, float]]
    color: tuple[int, int, int]
    priority: int
    button: Button | None = None
    short_lines: list[str] = field(default_factory=list)  # shorter wording for tiny formats
    panel_art: Image.Image | None = None  # source lettering/button on its original solid backdrop

    @property
    def role(self) -> str:
        return self.element.role

    @property
    def box(self) -> Box:
        return self.button.box if self.button else self.element.box


@dataclass
class Panel:
    side: str  # top | bottom | left | right | full
    box: Box
    color: tuple[int, int, int]


@dataclass
class CreativeModel:
    size: tuple[int, int]
    clean: Image.Image  # copy, logo and badges removed
    scene_clean: Image.Image  # copy and logo removed; badges stay where the designer put them
    scene_box: Box
    hero_box: Box
    panel: Panel | None
    logo: Sprite | None
    badges: list[Sprite]
    texts: list[TextLayer]
    copy_backdrop: tuple[int, int, int]
    logo_home: str = "scene"  # where the designer put the logo: scene | panel
    attached_badges: list[bool] = field(default_factory=list)  # badge glued onto the hero (sticker on a pack)
    report: dict[str, Any] = field(default_factory=dict)
    original_scene: Image.Image | None = None  # intact photo with branding and offers


# ---------------------------------------------------------------------------
# Analysis (vision LLM, same set-of-marks image as localization)
# ---------------------------------------------------------------------------

RESIZE_SYSTEM_PROMPT = """You are a senior ad designer preparing a flat ad creative for multi-format adaptation.
You receive the creative twice: clean, and with numbered magenta boxes from a text detector. Return compact JSON only."""


def _resize_payload(lines: list[v7.OcrLine], size: tuple[int, int]) -> dict[str, Any]:
    return {
        "task": "Decompose this ad creative into design layers so it can be re-laid out for other sizes.",
        "image_size": {"width": size[0], "height": size[1]},
        "detected_boxes": [{"id": line.id, "box_xyxy": list(line.box), "detector_guess": line.text} for line in lines],
        "instructions": [
            "Group the numbered boxes into ELEMENTS (one typographic unit each: logo lockup, headline, subheadline, body, offer badge, price, CTA button label, disclaimer...). Every box belongs to exactly one element.",
            "source_lines: the exact visible text per visual line, top to bottom, read from the pixels.",
            "Also identify brand symbols and text the detector missed. For an element with no numbered boxes, supply line_boxes_xyxy in original image pixels, one per line. For a graphic-only logo supply its complete bounding box in line_boxes_xyxy and an empty source_lines list.",
            "role: logo | headline | subheadline | body | badge | price | cta | disclaimer | scene_text. The small tagline printed with a logo is part of the logo element.",
            "scene_text = text that is part of the photo or product itself (packaging and labels, signs, menus, screens, licence plates, clothing). It is never moved or removed.",
            "priority: 1 = must appear in every size (logo, main headline, main offer/badge, CTA); 2 = keep when there is room (subheadline, secondary claims); 3 = drop first (disclaimer, legal, fine print).",
            "Copy containing offer conditions such as prepaid-only pricing or eligibility is priority 1, even if it is typeset as a subtitle.",
            "container_box_xyxy: for a CTA button, badge frame, sticker or label shape that belongs to the element, the pixel box of that whole shape; otherwise null.",
            "hero_box_xyxy: pixel box of the main visual subject (product, vehicle, person, packshot) - the thing that must never be cropped. Exclude copy and logos. null if the creative has no hero visual.",
            "align, font_style (sans, condensed_sans, serif, slab, script, display), font_weight (100-900), uppercase, uniform_size as seen in the creative.",
            "short_lines: ONLY for the main headline - a shorter wording of the same message in the same language and casing (at most ~60% of the characters) for tiny banners like 320x50. Never invent claims. Omit for other elements.",
        ],
        "response_schema": {
            "hero_box_xyxy": [0, 0, 10, 10],
            "elements": [
                {
                    "id": "e1",
                    "box_ids": [1],
                    "line_boxes_xyxy": [],
                    "role": "headline",
                    "priority": 1,
                    "source_lines": ["..."],
                    "container_box_xyxy": None,
                    "align": "center",
                    "font_style": "sans",
                    "font_weight": 800,
                    "uppercase": True,
                    "uniform_size": True,
                    "short_lines": ["..."],
                }
            ],
        },
    }


def analyze_for_resize(
    image: Image.Image,
    lines: list[v7.OcrLine],
    vision_caller: v7.VisionCaller | None = None,
) -> dict[str, Any]:
    payload = _resize_payload(lines, image.size)
    images = [image, v7.build_set_of_marks(image, lines)]
    errors: list[str] = []
    callers: list[tuple[str, v7.VisionCaller]] = []
    if vision_caller is not None:
        callers.append(("custom", vision_caller))
    else:
        if os.getenv("OPENAI_API_KEY", "").strip():
            callers.append(("openai", v7._openai_vision_json))
    for name, caller in callers:
        for attempt in range(2):
            try:
                parsed = caller(RESIZE_SYSTEM_PROMPT, payload, images)
                if isinstance(parsed.get("elements"), list):
                    parsed["_provider"] = name
                    return parsed
                errors.append(f"{name}: missing elements")
            except Exception as exc:  # pragma: no cover - provider failure
                errors.append(f"{name}#{attempt + 1}: {str(exc)[:200]}")
    raise v7.LocalizeError("Resize layer analysis failed: " + (" | ".join(errors) or "no provider configured"))


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def _clip_box(box: Any, size: tuple[int, int]) -> Box | None:
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    except Exception:
        return None
    x0, x1 = sorted((max(0, min(size[0], x0)), max(0, min(size[0], x1))))
    y0, y1 = sorted((max(0, min(size[1], y0)), max(0, min(size[1], y1))))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return (x0, y0, x1, y1)


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _expand(box: Box, pad: float, size: tuple[int, int]) -> Box:
    x0, y0, x1, y1 = box
    p = int(round(pad))
    return (max(0, x0 - p), max(0, y0 - p), min(size[0], x1 + p), min(size[1], y1 + p))


def _surface_fill(rgb: np.ndarray, box: Box, ring: int, exclude: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Fit a smooth background surface for `box` from a ring around it."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    rx0, ry0, rx1, ry1 = max(0, x0 - ring), max(0, y0 - ring), min(w, x1 + ring), min(h, y1 + ring)
    region = rgb[ry0:ry1, rx0:rx1].astype(np.float64)
    gy, gx = np.mgrid[ry0:ry1, rx0:rx1]
    inner = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
    ring_mask = ~inner
    if exclude is not None:
        free = ring_mask & ~exclude[ry0:ry1, rx0:rx1]
        if free.sum() >= 40:
            ring_mask = free
    nx = (gx - rx0) / max(1, rx1 - rx0)
    ny = (gy - ry0) / max(1, ry1 - ry0)
    pixels = region[ring_mask]
    best = None
    for degree in (0, 1, 2):
        if pixels.shape[0] < 40 * (degree + 1):
            break
        coef, _keep, std = v7._robust_surface_fit(pixels, nx[ring_mask], ny[ring_mask], degree)
        if best is None or std < best[2] * 0.85:
            best = (coef, degree, std)
    if best is None:
        median = np.median(region.reshape(-1, 3), axis=0)
        return np.broadcast_to(median, (y1 - y0, x1 - x0, 3)).copy(), 999.0
    coef, degree, std = best
    fill = (v7._poly_design(nx.ravel(), ny.ravel(), degree) @ coef).reshape(region.shape)
    low = np.percentile(pixels, 1, axis=0) - 2
    high = np.percentile(pixels, 99, axis=0) + 2
    fill = np.clip(np.clip(fill, low, high), 0, 255)
    return fill[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0], float(std)


def _matte(rgb: np.ndarray, box: Box, background: np.ndarray, threshold: float = 18.0) -> tuple[np.ndarray, np.ndarray]:
    """Soft alpha + un-premultiplied colour of everything that differs from
    the known background inside `box`."""
    x0, y0, x1, y1 = box
    region = rgb[y0:y1, x0:x1].astype(np.float64)
    distance = np.linalg.norm(region - background, axis=2)
    strong = distance[distance > threshold]
    reference = float(np.percentile(strong, 90)) if strong.size else 255.0
    alpha = np.clip((distance - 0.35 * threshold) / max(1.0, reference - 0.35 * threshold), 0.0, 1.0)
    safe = np.maximum(alpha, 1e-3)[..., None]
    colour = np.clip(background + (region - background) / safe, 0, 255)
    colour = np.where(alpha[..., None] > 0.02, colour, region)
    return alpha, colour


def _palette(pixels: np.ndarray, k: int = 3) -> list[np.ndarray]:
    """Dominant colours of a set of pixels (clusters >= 8% of the pixels)."""
    if pixels.shape[0] < 12:
        return [np.median(pixels, axis=0)] if pixels.size else []
    import cv2  # type: ignore

    data = pixels.astype(np.float32)
    k = min(k, max(1, data.shape[0] // 12))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compact, labels, centres = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    return [centres[i].astype(np.float64) for i in range(k) if counts[i] >= 0.08 * data.shape[0]]


def _palette_sprite(
    rgb: np.ndarray,
    box: Box,
    background: np.ndarray,
    palette: list[np.ndarray],
    near: np.ndarray | None = None,
    tolerance: float = 62.0,
) -> tuple[Sprite | None, np.ndarray]:
    """Matte of the pixels whose (un-premultiplied) colour belongs to the
    element's own palette - background texture and overlapping objects
    (e.g. a car roof under a badge frame) stay out."""
    alpha, colour = _matte(rgb, box, background)
    if palette:
        distance = np.min(np.stack([np.linalg.norm(colour - p, axis=2) for p in palette]), axis=0)
        alpha = alpha * (distance < tolerance)
    if near is not None:
        alpha = alpha * near
    # Drop specks.
    try:
        import cv2  # type: ignore

        solid = (alpha > 0.25).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        keep = np.zeros_like(solid, dtype=bool)
        biggest = stats[1:, cv2.CC_STAT_AREA].max() if count > 1 else 0
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= max(3, 0.002 * biggest):
                keep |= labels == label
        alpha = alpha * v7._dilate(keep, 1)
    except Exception:
        pass
    mask = alpha > 0.04
    if alpha.max() < 0.2:
        return None, mask
    ys, xs = np.nonzero(mask)
    cx0, cy0, cx1, cy1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    rgba = np.dstack([colour, alpha * 255.0])[cy0:cy1, cx0:cx1]
    image = Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA")
    return Sprite(image=image, box=(box[0] + int(cx0), box[1] + int(cy0), box[0] + int(cx1), box[1] + int(cy1))), mask


def _glyph_pixels(rgb: np.ndarray, element: v7.CopyElement) -> np.ndarray:
    chunks = []
    for line in element.lines:
        if line.glyph_mask is None or line.region is None:
            continue
        x0, y0, x1, y1 = line.region
        chunks.append(rgb[y0:y1, x0:x1][line.glyph_mask].reshape(-1, 3))
    return np.concatenate(chunks).astype(np.float64) if chunks else np.zeros((0, 3))


def _near_glyphs(element: v7.CopyElement, box: Box, radius_ratio: float) -> np.ndarray:
    """Pixels within reach of the element's detected glyphs (logo lockups:
    the slash/mark next to the letters is close to them)."""
    x0, y0, x1, y1 = box
    near = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for line in element.lines:
        if line.glyph_mask is None or line.region is None:
            continue
        rx0, ry0, rx1, ry1 = line.region
        ix0, iy0, ix1, iy1 = max(rx0, x0), max(ry0, y0), min(rx1, x1), min(ry1, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        near[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] |= line.glyph_mask[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0]
    height = max(1, max((line.box[3] - line.box[1]) for line in element.lines) if element.lines else 10)
    return v7._dilate(near, max(2, int(radius_ratio * height)))


def _detect_button(
    rgb: np.ndarray, layer_box: Box, inside_color: np.ndarray, size: tuple[int, int], hint: Box | None = None
) -> Button | None:
    """A filled shape around the label: grow from the label over pixels of
    the label's own background colour."""
    import cv2  # type: ignore

    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = layer_box
    lh = max(4, y1 - y0)
    base = _union([layer_box, hint]) if hint is not None else layer_box
    search = _expand(base, max(lh * 3.0, 0.6 * (x1 - x0)), size)
    sx0, sy0, sx1, sy1 = search
    region = rgb[sy0:sy1, sx0:sx1].astype(np.float64)
    close = np.linalg.norm(region - inside_color, axis=2) < 30
    label = np.zeros_like(close)
    label[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0] = True
    candidate = (close | label).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=4)
    seed_label = labels[(y0 + y1) // 2 - sy0, max(0, x0 - 2 - sx0)]
    if seed_label == 0:
        seed_label = labels[(y0 + y1) // 2 - sy0, (x0 + x1) // 2 - sx0]
    if seed_label == 0:
        return None
    bx, by, bw, bh, area = stats[seed_label]
    touches = bx <= 0 or by <= 0 or bx + bw >= sx1 - sx0 or by + bh >= sy1 - sy0
    if touches or bw < (x1 - x0) * 1.05 or bh < lh * 1.15 or area < 0.6 * bw * bh:
        return None
    mask = labels == seed_label
    # Corner radius: how far the first fully-filled row is from the top-left.
    top_row = mask[by, bx : bx + bw]
    inset = int(np.argmax(top_row)) if top_row.any() else 0
    radius = min(0.5, (inset * 2.4) / max(1, bh))
    return Button(
        box=(int(sx0 + bx), int(sy0 + by), int(sx0 + bx + bw), int(sy0 + by + bh)),
        color=tuple(int(v) for v in inside_color),  # type: ignore[arg-type]
        radius=float(radius),
    )


def detect_panel(clean: Image.Image) -> Panel | None:
    rgb = np.asarray(clean.convert("RGB")).astype(np.float64)
    h, w = rgb.shape[:2]

    def flat_runs(axis: int) -> list[tuple[int, int, np.ndarray]]:
        data = rgb if axis == 0 else rgb.transpose(1, 0, 2)
        medians = np.median(data, axis=1)
        frac = (np.abs(data - medians[:, None, :]).max(axis=2) < 16).mean(axis=1)
        # Copy may cover most of a panel row. Check both margins against each
        # other and against the interior before treating that row as a solid band.
        rim = max(1, data.shape[1] // 40)
        first = np.median(data[:, :rim], axis=1)
        last = np.median(data[:, -rim:], axis=1)
        same_margin = np.abs(first - last).max(axis=1) < 8
        background_share = (np.abs(data - first[:, None]).max(axis=2) < 10).mean(axis=1)
        panel_row = same_margin & (background_share >= 0.15)
        medians[panel_row] = first[panel_row]
        flat = (frac > 0.97) | panel_row
        # Tolerate short interruptions (an element we could not remove).
        gap_limit = int(0.08 * len(flat))
        index = 0
        while index < len(flat):
            if not flat[index]:
                end = index
                while end < len(flat) and not flat[end]:
                    end += 1
                if 0 < index and end < len(flat) and end - index <= gap_limit:
                    before, after = medians[index - 1], medians[end]
                    if np.abs(before - after).max() < 16:
                        flat[index:end] = True
                        medians[index:end] = (before + after) / 2
                index = end
            else:
                index += 1
        runs = []
        start = None
        for i, value in enumerate(list(flat) + [False]):
            if value and start is None:
                start = i
            elif not value and start is not None:
                runs.append((start, i, medians[start:i]))
                start = None
        return runs

    candidates: list[Panel] = []
    for axis, length, other in ((0, h, w), (1, w, h)):
        for start, end, medians in flat_runs(axis):
            if end - start < 0.12 * length:
                continue
            centre = np.median(medians, axis=0)
            deviation = np.abs(medians - centre).max(axis=1)
            # Anti-aliased boundary rows belong to neither side: trim them.
            while end - start > 2 and deviation[0] > 22:
                start, medians, deviation = start + 1, medians[1:], deviation[1:]
            while end - start > 2 and deviation[-1] > 22:
                end, medians, deviation = end - 1, medians[:-1], deviation[:-1]
            if end - start < 0.12 * length or deviation.max() > 22:
                continue
            colour = tuple(int(v) for v in np.median(medians, axis=0))
            touches_start, touches_end = start <= 4, end >= length - 4
            if not (touches_start or touches_end):
                continue
            if touches_start and touches_end:
                candidates.append(Panel(side="full", box=(0, 0, w, h), color=colour))  # type: ignore[arg-type]
                continue
            if axis == 0:
                side = "top" if touches_start else "bottom"
                box = (0, start, w, end)
            else:
                side = "left" if touches_start else "right"
                box = (start, 0, end, h)
            candidates.append(Panel(side=side, box=box, color=colour))  # type: ignore[arg-type]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))


def _scene_edge(clean: Image.Image, boundary: int, panel_side: str) -> int:
    """Step away from the anti-aliased seam between scene and panel."""
    rgb = np.asarray(clean.convert("RGB")).astype(np.float64)
    vertical = panel_side in {"top", "bottom"}
    profile = rgb.mean(axis=1) if vertical else rgb.mean(axis=0)
    direction = -1 if panel_side in {"bottom", "right"} else 1
    edge = boundary
    for step in range(1, 8):
        index = boundary + direction * step
        nxt = index + direction
        if not (0 <= nxt < len(profile)):
            break
        edge = index
        if np.abs(profile[index] - profile[nxt]).max() < 6:
            break
    return int(edge) if direction == 1 else int(edge)


SCENE_ROLES = {"scene_text", "product_text", "product", "packaging", "ui", "sign"}


def decompose(
    image_path: Path,
    *,
    vision_caller: v7.VisionCaller | None = None,
    ocr_lines: list[v7.OcrLine] | None = None,
    inpaint: Callable[[Image.Image, Image.Image], Image.Image | None] | None = None,
) -> CreativeModel:
    started = time.time()
    source = Image.open(image_path).convert("RGB")
    size = source.size
    rgb = np.asarray(source)
    if ocr_lines is None:
        try:
            ocr_lines, detector = v7.detect_text_lines(image_path, source)
        except Exception as exc:
            # Vision can also locate each layer directly when OCR is unavailable.
            print(f"[resize-v7] OCR unavailable ({type(exc).__name__}), using vision boxes", flush=True)
            ocr_lines, detector = [], "vision"
    else:
        detector = "provided"
    analysis = analyze_for_resize(source, ocr_lines, vision_caller)
    if ocr_lines and not analysis.get("elements"):
        raise v7.LocalizeError("Resize layer analysis returned no elements for detected text.")

    raw_elements = [raw for raw in analysis.get("elements") or [] if isinstance(raw, dict)]
    ocr_lines = list(ocr_lines)
    detected_ids = {line.id for line in ocr_lines}
    detected_strings = {str(i) for i in detected_ids}
    next_id = max(detected_ids, default=0) + 1
    for raw in raw_elements:
        if not any(str(value) in detected_strings for value in raw.get("box_ids") or []):
            ids = []
            labels = raw.get("source_lines") or []
            for index, coords in enumerate(raw.get("line_boxes_xyxy") or []):
                box = _clip_box(coords, size)
                if box is not None:
                    label = str(labels[index]) if index < len(labels) else ""
                    ocr_lines.append(v7.OcrLine(next_id, label, box))
                    ids.append(next_id)
                    next_id += 1
            if not ids:
                raise v7.LocalizeError("Vision could not locate a creative layer.")
            raw["box_ids"] = ids
        raw["translate"] = True
        raw["target_lines"] = raw.get("source_lines") or []
    elements = v7.build_elements({"elements": raw_elements}, ocr_lines, "EN")
    if detected_ids.difference(i for element in elements for i in element.ocr_ids):
        raise v7.LocalizeError("Vision left detected text outside the layout.")
    raw_by_id = {str(raw.get("id")): raw for raw in raw_elements}
    scene_ids = {element.id for element in elements if element.role in SCENE_ROLES}
    working_elements = [element for element in elements if element.id not in scene_ids]
    for element in working_elements:
        element.changed = True
    # Scene text is never erased, but it must not be sampled as background.
    v7._analyze_changed_lines(rgb, working_elements, ocr_lines)

    base = rgb.astype(np.float64).copy()  # copy + logo removed
    textured = np.zeros(rgb.shape[:2], dtype=bool)
    badge_jobs: list[tuple[Box, np.ndarray, np.ndarray, float]] = []
    logo: Sprite | None = None
    badges: list[Sprite] = []
    texts: list[TextLayer] = []
    occupied = v7._occupancy(rgb.shape[:2], [line.box for line in ocr_lines])
    texture_limit = float(os.getenv("ADAPTIFAI_V7_TEXTURE_STD", "14"))

    def erase(target: np.ndarray, box: Box, mask: np.ndarray, fill: np.ndarray, std: float) -> None:
        x0, y0, x1, y1 = box
        grown = v7._dilate(mask, 2)
        if std > texture_limit:
            textured[y0:y1, x0:x1] |= grown
        region = target[y0:y1, x0:x1]
        region[grown] = fill[grown]

    copy_backdrops: list[np.ndarray] = []
    for element in working_elements:
        raw = raw_by_id.get(element.id, {})
        priority = int(v7._clamp(v7._safe_float(raw.get("priority"), 2), 1, 3))
        if element.role in {"headline", "cta", "button"}:
            priority = 1
        elif element.role in {"subheadline", "body", "offer"} and any("%" in line for line in element.source_lines):
            priority = 1
        elif element.role in {"disclaimer", "legal"}:
            priority = 3
        container = _clip_box(raw.get("container_box_xyxy"), size) if raw.get("container_box_xyxy") else None
        element_box = element.box
        glyphs = _glyph_pixels(rgb, element)
        if element.role in {"logo", "brand"}:
            box = _expand(element_box, max(3, 0.25 * (element_box[3] - element_box[1])), size)
            fill, std = _surface_fill(rgb, box, max(4, round(0.12 * (box[3] - box[1]))), exclude=None)
            graphic_only = not raw.get("source_lines")
            sprite, mask = _palette_sprite(rgb, box, fill, [] if graphic_only else _palette(glyphs),
                                           near=None if graphic_only else _near_glyphs(element, box, 0.6))
            if sprite is not None:
                # Logos often sit on photos: anything but a calm backdrop is inpainted.
                erase(base, box, mask, fill, std * 1.75)
                logo = logo or sprite
            continue
        if element.role in {"badge", "price", "sticker"}:
            box = container or element_box
            box = _expand(box, max(3, 0.06 * (box[3] - box[1])), size)
            ring = max(5, round(0.08 * (box[3] - box[1])))
            fill, std = _surface_fill(rgb, box, ring, exclude=None)
            palette = _palette(glyphs)
            # A filled sticker: the colour right around the copy differs from
            # the scene around the badge - it belongs to the badge too.
            inner = element.lines[0].fill if element.lines and element.lines[0].fill is not None else None
            if inner is not None:
                inside = np.median(inner.reshape(-1, 3), axis=0)
                outside = np.median(fill.reshape(-1, 3), axis=0)
                if np.linalg.norm(inside - outside) > 35:
                    palette.append(inside)
            sprite, mask = _palette_sprite(rgb, box, fill, palette)
            if sprite is not None:
                badges.append(sprite)
                badge_jobs.append((box, mask, fill, std))
            continue
        if element.role in {"cta", "button"} and not element.lines:
            continue

        sources = list(element.source_lines)
        if len(sources) != len(element.lines):
            sources = [line.text for line in element.lines]
        calibrations = [v7.calibrate_line(element, line, text) for line, text in zip(element.lines, sources)]
        colour = v7._element_color(element)
        button = None
        if (element.role in {"cta", "button"} or container) and element.lines and element.lines[0].fill is not None:
            fill_arr = element.lines[0].fill
            inside = np.array(fill_arr[fill_arr.shape[0] // 2, 2])
            button = _detect_button(rgb, element_box, inside, size, container)
        for line in element.lines:
            if line.text_mask is None or line.region is None or line.fill is None:
                continue
            line_std = 999.0 if line.background == "textured" else 0.0
            erase(base, line.region, line.text_mask, line.fill, line_std)
            if priority == 1 and button is None:
                copy_backdrops.append(np.median(line.fill.reshape(-1, 3), axis=0))
        if button is not None:
            bbox = _expand(button.box, 2, size)
            fill, std = _surface_fill(rgb, bbox, max(4, round(0.25 * (bbox[3] - bbox[1]))), exclude=occupied)
            erase(base, bbox, np.ones((bbox[3] - bbox[1], bbox[2] - bbox[0]), dtype=bool), fill, std)
        short = [str(x).strip() for x in raw.get("short_lines") or [] if str(x).strip()]
        if element.uppercase:
            short = [x.upper() for x in short]
        texts.append(TextLayer(element=element, calibrations=calibrations, color=colour, priority=priority, button=button, short_lines=short))

    panel = detect_panel(source)
    if panel is not None and panel.side != "full":
        # Flat panel pixels are known exactly, including under dense lettering.
        x0, y0, x1, y1 = panel.box
        for layer in texts:
            lx, ly, rx, by = _expand(layer.box, 3, size)
            lx, ly, rx, by = max(lx, x0), max(ly, y0), min(rx, x1), min(by, y1)
            if lx < rx and ly < by:
                if (lx, ly, rx, by) == _expand(layer.box, 3, size):
                    # Tighten on all source ink, including trademark details,
                    # the button shape and any multi-colour lettering.
                    patch = source.crop((lx, ly, rx, by))
                    ink = np.abs(np.asarray(patch, dtype=np.int16) - panel.color).max(axis=2) > 20
                    ys, xs = np.nonzero(ink)
                    if xs.size:
                        layer.panel_art = patch.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)).convert("RGBA")
                base[ly:by, lx:rx] = panel.color
                textured[ly:by, lx:rx] = False
    inpaint_provider = "analytic-surface"
    scene_clean_arr = np.clip(base, 0, 255).astype(np.uint8)
    if textured.any():
        repaired = None
        mask_image = Image.fromarray((textured * 255).astype(np.uint8))
        if inpaint is not None:
            try:
                repaired = inpaint(Image.fromarray(scene_clean_arr), mask_image)
                inpaint_provider = "lama"
            except Exception as exc:  # pragma: no cover
                print(f"[resize-v7] inpaint failed: {exc}", flush=True)
        if repaired is None:
            repaired = v7.openai_inpaint(Image.fromarray(scene_clean_arr), mask_image)
            inpaint_provider = "openai-inpaint"
        if repaired is None:
            import cv2  # type: ignore

            bgr = cv2.inpaint(cv2.cvtColor(scene_clean_arr, cv2.COLOR_RGB2BGR), textured.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
            repaired = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inpaint_provider = "opencv"
        repaired_arr = np.asarray(repaired.convert("RGB").resize(size))
        scene_clean_arr = np.where(textured[..., None], repaired_arr, scene_clean_arr)
    scene_clean = Image.fromarray(scene_clean_arr)

    # Banner backgrounds need the scene without badges too.
    clean_arr = scene_clean_arr.astype(np.float64).copy()
    badge_textured = np.zeros(rgb.shape[:2], dtype=bool)
    for box, mask, fill, std in badge_jobs:
        x0, y0, x1, y1 = box
        grown = v7._dilate(mask, 2)
        clean_arr[y0:y1, x0:x1][grown] = fill[grown]
        if std > texture_limit:
            badge_textured[y0:y1, x0:x1] |= grown
    clean = Image.fromarray(np.clip(clean_arr, 0, 255).astype(np.uint8))
    if badge_textured.any():
        import cv2  # type: ignore

        bgr = cv2.inpaint(cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR), badge_textured.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
        clean = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    panel = panel or detect_panel(clean)
    width, height = size
    if panel is None or panel.side == "full":
        scene_box: Box = (0, 0, width, height)
    elif panel.side == "bottom":
        scene_box = (0, 0, width, _scene_edge(clean, panel.box[1], "bottom"))
    elif panel.side == "top":
        scene_box = (0, _scene_edge(clean, panel.box[3], "top"), width, height)
    elif panel.side == "left":
        scene_box = (_scene_edge(clean, panel.box[2], "left"), 0, width, height)
    else:
        scene_box = (0, 0, _scene_edge(clean, panel.box[0], "right"), height)
    hero = _clip_box(analysis.get("hero_box_xyxy"), size) if analysis.get("hero_box_xyxy") else None
    if hero is not None:
        hero = (max(hero[0], scene_box[0]), max(hero[1], scene_box[1]), min(hero[2], scene_box[2]), min(hero[3], scene_box[3]))
        if hero[2] - hero[0] < 8 or hero[3] - hero[1] < 8:
            hero = None
    hero_box = hero or scene_box
    scene_text_boxes = [
        (max(box[0], scene_box[0]), max(box[1], scene_box[1]), min(box[2], scene_box[2]), min(box[3], scene_box[3]))
        for element in elements
        if element.id in scene_ids and _overlaps((box := element.box), scene_box)
    ]
    hero_box = _union([hero_box, *scene_text_boxes])
    # Badges outside the scene (e.g. on the copy panel) are not part of the
    # scene group; keep only those that overlap the scene.
    texts.sort(key=lambda layer: (layer.box[1], layer.box[0]))
    backdrop = tuple(int(v) for v in (np.median(np.stack(copy_backdrops), axis=0) if copy_backdrops else np.median(np.asarray(clean).reshape(-1, 3), axis=0)))
    report = {
        "pipeline": "resize-v7-layers",
        "detector": detector,
        "analysis_provider": analysis.get("_provider"),
        "analysis_model": analysis.get("_model"),
        "inpaint_provider": inpaint_provider,
        "panel": None if panel is None else {"side": panel.side, "box": list(panel.box), "color": list(panel.color)},
        "scene_box": list(scene_box),
        "hero_box": list(hero_box),
        "logo": None if logo is None else list(logo.box),
        "badges": [list(sprite.box) for sprite in badges],
        "scene_text": [element.source_lines for element in elements if element.id in scene_ids],
        "texts": [
            {
                "id": layer.element.id,
                "role": layer.role,
                "priority": layer.priority,
                "lines": layer.element.source_lines,
                "button": None if layer.button is None else {"box": list(layer.button.box), "color": list(layer.button.color)},
            }
            for layer in texts
        ],
        "seconds": round(time.time() - started, 2),
    }
    logo_home = "scene"
    if logo is not None and panel is not None and panel.side != "full":
        lb = logo.box
        in_panel = max(0, min(lb[2], panel.box[2]) - max(lb[0], panel.box[0])) * max(0, min(lb[3], panel.box[3]) - max(lb[1], panel.box[1]))
        if in_panel > 0.5 * (lb[2] - lb[0]) * (lb[3] - lb[1]):
            logo_home = "panel"
    attached = []
    for sprite in badges:
        b = sprite.box
        overlap = max(0, min(b[2], hero_box[2]) - max(b[0], hero_box[0])) * max(0, min(b[3], hero_box[3]) - max(b[1], hero_box[1]))
        attached.append(overlap > 0.25 * (b[2] - b[0]) * (b[3] - b[1]))
    report["logo_home"] = logo_home
    report["attached_badges"] = attached
    original_scene = None
    if panel is not None and panel.side != "full" and not any(_overlaps(layer.box, scene_box) for layer in texts):
        original_scene = source.crop(scene_box)
    return CreativeModel(
        original_scene=original_scene,
        logo_home=logo_home,
        attached_badges=attached,
        size=size,
        clean=clean,
        scene_clean=scene_clean,
        scene_box=scene_box,
        hero_box=hero_box,
        panel=panel,
        logo=logo,
        badges=badges,
        texts=texts,
        copy_backdrop=backdrop,  # type: ignore[arg-type]
        report=report,
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _style(layer: TextLayer) -> str:
    return "serif" if layer.element.font_style in {"serif", "slab"} else "sans"


def _line_texts(layer: TextLayer) -> list[str]:
    texts = list(layer.element.source_lines)
    if len(texts) != len(layer.calibrations):
        texts = [" ".join(texts)] if texts else [line.text for line in layer.element.lines]
    return texts


def render_text_block(
    layer: TextLayer,
    scale: float,
    max_width: float,
    *,
    single_line: bool = False,
    align: str | None = None,
) -> Image.Image:
    """Re-set the copy at `scale` x source size, re-flowing when needed."""
    style = _style(layer)
    cals = layer.calibrations or [{"size": 16, "weight": 600, "width": 100, "cap_height": 12, "ink_top": 0, "ink_bottom": 16}]
    texts = _line_texts(layer)
    if len(texts) > len(cals):
        cals = cals + [cals[-1]] * (len(texts) - len(cals))
    lines: list[tuple[str, dict[str, float]]] = list(zip(texts, cals))
    script = v7._script_of(" ".join(texts))
    if single_line and len(lines) > 1:
        main = max(cals, key=lambda c: c["size"])
        lines = [(" ".join(texts), main)]

    def font_for(cal: dict[str, float], s: float) -> ImageFont.FreeTypeFont:
        return v7.load_font(style, int(round(cal["weight"])), int(round(cal["width"])), max(4, round(cal["size"] * s)), script)

    def widths(items: list[tuple[str, dict[str, float]]], s: float) -> list[float]:
        out = []
        for text, cal in items:
            left, _t, right, _b = v7._ink_box(text, font_for(cal, s))
            out.append(right - left)
        return out

    # Re-flow lines that do not fit: wrap words greedily with that line's style.
    if not single_line and max(widths(lines, scale)) > max_width:
        reflowed: list[tuple[str, dict[str, float]]] = []
        for text, cal in lines:
            font = font_for(cal, scale)
            words = text.split()
            current = ""
            for word in words:
                trial = f"{current} {word}".strip()
                left, _t, right, _b = v7._ink_box(trial, font)
                if right - left <= max_width or not current:
                    current = trial
                else:
                    reflowed.append((current, cal))
                    current = word
            if current:
                reflowed.append((current, cal))
        lines = reflowed
    # Still too wide (a single long word): scale down.
    widest = max(widths(lines, scale)) if lines else 1
    if widest > max_width:
        scale *= max_width / widest

    gaps = []
    for i in range(len(cals) - 1):
        gaps.append(max(0.0, cals[i + 1]["ink_top"] - cals[i]["ink_bottom"]) / max(1.0, cals[i]["cap_height"]))
    gap_ratio = float(np.median(gaps)) if gaps else 0.28
    gap_ratio = v7._clamp(gap_ratio, 0.15, 0.9)

    rendered = []
    for text, cal in lines:
        font = font_for(cal, scale)
        left, top, right, bottom = v7._ink_box(text, font)
        rendered.append((text, font, left, top, right, bottom, cal["cap_height"] * scale))
    block_w = max(r[4] - r[2] for r in rendered)
    heights = [r[5] - r[3] for r in rendered]
    gap_px = [gap_ratio * rendered[i][6] for i in range(len(rendered) - 1)]
    block_h = sum(heights) + sum(gap_px)
    pad = 2
    canvas = Image.new("RGBA", (int(math.ceil(block_w)) + 2 * pad, int(math.ceil(block_h)) + 2 * pad), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    y = float(pad)
    alignment = align or layer.element.align
    for index, (text, font, left, top, right, bottom, _cap) in enumerate(rendered):
        ink_w = right - left
        if alignment == "left":
            x = pad - left
        elif alignment == "right":
            x = pad + block_w - right
        else:
            x = pad + (block_w - ink_w) / 2 - left
        draw.text((x, y - top), text, font=font, fill=layer.color + (255,), anchor="ls")
        y += (bottom - top) + (gap_px[index] if index < len(gap_px) else 0)
    return canvas


def render_layer(layer: TextLayer, scale: float, max_width: float, *, single_line: bool = False, align: str | None = None) -> Image.Image:
    """Copy block, or a redrawn button around it."""
    art = getattr(layer, "panel_art", None)
    if art is not None:
        k = min(scale, max_width / art.width)
        return art.resize((max(1, round(art.width * k)), max(1, round(art.height * k))), Image.Resampling.LANCZOS)
    if layer.button is None:
        return render_text_block(layer, scale, max_width, single_line=single_line, align=align)
    bx0, by0, bx1, by1 = layer.button.box
    src_w, src_h = bx1 - bx0, by1 - by0
    label_box = layer.element.box
    pad_x = min(max(4.0, ((label_box[0] - bx0) + (bx1 - label_box[2])) / 2), 0.9 * src_h)
    for _ in range(6):
        label = render_text_block(layer, scale, 10**6, single_line=True, align="center")
        natural = max(label.width + 2 * pad_x * scale, min(src_w * scale, max_width))
        if natural <= max_width + 0.5:
            break
        scale *= max_width / natural
    width = min(natural, max_width)
    height = src_h * scale
    size = (max(1, int(round(width))), max(1, int(round(height))))
    ss = 4  # supersampled shape -> anti-aliased edges at small sizes
    shape = Image.new("RGBA", (size[0] * ss, size[1] * ss), (0, 0, 0, 0))
    ImageDraw.Draw(shape).rounded_rectangle(
        (0, 0, shape.width - 1, shape.height - 1), radius=layer.button.radius * shape.height, fill=layer.button.color + (255,)
    )
    canvas = shape.resize(size, Image.Resampling.LANCZOS)
    canvas.alpha_composite(label, (int(round((canvas.width - label.width) / 2)), int(round((canvas.height - label.height) / 2))))
    return canvas


def _scale_sprite(sprite: Sprite, target_h: float, max_w: float | None = None) -> Image.Image:
    image = sprite.image
    scale = target_h / max(1, image.height)
    if max_w is not None and image.width * scale > max_w:
        scale = max_w / max(1, image.width)
    size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(size, Image.Resampling.LANCZOS)


def _paste(canvas: Image.Image, layer: Image.Image, x: float, y: float) -> None:
    canvas.alpha_composite(layer, (int(round(x)), int(round(y))))


# ---------------------------------------------------------------------------
# Scene: background continuation + placement of the scene group
# ---------------------------------------------------------------------------


def _border_texture(gray: np.ndarray) -> float:
    """High-frequency energy along the image border (0 = smooth sweep)."""
    import cv2  # type: ignore

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    b = max(2, int(0.04 * min(gray.shape)))
    strips = [lap[:b], lap[-b:], lap[:, :b], lap[:, -b:]]
    return float(np.mean([s.mean() for s in strips]))


def _harmonic_fill(canvas: np.ndarray, known: np.ndarray, far_color: np.ndarray | None = None, grain: bool = True) -> np.ndarray:
    """Continue a smooth backdrop (studio sweep, gradient, flat colour) into
    the unknown area as a membrane: the fill matches the known border
    exactly (no seam, no tone jump) and stays smooth further out.  Solved on
    a coarse grid, then relaxed near the seam at full resolution."""
    import cv2  # type: ignore

    h, w = known.shape
    factor = max(1.0, max(h, w) / 180.0)
    sh, sw = max(4, int(round(h / factor))), max(4, int(round(w / factor)))
    weights = cv2.resize(known.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    colour = cv2.resize((canvas * known[..., None]).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    small_known = weights > 0.98
    small = np.where(small_known[..., None], colour / np.maximum(weights, 1e-6)[..., None], 0.0)
    border = small[small_known]
    small[~small_known] = border.mean(axis=0) if border.size else 128.0

    def relax(img: np.ndarray, fixed: np.ndarray, iterations: int, outer: np.ndarray | None = None) -> np.ndarray:
        img = img.copy()
        for _ in range(iterations):
            if outer is None:
                padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")  # Neumann at the canvas edge
            else:
                # The creative's shared backdrop colour lies beyond the edge.
                padded = np.empty((img.shape[0] + 2, img.shape[1] + 2, 3))
                padded[:] = outer
                padded[1:-1, 1:-1] = img
            avg = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4.0
            img = np.where(fixed[..., None], img, avg)
        return img

    small = relax(small, small_known, int(2.5 * max(sw, sh)), far_color)
    up = cv2.resize(small.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)
    result = np.where(known[..., None], canvas, up)
    # Seam relaxation at full resolution.
    dist = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 3)
    band = (dist > 0) & (dist < max(6.0, factor * 2.5))
    if band.any():
        ys, xs = np.nonzero(band)
        y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + 3)
        x0, x1 = max(0, xs.min() - 2), min(w, xs.max() + 3)
        sub = result[y0:y1, x0:x1]
        fixed = ~band[y0:y1, x0:x1]
        result[y0:y1, x0:x1] = relax(sub, fixed, int(3 * max(6.0, factor * 2.5)))
    # Re-apply the source's grain so the continuation is not plastic-smooth.
    known_u8 = known.astype(np.uint8)
    edge_band = (cv2.distanceTransform(known_u8, cv2.DIST_L2, 3) < 12) & known
    if grain and edge_band.sum() > 50:
        gray = canvas.mean(axis=2)
        detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.0)
        values = detail[edge_band]
        grain = float(np.clip(1.4826 * np.median(np.abs(values - np.median(values))), 0.0, 3.0))
        if grain > 0.3:
            noise = np.random.default_rng(5).normal(0, grain, (h, w))
            noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
            ramp = np.clip(dist / 6.0, 0, 1)
            result = result + (noise * ramp)[..., None] * (~known)[..., None]
    return result


def _provider_outpaint(canvas: Image.Image, known: np.ndarray) -> Image.Image | None:
    """Generative continuation for photographic / textured scenes."""
    if os.getenv("ADAPTIFAI_RESIZE_V7_OUTPAINT", "1") == "0" or not os.getenv("OPENAI_API_KEY", "").strip():
        return None
    try:
        import base64
        import io

        from openai import OpenAI  # type: ignore

        w, h = canvas.size
        ratio = w / h
        target = (1536, 1024) if ratio > 1.2 else (1024, 1536) if ratio < 0.83 else (1024, 1024)
        work = canvas.convert("RGB").resize(target, Image.Resampling.LANCZOS)
        hole = Image.fromarray(((~known) * 255).astype(np.uint8)).resize(target, Image.Resampling.NEAREST)
        edit_mask = Image.new("RGBA", target, (0, 0, 0, 255))
        edit_mask.putalpha(Image.eval(hole, lambda v: 0 if v > 127 else 255))
        image_buffer, mask_buffer = io.BytesIO(), io.BytesIO()
        work.save(image_buffer, "PNG")
        edit_mask.save(mask_buffer, "PNG")
        image_buffer.seek(0)
        mask_buffer.seek(0)
        image_buffer.name, mask_buffer.name = "scene.png", "mask.png"
        client = OpenAI(timeout=float(os.getenv("ADAPTIFAI_RESIZE_V7_OUTPAINT_TIMEOUT", "120")))
        result = client.images.edit(
            model=os.getenv("ADAPTIFAI_OPENAI_IMAGE_MODEL", "gpt-image-2"),
            image=image_buffer,
            mask=mask_buffer,
            prompt=(
                "Extend this photograph into the transparent masked areas so it continues seamlessly with the same "
                "lighting, perspective, colours and grain. Do not add any text, letters, logos, people, products or "
                "new objects."
            ),
            size=f"{target[0]}x{target[1]}",
            quality=os.getenv("ADAPTIFAI_OPENAI_IMAGE_QUALITY", "medium"),
        )
        generated = Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json))).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        return _match_generated(np.asarray(canvas.convert("RGB")).astype(np.float64), np.asarray(generated).astype(np.float64), known)
    except Exception as exc:  # pragma: no cover - provider failures
        print(f"[resize-v7] outpaint provider failed, using surface extension: {exc}", flush=True)
        return None


def _match_generated(original: np.ndarray, generated: np.ndarray, known: np.ndarray) -> Image.Image:
    """Generative fills drift in tone.  The provider re-renders the known
    area too, so the drift is measurable there: carry the smooth
    (original - generated) difference into the new area as a membrane, so
    the continuation meets the original exactly at the seam."""
    import cv2  # type: ignore

    diff = np.where(known[..., None], original - generated, 0.0)
    # Only the low-frequency part is a tone drift; details are real content.
    smooth = cv2.GaussianBlur(diff, (0, 0), 6.0)
    weight = cv2.GaussianBlur(known.astype(np.float64), (0, 0), 6.0)
    low = np.where(known[..., None], smooth / np.maximum(weight, 1e-3)[..., None], 0.0)
    inner = known & (cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 3) > 3)
    correction = _harmonic_fill(np.where(inner[..., None], low, 0.0), inner, grain=False)
    corrected = np.clip(generated + correction, 0, 255)
    filled = np.where(known[..., None], original, corrected)
    return Image.fromarray(filled.astype(np.uint8))


@dataclass
class ScenePlacement:
    image: Image.Image
    scale: float
    offset: tuple[float, float]  # area position of the scene crop's origin
    meta: dict[str, Any]


def _overlaps(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


# Manual editor adjustments for the scene (zoom %, shift % of the area).
SCENE_ADJUST: contextvars.ContextVar[dict[str, float]] = contextvars.ContextVar("scene_adjust", default={})


def _touching_edges(model: CreativeModel) -> dict[str, bool]:
    """Sides where the hero is cut by the frame in the source.  Those sides
    must stay cut by the frame: we never invent the missing part of a
    product, a car or a person."""
    W, H = model.size
    hx0, hy0, hx1, hy1 = model.hero_box
    tol_x, tol_y = 0.015 * W, 0.015 * H
    # Only the real image frame counts - a seam with the copy panel does not.
    return {
        "left": hx0 <= tol_x,
        "right": W - hx1 <= tol_x,
        "top": hy0 <= tol_y,
        "bottom": H - hy1 <= tol_y,
    }


def _scene_boxes(model: CreativeModel, with_badges: bool) -> list[Box]:
    boxes = [model.hero_box]
    if with_badges:
        boxes += [badge.box for badge in model.badges if _overlaps(badge.box, model.scene_box)]
    return boxes


def place_scene(
    model: CreativeModel,
    area_w: int,
    area_h: int,
    safe: tuple[float, float, float, float] | None = None,
    *,
    with_badges: bool = True,
    fill: float = 0.94,
    keep_original_scene: bool = False,
    align_base: bool = False,
) -> ScenePlacement:
    """Scale and position the scene so the important content is as large as
    the safe area allows.  The area is covered by cropping where possible;
    only what cannot be covered is continued (flat/smooth backdrops
    analytically, photographs generatively)."""
    original = getattr(model, "original_scene", None) if keep_original_scene else None
    source = original if original is not None else (model.scene_clean if with_badges else model.clean).crop(model.scene_box)
    sx0, sy0 = model.scene_box[0], model.scene_box[1]
    sw, sh = source.size
    protected = _scene_boxes(model, with_badges)
    if original is not None and model.logo is not None and model.logo_home == "scene":
        protected.append(model.logo.box)
    ix0, iy0, ix1, iy1 = _union(protected)
    ix0, iy0, ix1, iy1 = ix0 - sx0, iy0 - sy0, ix1 - sx0, iy1 - sy0
    bx0, by0, bx1, by1 = safe or (0, 0, area_w, area_h)
    limit = min((bx1 - bx0) / max(1, ix1 - ix0), (by1 - by0) / max(1, iy1 - iy0))
    scale = limit * fill
    cover = max(area_w / sw, area_h / sh)
    # If the important content almost fills the area anyway, prefer covering
    # (a slightly bigger hero) over inventing background.
    if scale < cover <= scale * 1.12 and (ix1 - ix0) * cover <= bx1 - bx0 and (iy1 - iy0) * cover <= by1 - by0:
        scale = cover
    adjust = SCENE_ADJUST.get()
    zoom = float(adjust.get("zoom", 1.0) or 1.0)
    scale = min(scale * zoom, limit)
    sw_s, sh_s = sw * scale, sh * scale

    def axis_offset(lo: float, hi: float, i0: float, i1: float, size_scaled: float, area: float) -> float:
        centred = (lo + hi) / 2 - (i0 + i1) / 2 * scale
        keep_a, keep_b = sorted((lo - i0 * scale, hi - i1 * scale))  # important stays in [lo, hi]
        if size_scaled >= area:
            low, high = max(keep_a, area - size_scaled), min(keep_b, 0.0)
            if low <= high:
                return float(min(max(centred, low), high))
            return float(min(max(centred, area - size_scaled), 0.0))
        return float(min(max(centred, keep_a), keep_b))

    ox = axis_offset(bx0, bx1, ix0, ix1, sw_s, area_w)
    oy = axis_offset(by0, by1, iy0, iy1, sh_s, area_h)
    ox += float(adjust.get("dx", 0.0)) / 100.0 * area_w
    if align_base:
        oy = by1 - iy1 * scale
    oy += float(adjust.get("dy", 0.0)) / 100.0 * area_h
    # A hero cut by the source frame stays cut by the new frame.
    edges = _touching_edges(model)
    if edges["left"]:
        ox = min(ox, 0.0)
    if edges["right"]:
        ox = max(ox, area_w - sw_s)
    if edges["top"]:
        oy = min(oy, 0.0)
    if edges["bottom"]:
        oy = max(oy, area_h - sh_s)
    # Keep the protected scene inside its layout area after editor adjustments.
    ox = min(max(ox, bx0 - ix0 * scale), bx1 - ix1 * scale)
    oy = min(max(oy, by0 - iy0 * scale), by1 - iy1 * scale)
    if original is not None or align_base:
        # Where the source photo cuts the subject, keep the cut at the edge
        # shared with the panel. Only exposed background may be outpainted.
        hx0, hy0, hx1, hy1 = model.hero_box
        if hx1 >= model.scene_box[2] - 3:
            ox = area_w - sw_s
        elif hx0 <= sx0 + 3:
            ox = 0.0
        if hy1 >= model.scene_box[3] - 3:
            oy = area_h - sh_s
        elif hy0 <= sy0 + 3:
            oy = 0.0
    if align_base:
        # A source-edge anchor must also respect the reserved brand/offer slot.
        ox = min(max(ox, bx0 - ix0 * scale), bx1 - ix1 * scale)
        oy = min(max(oy, by0 - iy0 * scale), by1 - iy1 * scale)
    resample = Image.Resampling.LANCZOS
    scaled = source.resize((max(1, round(sw_s)), max(1, round(sh_s))), resample)
    meta: dict[str, Any] = {"sceneScale": round(scale, 3), "scene": "cover-crop", "badgesInScene": with_badges}
    if scale > 1.3:
        # Upscaled raster: recover some crispness (copy/logo are vector/sprite anyway).
        scaled = scaled.filter(ImageFilter.UnsharpMask(radius=max(1.0, scale * 0.6), percent=60, threshold=2))
        meta["upscaled"] = round(scale, 2)
        if scale > 2.2:
            meta["warning"] = "source resolution is low for this size"
    canvas = np.zeros((area_h, area_w, 3), dtype=np.float64)
    known = np.zeros((area_h, area_w), dtype=bool)
    px, py = int(round(ox)), int(round(oy))
    cx0, cy0 = max(0, px), max(0, py)
    cx1, cy1 = min(area_w, px + scaled.width), min(area_h, py + scaled.height)
    arr = np.asarray(scaled).astype(np.float64)
    canvas[cy0:cy1, cx0:cx1] = arr[cy0 - py : cy1 - py, cx0 - px : cx1 - px]
    known[cy0:cy1, cx0:cx1] = True
    compact = min(area_w, area_h) <= 100
    if not known.all() and (original is not None or align_base or compact):
        crop = scaled.crop((cx0 - px, cy0 - py, cx1 - px, cy1 - py))
        image = extend_to_frame(crop, area_w, area_h, cx0, cy0, generative=not compact)
        meta["scene"] = "extend-original-photo" if original is not None else "extend-banner-background"
    elif not known.all():
        missing = 1.0 - known.mean()
        texture = _border_texture(np.asarray(scaled.convert("L"), dtype=np.float64))
        meta.update({"scene": "extend-membrane", "missingRatio": round(missing, 3), "borderTexture": round(texture, 2)})
        result = None
        photographic = texture > float(os.getenv("ADAPTIFAI_RESIZE_V7_TEXTURE_FOR_PROVIDER", "6"))
        large = missing > float(os.getenv("ADAPTIFAI_RESIZE_V7_PROVIDER_MISSING", "0.15"))
        shared = _shared_backdrop(model, scaled) is not None  # flat packshot backdrop: membrane is exact
        if (photographic and missing > 0.03) or (large and not shared):
            result = _provider_outpaint(Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)), known)
            if result is not None:
                meta["scene"] = "extend-provider"
        if result is None:
            result = Image.fromarray(np.clip(_harmonic_fill(canvas, known, _shared_backdrop(model, scaled)), 0, 255).astype(np.uint8))
        image = result
    else:
        image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    return ScenePlacement(image=image, scale=scale, offset=(ox, oy), meta=meta)


def _shared_backdrop(model: CreativeModel, scaled: Image.Image) -> np.ndarray | None:
    """Packshot-style creatives: the scene sits on the same flat colour as
    the copy panel.  Continuations must fade into that colour, not into a
    shadow or vignette at the scene edge."""
    if model.panel is None:
        return None
    arr = np.asarray(scaled.convert("RGB")).astype(np.float64)
    b = max(2, int(0.04 * min(arr.shape[:2])))
    edges = {"left": arr[:, :b], "right": arr[:, -b:], "top": arr[:b], "bottom": arr[-b:]}
    seam = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}.get(model.panel.side)
    # The scene edge facing the panel.
    side = {"left": "left", "right": "right", "top": "top", "bottom": "bottom"}.get(model.panel.side)
    strip = edges.get(side or "", None)
    if strip is None:
        return None
    colour = np.array(model.panel.color, dtype=np.float64)
    if np.linalg.norm(np.median(strip.reshape(-1, 3), axis=0) - colour) < 18:
        return colour
    del seam
    return None


def _brand_art(model: CreativeModel) -> Image.Image:
    """Recover brand colours from the source and discard adjacent offer ink."""
    import cv2

    logo = model.logo
    rgba = np.array(logo.image)
    x, y, right, bottom = logo.box
    sx, sy = model.scene_box[:2]
    photo = model.original_scene
    crop = photo.crop((x - sx, y - sy, right - sx, bottom - sy))
    source = np.asarray(crop, dtype=np.float32)
    alpha = rgba[:, :, 3]
    # A palette fitted to white lettering can lose a coloured accent.
    # Restore source pixels of the same hue next to the existing brand mark.
    chroma = source.max(axis=2) - source.min(axis=2)
    seeds = (alpha > 60) & (chroma > 85)
    if seeds.sum() > 3:
        accent = np.median(source[seeds], axis=0)
        accent_mask = np.linalg.norm(source - accent, axis=2) < 52
        close = cv2.dilate((alpha > 36).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        recover = accent_mask & close
        rgba[recover, :3] = source[recover]
        alpha[recover] = 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 32).astype(np.uint8))
    for badge in model.badges:
        if not _overlaps(logo.box, badge.box):
            continue
        for label in range(1, n):
            lx, ly, w, h, _ = stats[label]
            if (
                badge.box[0] <= x + lx
                and x + lx + w <= badge.box[2]
                and badge.box[1] <= y + ly
                and y + ly + h <= badge.box[3]
            ):
                alpha[cv2.dilate((labels == label).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    image = Image.fromarray(rgba)
    return image.crop(image.getbbox()) if image.getbbox() else logo.image


def _framed_offer(sprite: Sprite) -> Image.Image:
    """Separate original type from an open-top outline occluded by the product.
    Only reconstruct an outline when both the long side and split top exist."""
    import cv2

    art = sprite.image
    w, h = art.size
    alpha = np.asarray(art.getchannel("A"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 48).astype(np.uint8))
    frames = [
        i
        for i in range(1, n)
        if stats[i, 0] < w * 0.12 and stats[i, 3] > h * 0.7 and stats[i, 4] < 0.28 * stats[i, 2] * stats[i, 3]
    ]
    if not frames:
        return art
    frame = labels == frames[0]
    groups = []
    for i in range(1, n):
        x, y, cw, ch, count = stats[i]
        if 0.12 * w < x + cw / 2 < 0.92 * w and 0.065 * h < ch < 0.57 * h and count > 0.17 * cw * ch:
            groups.append(i)
    cap = [i for i in groups if stats[i, 1] < h * 0.11 and stats[i, 3] < h * 0.25]
    if not cap or len(groups) <= len(cap) or not frame[: round(h * 0.22), : round(w * 0.45)].any():
        return art
    tx0 = min(stats[i, 0] for i in cap)
    tx1 = max(stats[i, 0] + stats[i, 2] for i in cap)
    # The open label interrupts the top stroke; its centre locates the missing corner.
    top_y = int(np.argmax(frame[: max(2, round(0.21 * h)), : max(2, round(tx0 * 0.9))].sum(axis=1)))
    if frame[top_y, :tx0].sum() < 0.12 * w or tx0 < 0.26 * w or frame[top_y, tx0:tx1].mean() > 0.15:
        return art
    lefts = []
    for row in range(round(h * 0.24), round(h * 0.74)):
        ink = np.flatnonzero(frame[row, : max(2, round(w * 0.28))])
        if ink.size:
            lefts.append((row, ink[0], ink[-1] - ink[0] + 1))
    if len(lefts) < h * 0.3:
        return art
    ys, xs, thicknesses = np.asarray(lefts).T
    slope, intercept = np.polyfit(ys, xs, 1)
    if abs(slope) > 0.5:
        return art
    top_left = int(round(intercept + slope * top_y))
    bottom_y = int(np.argmax(frame[round(0.79 * h) :, : max(2, round(0.40 * w))].sum(axis=1)) + round(0.79 * h))
    thickness = max(1, round(float(np.median(thicknesses))))
    top_right = int(tx0 + tx1 - top_left)
    dx = round(slope * (bottom_y - top_y))
    width = max(w, int(top_right + max(0, dx) + thickness + 1))
    type_mask = cv2.dilate(np.isin(labels, groups).astype(np.uint8), np.ones((3, 3), np.uint8))
    letters = art.copy()
    letters.putalpha(Image.fromarray(type_mask * alpha))
    result = Image.new("RGBA", (width, max(bottom_y + thickness, letters.getbbox()[3])))
    ink = np.asarray(art)[frame & (alpha > 100)]
    if len(ink) == 0:
        return art
    color = tuple(int(v) for v in np.median(ink, axis=0))
    gap = max(2, round(w * 0.025))
    ImageDraw.Draw(result).line(
        [
            (tx0 - gap, top_y),
            (top_left, top_y),
            (top_left + dx, bottom_y),
            (top_right + dx, bottom_y),
            (top_right, top_y),
            (tx1 + gap, top_y),
        ],
        fill=color,
        width=thickness,
    )
    result.alpha_composite(letters)
    return result


def _movable_offer(model: CreativeModel) -> Sprite | None:
    photo = getattr(model, "original_scene", None)
    if photo is None or model.logo is None or model.logo_home != "scene" or model.hero_box == model.scene_box:
        return None
    offers = [
        (b, attached)
        for b, attached in zip(model.badges, model.attached_badges)
        if _overlaps(b.box, model.scene_box)
    ]
    if (
        len(offers) == 1
        and not offers[0][1]
        and photo.size == (model.scene_box[2] - model.scene_box[0], model.scene_box[3] - model.scene_box[1])
    ):
        return offers[0][0]
    return None


def _campaign_scene(
    model: CreativeModel, w: int, h: int, offer: Sprite, *, banner: bool = False
) -> ScenePlacement:
    """Give the product the photographic area, then anchor brand and offer independently."""
    pad = max(3, round(min(w, h) * (0.045 if not banner else 0.055)))
    cut_right = model.hero_box[2] >= model.scene_box[2] - 3
    logo = _brand_art(model)
    badge = _framed_offer(offer)

    def fitted(art: Image.Image, mw: float, mh: float) -> Image.Image:
        k = min(mw / art.width, mh / art.height)
        return art.resize((max(1, round(k * art.width)), max(1, round(k * art.height))), Image.Resampling.LANCZOS)

    hx, hy, hx1, hy1 = model.hero_box
    right = w if cut_right else w - pad
    lx, ly = pad, pad
    if banner:
        logo = fitted(logo, w * .20, h * .58)
        badge = fitted(badge, w * .31, h * .82)
        bx, by = lx + logo.width + pad, (h - badge.height) // 2
        ly = (h - logo.height) // 2
        safe = (bx + badge.width + pad, 0, right, h)
    else:
        logo = fitted(logo, w * .23, h * .22)
        # Compare a top row with a side column. Each reserves real space for
        # the entire offer outline before fitting the subject, including on edits.
        choices = []
        for share in (.34, .40, .46):
            badge_size = fitted(badge, w * share, h * .38)
            bw, bh = badge_size.size
            header = (pad, pad + max(logo.height, bh) + pad, right, h)
            column = (pad + max(logo.width, bw) + pad, pad, right, h)
            for bounds, x, y in ((header, w - pad - bw, pad),
                                 (column, pad, max(ly + logo.height + pad, (h - bh) // 2))):
                scale = min((bounds[2]-bounds[0])/(hx1-hx), (bounds[3]-bounds[1])/(hy1-hy))
                if scale > 0 and y + bh <= h - pad and not _overlaps(
                    (lx, ly, lx + logo.width, ly + logo.height), (x, y, x + bw, y + bh)
                ):
                    # Prefer a prominent subject once the offer is comfortably readable.
                    score = scale * (bw / w) ** .55
                    choices.append((score, bounds, x, y, badge_size))
        _, safe, bx, by, badge = max(choices, key=lambda entry: entry[0])
    placement = place_scene(model, w, h, safe, with_badges=False, fill=.995, align_base=True)
    canvas = placement.image.convert("RGBA")
    _paste(canvas, logo, lx, ly)
    _paste(canvas, badge, bx, by)
    placement.image = canvas
    hx, hy, hx1, hy1 = model.hero_box
    sx, sy = model.scene_box[:2]
    ox, oy = placement.offset
    placement.meta.update(
        {
            "badgeMode": "separate-from-hero",
            "badgesInScene": True,
            "brandBox": [lx, ly, lx + logo.width, ly + logo.height],
            "offerBox": [bx, by, bx + badge.width, by + badge.height],
            "heroBox": [
                round(ox + (hx - sx) * placement.scale),
                round(oy + (hy - sy) * placement.scale),
                round(ox + (hx1 - sx) * placement.scale),
                round(oy + (hy1 - sy) * placement.scale),
            ],
        }
    )
    return placement


def _scene_with_badges(
    model: CreativeModel,
    canvas: Image.Image,
    area: Box,
    safe: tuple[float, float, float, float],
    meta: dict[str, Any],
) -> ScenePlacement:
    """Fit the hero and its scene offers together in the reserved space."""
    ax0, ay0, ax1, ay1 = area
    offer = _movable_offer(model)
    if offer is not None:
        placement = _campaign_scene(model, ax1 - ax0, ay1 - ay0, offer)
        canvas.paste(placement.image, (ax0, ay0))
        return placement
    placement = place_scene(model, ax1 - ax0, ay1 - ay0, safe, with_badges=True, keep_original_scene=True)
    canvas.paste(placement.image, (ax0, ay0))
    meta["badgeMode"] = "on-scene"
    return placement


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _source_reference(model: CreativeModel) -> float:
    return float(min(model.size))


def _text_layers(model: CreativeModel, max_priority: int) -> list[TextLayer]:
    return [layer for layer in model.texts if layer.priority <= max_priority]


def _stack_height(layers: list[Image.Image], gaps: list[float]) -> float:
    return sum(layer.height for layer in layers) + sum(gaps)


def _layer_cap(layer: TextLayer) -> float:
    return max((c["cap_height"] for c in layer.calibrations), default=10.0)


def _layer_scale(layer: TextLayer, scale: float, min_cap: float) -> float:
    """Buttons never shrink below a readable label."""
    if layer.button is not None:
        return min(max(scale, min_cap / max(1.0, _layer_cap(layer))), scale * 1.5)
    return scale


def _fit_stack(
    model: CreativeModel, layers: list[TextLayer], bw: float, bh: float, min_cap: float = 0.0
) -> tuple[float, list[Image.Image], list[float]] | None:
    widest = max((l.box[2] - l.box[0]) for l in layers)
    low, high = 0.03, min(4.0, bw / max(1, widest) * 1.3)
    best = None
    for _ in range(16):
        mid = (low + high) / 2
        images = [render_layer(layer, _layer_scale(layer, mid, min_cap), bw) for layer in layers]
        gaps = _source_gaps(layers, mid)
        if _stack_height(images, gaps) <= bh and max(im.width for im in images) <= bw + 1:
            best = (mid, images, gaps)
            low = mid
        else:
            high = mid
    return best


def _headline_cap(layers: list[TextLayer], scale: float) -> float:
    headline = next((l for l in layers if l.priority == 1 and l.button is None), None) or next((l for l in layers if l.button is None), layers[0])
    return max((c["cap_height"] for c in headline.calibrations), default=0.0) * scale


def _compose_text_stack(
    model: CreativeModel,
    box: tuple[float, float, float, float],
    *,
    align: str = "center",
    target_cap: float | None = None,
    retain_copy: bool = False,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Fit the copy into `box`. Keep as much copy as possible while the
    headline stays at a readable size; drop fine print first."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    W_ref = min(bw, bh) if target_cap is None else 0
    target = target_cap if target_cap is not None else 0.08 * W_ref
    min_legible = 7.0 if retain_copy else max(7.0, 0.22 * target)
    options = []
    for max_priority in (3, 2, 1):
        layers = _text_layers(model, max_priority)
        if not layers or (options and len(layers) == len(options[-1][1])):
            continue
        fitted = _fit_stack(model, layers, bw, bh, min_legible)
        # Secondary copy that would be unreadable is dropped, not shrunk.
        while fitted is not None:
            tiny = [l for l in layers if l.priority > 1 and _layer_cap(l) * fitted[0] < min_legible]
            if not tiny:
                break
            layers = [l for l in layers if l not in tiny]
            fitted = _fit_stack(model, layers, bw, bh, min_legible) if layers else None
        if fitted is None:
            continue
        if options and [l.element.id for l in layers] == [l.element.id for l in options[-1][1]]:
            continue
        options.append((max_priority, layers, fitted, _headline_cap(layers, fitted[0])))
    if not options:
        return None, {"textScale": 0, "keptPriority": 0}
    readable = max(9.0, target * 0.55) if retain_copy else target
    chosen = next((option for option in options if option[3] >= readable), max(options, key=lambda o: o[3]))
    max_priority, layers, (scale, images, gaps), cap = chosen
    total = _stack_height(images, gaps)
    stack = Image.new("RGBA", (max(1, int(bw)), int(math.ceil(total)) + 1), (0, 0, 0, 0))
    y = 0.0
    for index, image in enumerate(images):
        x = 0 if align == "left" else (bw - image.width) if align == "right" else (bw - image.width) / 2
        _paste(stack, image, x, y)
        y += image.height + (gaps[index] if index < len(gaps) else 0)
    return stack, {
        "textScale": round(scale, 3),
        "keptPriority": max(layer.priority for layer in layers),
        "headlineCap": round(cap, 1),
        "elements": [l.element.id for l in layers],
    }


def _source_gaps(layers: list[TextLayer], scale: float) -> list[float]:
    gaps = []
    for a, b in zip(layers, layers[1:]):
        gap = max(0.0, b.box[1] - a.box[3])
        ref = max(8.0, (a.box[3] - a.box[1]) * 0.35)
        gaps.append(v7._clamp(gap, ref * 0.6, ref * 1.8) * scale)
    return gaps



def _target_cap(model: CreativeModel, W: int, H: int) -> float:
    """Headline cap height to aim for: the source's proportion, a little
    smaller (the hero gets the room), never below a legible floor."""
    headline = next((l for l in model.texts if l.priority == 1 and l.button is None), None)
    if headline is None or not headline.calibrations:
        return 0.04 * min(W, H)
    ratio = max(c["cap_height"] for c in headline.calibrations) / _source_reference(model)
    return max(9.0, 0.66 * ratio * min(W, H))


def _logo_image(model: CreativeModel, W: int, H: int, max_w: float) -> Image.Image | None:
    """Logo keeps its share of the canvas (by the shorter side), within
    sensible bounds; sprites are never upscaled beyond 2.2x."""
    if model.logo is None:
        return None
    m = min(W, H)
    share = model.logo.image.height / _source_reference(model)
    target = v7._clamp(share * m, 0.04 * m, 0.13 * m)
    target = min(target, model.logo.image.height * 2.2)
    return _scale_sprite(model.logo, target, max_w=max_w)


def _logo_corner(model: CreativeModel) -> tuple[str, str]:
    if model.logo is None:
        return ("left", "top")
    cx = (model.logo.box[0] + model.logo.box[2]) / 2 / model.size[0]
    cy = (model.logo.box[1] + model.logo.box[3]) / 2 / model.size[1]
    return ("left" if cx < 0.4 else "right" if cx > 0.6 else "center", "top" if cy < 0.5 else "bottom")


def _logo_rect(model: CreativeModel, canvas_size: tuple[int, int], area: tuple[float, float, float, float]) -> tuple[Image.Image, tuple[float, float, float, float]] | None:
    W, H = canvas_size
    ax0, ay0, ax1, ay1 = area
    logo = _logo_image(model, W, H, (ax1 - ax0) * 0.42)
    if logo is None:
        return None
    margin = 0.05 * min(W, H)
    horiz, vert = _logo_corner(model)
    x = ax0 + margin if horiz == "left" else (ax1 - margin - logo.width if horiz == "right" else ax0 + (ax1 - ax0 - logo.width) / 2)
    y = ay0 + margin if vert == "top" else ay1 - margin - logo.height
    return logo, (x, y, x + logo.width, y + logo.height)


def placement_content_box(width: int, height: int, zones: list[dict[str, Any]]) -> Box:
    """Reserve the cheapest enclosing edge strip for each platform overlay."""
    left, top, right, bottom = 0, 0, width, height
    for zone in zones:
        x, y = zone["x"], zone["y"]
        end_x, end_y = x + zone["width"], y + zone["height"]
        candidates = []
        if x <= 0 and end_x < 100:
            candidates.append((end_x, "left"))
        if end_x >= 100 and x > 0:
            candidates.append((100 - x, "right"))
        if y <= 0 and end_y < 100:
            candidates.append((end_y, "top"))
        if end_y >= 100 and y > 0:
            candidates.append((100 - y, "bottom"))
        if not candidates:
            continue
        depth, edge = min(candidates)
        if edge == "left":
            left = max(left, math.ceil(width * depth / 100))
        elif edge == "right":
            right = min(right, width - math.ceil(width * depth / 100))
        elif edge == "top":
            top = max(top, math.ceil(height * depth / 100))
        else:
            bottom = min(bottom, height - math.ceil(height * depth / 100))
    return left, top, right, bottom


def extend_to_frame(image: Image.Image, width: int, height: int, left: int, top: int, *, generative: bool = True) -> Image.Image:
    """Continue the backdrop through the overlay margins and preserve every fitted pixel."""
    rgb = image.convert("RGB")
    if rgb.size == (width, height):
        return rgb
    right, bottom = width - left - rgb.width, height - top - rgb.height
    src = np.asarray(rgb)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    inner = canvas[top:top + rgb.height]
    inner[:, left:left + rgb.width] = src

    def extend_edge(rows: np.ndarray, target: np.ndarray) -> None:
        # Row zero is the seam. Extrapolate its low-frequency lighting gradient
        # with bounded falloff. A solid colour panel stays exactly solid.
        if not len(target):
            return
        depth = min(12, len(rows) - 1)
        edge = rows[0].astype(np.float32)
        import cv2  # type: ignore

        # Continue the lighting, without dragging individual JPEG/noise pixels
        # into long parallel lines. Bilateral filtering respects panel edges.
        smooth = cv2.bilateralFilter(np.ascontiguousarray(edge[None]), 31, 24, 12)[0]
        inside = cv2.bilateralFilter(np.ascontiguousarray(rows[depth:depth + 1].astype(np.float32)), 31, 24, 12)[0]
        # Carry luminance across the seam. Extrapolating JPEG chroma noise
        # independently per channel gives neutral studio backdrops a colour cast.
        slope = ((smooth - inside) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))[:, None] / max(1, depth)
        distance = np.arange(1, len(target) + 1, dtype=np.float32)
        falloff = 32 * (1 - np.exp(-distance / 32))
        # Fine texture at the seam should dissipate with distance. Carrying one
        # scanline through the entire overlay band creates vertical streaks.
        broad = cv2.bilateralFilter(smooth[None], 91, 18, 36)[0]
        for d, (row, step) in enumerate(zip(target, falloff), 1):
            base = broad + (smooth-broad)*math.exp(-d/24) + (edge - smooth) * math.exp(-d / 3)
            row[:] = np.rint(np.clip(base + np.clip(slope * step, -16, 16), 0, 255))

    # Fill horizontal margins first so the vertical extension includes corners.
    extend_edge(src.swapaxes(0, 1), inner[:, :left][:, ::-1].swapaxes(0, 1))
    extend_edge(src[:, ::-1].swapaxes(0, 1), inner[:, left + rgb.width:].swapaxes(0, 1))
    extend_edge(inner, canvas[:top][::-1])
    extend_edge(inner[::-1], canvas[top + rgb.height:])
    frame = Image.fromarray(canvas)
    borders = [strip for margin, strip in (
        (top, src[:12]), (bottom, src[-12:]), (left, src[:, :12]), (right, src[:, -12:])
    ) if margin]
    threshold = float(os.getenv("ADAPTIFAI_RESIZE_V7_TEXTURE_FOR_PROVIDER", "6"))
    if generative and any(_border_texture(strip.mean(axis=2)) > threshold for strip in borders):
        known = np.zeros((height, width), dtype=bool)
        known[top:top + rgb.height, left:left + rgb.width] = True
        generated = _provider_outpaint(frame, known)
        if generated is not None:
            generated.paste(rgb, (left, top))
            return generated
    return frame


def preserve_source(source: Image.Image, width: int, height: int, content_box: Box | None) -> Image.Image:
    left, top, right, bottom = content_box or (0, 0, width, height)
    scale = min((right - left) / source.width, (bottom - top) / source.height)
    fitted = source.resize((max(1, int(source.width * scale)), max(1, int(source.height * scale))), Image.Resampling.LANCZOS)
    return extend_to_frame(fitted, width, height, left + (right - left - fitted.width) // 2, top + (bottom - top - fitted.height) // 2)


def compose(
    model: CreativeModel, W: int, H: int, *, content_box: Box | None = None, native_cta: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    if native_cta:
        model = replace(model, texts=[layer for layer in model.texts if layer.role not in {"cta", "button"} and layer.button is None])
    frame_w, frame_h = W, H
    left, top, right, bottom = content_box or (0, 0, W, H)
    W, H = right - left, bottom - top
    has_overlays = (left, top, right, bottom) != (0, 0, frame_w, frame_h)
    ratio = W / H
    meta: dict[str, Any] = {"width": W, "height": H, "ratio": round(ratio, 3), "scaleFactor": round(min(W / model.size[0], H / model.size[1]), 3)}
    if ratio >= 3.0 and (W, H) != model.size:
        family = "banner"
    elif not has_overlays and not SCENE_ADJUST.get() and model.size[0] * H == model.size[1] * W:
        family = "same-aspect"
    elif model.panel is not None and model.panel.side != "full":
        family = "stack" if ratio < 1.3 else "side"
    else:
        family = "overlay"
    meta["family"] = family
    meta["nativeCta"] = native_cta
    if family == "same-aspect":
        canvas = _compose_same_aspect(model, W, H, meta)
    elif family == "banner":
        canvas = _compose_banner(model, W, H, meta)
    elif family == "stack":
        canvas = _compose_stack(model, W, H, meta)
    elif family == "side":
        canvas = _compose_side(model, W, H, meta)
    else:
        canvas = _compose_overlay(model, W, H, meta)
    meta.update({"width": frame_w, "height": frame_h, "ratio": round(frame_w / frame_h, 3)})
    if has_overlays:
        meta["safeContentBox"] = [left, top, right, bottom]
    return extend_to_frame(canvas, frame_w, frame_h, left, top), meta


def _compose_same_aspect(model: CreativeModel, W: int, H: int, meta: dict[str, Any]) -> Image.Image:
    """Same proportions: keep the designer's layout exactly; only scale.
    Copy, buttons and logo are re-set/redrawn so they stay sharp when the
    target is larger than the upload."""
    sw, sh = model.size
    k = max(W / sw, H / sh)
    background = model.scene_clean.resize((round(sw * k), round(sh * k)), Image.Resampling.LANCZOS)
    if k > 1.3:
        background = background.filter(ImageFilter.UnsharpMask(radius=max(1.0, k * 0.6), percent=60, threshold=2))
    ox, oy = (background.width - W) / 2, (background.height - H) / 2
    canvas = background.crop((int(ox), int(oy), int(ox) + W, int(oy) + H)).convert("RGBA")
    m = min(W, H)
    min_legible = max(7.0, 0.022 * m)
    if model.logo is not None:
        logo = _scale_sprite(model.logo, model.logo.image.height * k)
        _paste(canvas, logo, model.logo.box[0] * k - ox, model.logo.box[1] * k - oy)
    for layer in model.texts:
        if layer.priority > 1 and _layer_cap(layer) * k < min_legible:
            continue  # unreadable at this size: fine print is dropped, not shrunk to dust
        image = render_layer(layer, _layer_scale(layer, k, min_legible), (layer.box[2] - layer.box[0]) * k * 1.15 + 4)
        bx0, by0, bx1, by1 = layer.box
        cx = (bx0 + bx1) / 2 * k - ox
        if layer.element.align == "left" and layer.button is None:
            x = bx0 * k - ox
        elif layer.element.align == "right" and layer.button is None:
            x = bx1 * k - ox - image.width
        else:
            x = cx - image.width / 2
        y = (by0 + by1) / 2 * k - oy - image.height / 2
        _paste(canvas, image, x, y)
    meta.update({"scale": round(k, 3)})
    if k > 2.2:
        meta["warning"] = "source resolution is low for this size"
    return canvas


def _fit_copy_art(art: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / art.width, height / art.height)
    return art.resize(
        (max(1, round(scale * art.width)), max(1, round(scale * art.height))), Image.Resampling.LANCZOS
    )


def _reflow_art(layer: TextLayer, width: int, height: int, background: tuple[int, int, int]) -> Image.Image:
    """Rewrap source lettering at word spaces while retaining its glyphs, weight and punctuation."""
    art = layer.panel_art
    original = _fit_copy_art(art, width, height)
    lines = layer.element.source_lines
    # Geometric word slicing scans left to right and inserts word spaces.
    # Keep the original lettering intact where that would change reading order.
    text = " ".join(lines)
    if v7._script_of(text) == "cjk" or any(unicodedata.bidirectional(c) in {"R", "AL"} for c in text):
        return original
    if layer.role == "headline" and any(line.rstrip().endswith((".", "!", "?")) for line in lines[:-1]):
        return original
    if not 2 <= len(lines) <= 5 or len(" ".join(lines).split()) > 20:
        return original
    ink = np.abs(np.asarray(art)[:, :, :3].astype(np.int16) - background).max(axis=2) > 46
    occupied = np.flatnonzero(ink.any(axis=1))
    bands = np.split(occupied, np.where(np.diff(occupied) > 1)[0] + 1)
    if len(bands) != len(lines):
        # A comma or descender can bridge an otherwise empty gutter.
        density = ink.sum(axis=1)
        cuts = []
        for i in range(1, len(lines)):
            middle = art.height * i / len(lines)
            radius = art.height * 0.16 / len(lines)
            lo, hi = max(1, int(middle - radius)), min(art.height, int(middle + radius) + 1)
            if lo >= hi:
                return original
            cut = lo + int(np.argmin(density[lo:hi]))
            if density[cut] > art.width * 0.07:
                return original
            cuts.append(cut)
        bands = [b[ink[b].any(axis=1)] for b in np.split(np.arange(art.height), cuts)]
    if any(len(b) < 2 for b in bands):
        return original
    words = []
    spaces = []
    for band, line in zip(bands, lines):
        xs = np.flatnonzero(ink[band].any(axis=0))
        count = len(line.split())
        gaps = np.diff(xs)
        if count > 1:
            breaks = sorted(np.argsort(gaps)[-(count - 1) :])
            if len(breaks) != count - 1 or min(gaps[breaks]) < max(2, len(band) * 0.08):
                return original
            spaces.extend(gaps[breaks])
            runs = np.split(xs, np.array(breaks) + 1)
        else:
            runs = [xs]
        words.extend(art.crop((r[0], band[0], r[-1] + 1, band[-1] + 1)) for r in runs)
    word_gap = max(2, round(float(np.median(spaces)) if spaces else np.median([len(b) for b in bands]) * 0.22))
    line_gap = max(2, round(np.median([b[0] - a[-1] - 1 for a, b in zip(bands, bands[1:])])))
    # Each distinct contiguous phrase width is a possible wrapping threshold.
    widths = {
        sum(im.width for im in words[i:j]) + (j - i - 1) * word_gap
        for i in range(len(words))
        for j in range(i + 1, len(words) + 1)
    }
    best = min(width / art.width, height / art.height)
    chosen = None
    for limit in sorted(widths):
        rows = [[]]
        row_w = 0
        for word in words:
            if rows[-1] and row_w + word_gap + word.width > limit:
                rows.append([])
                row_w = 0
            row_w += word.width + (word_gap if rows[-1] else 0)
            rows[-1].append(word)
        sizes = [(sum(im.width for im in r) + (len(r) - 1) * word_gap, max(im.height for im in r)) for r in rows]
        w, h = max(a for a, b in sizes), sum(b for a, b in sizes) + (len(rows) - 1) * line_gap
        scale = min(width / w, height / h)
        if scale > best * 1.035:
            chosen = rows, sizes, w, h
            best = scale
    if chosen is None:
        return original
    rows, sizes, w, h = chosen
    merged = Image.new("RGBA", (w, h), background + (255,))
    y = 0
    for row, (rw, rh) in zip(rows, sizes):
        x = (w - rw) // 2
        for word in row:
            merged.paste(word, (x, y + rh - word.height))
            x += word.width + word_gap
        y += rh + line_gap
    return _fit_copy_art(merged, width, height)


def _campaign_copy(model: CreativeModel, width: int, height: int) -> tuple[Image.Image, dict[str, Any]] | None:
    head = [l for l in model.texts if l.role == "headline"]
    actions = [l for l in model.texts if l.button or l.role == "cta"]
    body = [l for l in model.texts if l.role not in {"headline", "cta"} and not l.button and l.priority < 3]
    foot = [l for l in model.texts if l.priority == 3]
    if len(head) != 1 or len(body) != 1 or len(actions) > 1 or len(foot) > 1:
        return None
    color = model.panel.color
    gap = max(3, round(min(width, height) * 0.027))
    footer = _fit_copy_art(foot[0].panel_art, round(width * 0.73), max(1, round(height * 0.06))) if foot else None
    main_h = height - (footer.height + gap if footer else 0)
    # Across a broad panel the supporting message and button share a baseline,
    # freeing the full width and most of the height for the headline.
    wide = bool(actions) and width / main_h > 1.65 and len(body[0].element.source_lines) > 1
    title_share = 0.72 if wide else (0.52 if len(body[0].element.source_lines) > 1 else 0.64)
    if not actions:
        title_share = .67 if len(body[0].element.source_lines) > 1 else .75
    title_h = round(main_h * title_share)
    title = _reflow_art(head[0], width, title_h, color)
    rest = main_h - title.height - gap
    if not actions:
        support = _reflow_art(body[0], width, rest, color)
        support_h = support.height
    elif wide:
        action = _fit_copy_art(actions[0].panel_art, round(width * 0.38), rest)
        support = _reflow_art(body[0], width - action.width - 2 * gap, rest, color)
        support_h = max(action.height, support.height)
    else:
        action = _fit_copy_art(
            actions[0].panel_art, round(width * 0.76), max(1, round(min(main_h * 0.20, rest * 0.53)))
        )
        support = _reflow_art(body[0], width, max(1, rest - action.height - gap), color)
        support_h = support.height + gap + action.height
    ink_h = title.height + gap + support_h + (footer.height + gap if footer else 0)
    stack = Image.new("RGBA", (width, ink_h))
    _paste(stack, title, (width - title.width) / 2, 0)
    y = title.height + gap
    if wide:
        x = (width - support.width - action.width - 2 * gap) / 2
        _paste(stack, support, x, y + (support_h - support.height) / 2)
        _paste(stack, action, x + support.width + 2 * gap, y + (support_h - action.height) / 2)
    else:
        _paste(stack, support, (width - support.width) / 2, y)
        if actions:
            _paste(stack, action, (width - action.width) / 2, y + support.height + gap)
    if footer:
        _paste(stack, footer, (width - footer.width) / 2, ink_h - footer.height)
    return stack, {
        "elements": [l.element.id for l in model.texts],
        "copyRenderer": "reflowed-source-art",
        "headlineSize": [title.width, title.height],
        "supportSize": [support.width, support.height],
    }


def _original_copy_stack(model: CreativeModel, width: int, height: int) -> tuple[Image.Image, dict[str, Any]]:
    """Size each original typographic unit for its role, then center the stack.
    A tall source's fine print and line spacing must not set its headline size."""
    campaign = _campaign_copy(model,width,height)
    if campaign is not None:
        return campaign
    rows = []
    for layer in model.texts:
        art = layer.panel_art
        if layer.role == "headline":
            max_width, max_height = width, height * 0.58
        elif layer.button or layer.role == "cta":
            max_width, max_height = width * 0.54, height * 0.20
        elif layer.priority == 3:
            max_width, max_height = width * 0.62, height * 0.08
        else:
            max_width, max_height = width * 0.88, height * 0.24
        k = min(max_width / art.width, max_height / art.height, 3.0)
        rows.append((art, k))
    gap = min(14, max(4, round(height * 0.026)))
    available = max(1, height - gap * (len(rows) - 1))
    fit = min(1, available / sum(art.height * k for art, k in rows))
    images = [art.resize((max(1, int(art.width * k * fit)), max(1, int(art.height * k * fit))), Image.Resampling.LANCZOS)
              for art, k in rows]
    stack = Image.new("RGBA", (width, sum(im.height for im in images) + gap * (len(images) - 1)))
    y = 0
    for image in images:
        _paste(stack, image, (width - image.width) / 2, y)
        y += image.height + gap
    return stack, {"elements": [layer.element.id for layer in model.texts], "copyRenderer": "original-artwork"}


def _smallest_panel(model: CreativeModel, W: int, H: int, fractions: list[float], horizontal: bool, reserve: float = 0.0) -> tuple[float, Image.Image | None, dict[str, Any]]:
    """The thinnest copy panel at which the headline is comfortably readable;
    the scene (hero + offer) gets everything else.

    1. Within the source's own panel share: the first size that reaches the
       target headline size (secondary copy that no longer fits is dropped).
    2. Otherwise the panel stays at the source share as long as the
       headline is still clearly readable (>= 55% of the target).
    3. Only then the panel grows.
    """
    target_cap = _target_cap(model, W, H)
    margin = 0.035 * min(W, H)
    panel = model.panel
    source_share = 0.4
    if panel is not None:
        source_share = (panel.box[2] - panel.box[0]) / model.size[0] if horizontal else (panel.box[3] - panel.box[1]) / model.size[1]
    share_cap = max(0.28, min(0.5, source_share + 0.01))

    retain_copy = W * H >= 0.65 * model.size[0] * model.size[1]
    if retain_copy and min(W, H) >= 320 and model.texts and all(getattr(layer, "panel_art", None) is not None for layer in model.texts):
        source_share = ((panel.box[3] - panel.box[1]) / model.size[1] if panel.side in {"top", "bottom"}
                        else (panel.box[2] - panel.box[0]) / model.size[0])
        if horizontal:
            fraction = v7._clamp(source_share, .48, .50)
        elif W < H:
            fraction = v7._clamp(source_share, .32, .35) if not any(l.role in {"cta", "button"} for l in model.texts) else v7._clamp(source_share, .38, .42)
        else:
            fraction = v7._clamp(source_share, .42, .46)
        bw = (W * fraction if horizontal else W) - 2 * margin
        vertical_padding = 1.6 * margin
        if not horizontal and W < H and not any(layer.button or layer.role in {"cta", "button"} for layer in model.texts):
            vertical_padding = max(12, H * .022)
        bh = (H if horizontal else H * fraction) - vertical_padding - reserve
        if bw >= 16 and bh >= 32:
            stack, info = _original_copy_stack(model, int(bw), int(bh))
            return fraction, stack, info

    def attempt(fraction: float) -> tuple[float, Image.Image, dict[str, Any]] | None:
        if horizontal:
            box = (0, 0, W * fraction - 2 * margin, H - 2 * margin - reserve)
        else:
            box = (0, 0, W - 2 * margin, H * fraction - 1.6 * margin - reserve)
        if box[2] <= 10 or box[3] <= 10:
            return None
        stack, smeta = _compose_text_stack(model, box, target_cap=target_cap, retain_copy=retain_copy)
        if stack is None:
            return None
        return fraction, stack, {**smeta, "targetCap": round(target_cap, 1), "panelShareCap": round(share_cap, 3)}

    within = [f for f in fractions if f <= share_cap + 1e-6] or fractions[:1]
    beyond = [f for f in fractions if f > share_cap + 1e-6]
    last = None
    for fraction in within:
        result = attempt(fraction)
        if result is None:
            continue
        last = result
        if result[2]["headlineCap"] >= target_cap:
            return result
    if last is not None and last[2]["headlineCap"] >= max(9.0, 0.55 * target_cap):
        return last
    best = last
    for fraction in beyond:
        result = attempt(fraction)
        if result is None:
            continue
        if best is None or result[2]["headlineCap"] > best[2]["headlineCap"]:
            best = result
        if result[2]["headlineCap"] >= target_cap:
            return result
    if best is None:
        return fractions[-1], None, {}
    return best


def _panel_logo(model: CreativeModel, canvas_size: tuple[int, int]) -> Image.Image | None:
    if model.logo is None or model.logo_home != "panel":
        return None
    W, H = canvas_size
    return _logo_image(model, W, H, W * 0.4)


def _panel_footer(model: CreativeModel, W: int, H: int) -> Image.Image | None:
    badges = []
    for badge in model.badges:
        if _overlaps(badge.box, model.scene_box):
            continue
        x0, y0, x1, y1 = badge.box
        # The complete original fine-print row may already contain this stamp.
        if any(getattr(layer, "panel_art", None) is not None and layer.box[0] <= x0 + 3
               and layer.box[1] <= y0 + 3 and layer.box[2] >= x1 - 3 and layer.box[3] >= y1 - 3 for layer in model.texts):
            continue
        badges.append(badge)
    if not badges:
        return None
    rows = []
    for badge in badges:
        # A disclosure printed on a flat panel belongs on that same colour.
        original = Sprite(model.scene_clean.crop(badge.box).convert("RGBA"), badge.box)
        rows.append(_scale_sprite(original, min(H * 0.045, badge.image.height * 1.3), W * 0.25 / len(badges)))
    row = Image.new("RGBA", (sum(im.width for im in rows), max(im.height for im in rows)))
    x = 0
    for im in rows:
        _paste(row, im, x, (row.height - im.height) / 2)
        x += im.width
    return row


def _compose_stack(model: CreativeModel, W: int, H: int, meta: dict[str, Any]) -> Image.Image:
    panel = model.panel
    assert panel is not None
    canvas = Image.new("RGBA", (W, H), panel.color + (255,))
    margin = 0.035 * min(W, H)
    panel_on_top = panel.side == "top"
    panel_logo = _panel_logo(model, (W, H))
    logo_space = panel_logo.height + margin * 0.6 if panel_logo is not None else 0.0
    footer = _panel_footer(model, W, H)
    footer_space = footer.height + margin * 0.3 if footer is not None else 0.0
    reserve = logo_space + footer_space
    fraction, stack, smeta = _smallest_panel(model, W, H, [0.2, 0.23, 0.26, 0.3, 0.34, 0.38, 0.43, 0.5], horizontal=False, reserve=reserve)
    panel_h = int(round(H * fraction))
    scene_h = H - panel_h
    scene_y = panel_h if panel_on_top else 0
    scene_area = (0, scene_y, W, scene_y + scene_h)
    logo_rect = _logo_rect(model, (W, H), scene_area) if model.logo_home == "scene" and getattr(model, "original_scene", None) is None else None
    top_band, bottom_band = margin * 0.5, scene_h - margin * 0.5
    if logo_rect is not None:
        if _logo_corner(model)[1] == "top":
            top_band = logo_rect[1][3] - scene_y + margin * 0.4
        else:
            bottom_band = logo_rect[1][1] - scene_y - margin * 0.4
    safe = (margin * 0.5, top_band, W - margin * 0.5, bottom_band)
    placement = _scene_with_badges(model, canvas, scene_area, safe, meta)
    py0 = 0 if panel_on_top else scene_h
    content_h = (stack.height if stack is not None else 0) + reserve
    y = py0 + (panel_h - content_h) / 2
    if panel_logo is not None:
        _paste(canvas, panel_logo, (W - panel_logo.width) / 2, y)
        y += logo_space
    if stack is not None:
        _paste(canvas, stack, margin, y)
        y += stack.height
    if footer is not None:
        _paste(canvas, footer, (W - footer.width) / 2, y + margin * 0.3)
    if logo_rect is not None:
        _paste(canvas, logo_rect[0], logo_rect[1][0], logo_rect[1][1])
    meta.update({"panelHeight": panel_h, "sceneHeight": scene_h, **placement.meta, **smeta})
    return canvas


def _compose_side(model: CreativeModel, W: int, H: int, meta: dict[str, Any]) -> Image.Image:
    panel = model.panel
    assert panel is not None
    canvas = Image.new("RGBA", (W, H), panel.color + (255,))
    margin = 0.035 * min(W, H)
    panel_left = panel.side == "left" or (panel.side in {"top", "bottom"} and _logo_corner(model)[0] == "right")
    panel_logo = _panel_logo(model, (W, H))
    logo_space = panel_logo.height + margin * 0.6 if panel_logo is not None else 0.0
    footer = _panel_footer(model, W, H)
    footer_space = footer.height + margin * 0.3 if footer is not None else 0.0
    reserve = logo_space + footer_space
    fraction, stack, smeta = _smallest_panel(model, W, H, [0.3, 0.34, 0.38, 0.42, 0.47, 0.52], horizontal=True, reserve=reserve)
    panel_w = int(round(W * fraction))
    scene_w = W - panel_w
    scene_x = panel_w if panel_left else 0
    scene_area = (scene_x, 0, scene_x + scene_w, H)
    logo_rect = _logo_rect(model, (W, H), scene_area) if model.logo_home == "scene" and getattr(model, "original_scene", None) is None else None
    top_band, bottom_band = margin * 0.5, H - margin * 0.5
    if logo_rect is not None:
        if _logo_corner(model)[1] == "top":
            top_band = logo_rect[1][3] + margin * 0.4
        else:
            bottom_band = logo_rect[1][1] - margin * 0.4
    safe = (margin * 0.5, top_band, scene_w - margin * 0.5, bottom_band)
    placement = _scene_with_badges(model, canvas, scene_area, safe, meta)
    px0 = 0 if panel_left else scene_w
    content_h = (stack.height if stack is not None else 0) + reserve
    y = (H - content_h) / 2
    if panel_logo is not None:
        _paste(canvas, panel_logo, px0 + margin, y)
        y += logo_space
    if stack is not None:
        _paste(canvas, stack, px0 + margin, y)
        y += stack.height
    if footer is not None:
        _paste(canvas, footer, px0 + (panel_w - footer.width) / 2, y + margin * 0.3)
    if logo_rect is not None:
        _paste(canvas, logo_rect[0], logo_rect[1][0], logo_rect[1][1])
    meta.update({"panelWidth": panel_w, "sceneWidth": scene_w, **placement.meta, **smeta})
    return canvas


def _compose_overlay(model: CreativeModel, W: int, H: int, meta: dict[str, Any]) -> Image.Image:
    """Full-bleed scene, copy where the designer put it (same vertical zone
    in portrait/square, same side in landscape)."""
    margin = 0.06 * min(W, H)
    sw, sh = model.size
    if model.texts:
        ux0, uy0, ux1, uy1 = _union([l.box for l in model.texts])
    else:
        ux0, uy0, ux1, uy1 = 0, int(sh * 0.7), sw, sh
    landscape = W / H >= 1.3
    if landscape:
        left_side = (ux0 + ux1) / 2 / sw < 0.5
        copy_box = (margin, margin * 2, W * 0.48 - margin, H - margin * 2) if left_side else (W * 0.52 + margin, margin * 2, W - margin, H - margin * 2)
    else:
        top = (uy0 + uy1) / 2 / sh < 0.45
        band = H * v7._clamp((uy1 - uy0) / sh * 1.1, 0.22, 0.5)
        copy_box = (margin, margin, W - margin, margin + band) if top else (margin, H - margin - band, W - margin, H - margin)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    logo_rect = _logo_rect(model, (W, H), (0, 0, W, H))
    top_band, bottom_band = margin * 0.5, H - margin * 0.5
    if logo_rect is not None:
        if _logo_corner(model)[1] == "top":
            top_band = logo_rect[1][3] + margin * 0.4
        else:
            bottom_band = logo_rect[1][1] - margin * 0.4
    copy_box = (copy_box[0], max(top_band, copy_box[1]), copy_box[2], min(bottom_band, copy_box[3]))
    stack, smeta = _compose_text_stack(model, copy_box, target_cap=_target_cap(model, W, H))
    safe = (margin * 0.5, top_band, W - margin * 0.5, bottom_band)
    if stack is not None:
        if landscape:
            safe = ((copy_box[2] + margin, top_band, safe[2], bottom_band) if left_side
                    else (safe[0], top_band, copy_box[0] - margin, bottom_band))
        elif top:
            safe = (safe[0], copy_box[1] + stack.height + margin * 0.5, safe[2], bottom_band)
        else:
            safe = (safe[0], top_band, safe[2], copy_box[3] - stack.height - margin * 0.5)
    placement = _scene_with_badges(model, canvas, (0, 0, W, H), safe, meta)
    if stack is not None:
        if landscape:
            y = copy_box[1] + (copy_box[3] - copy_box[1] - stack.height) / 2
        else:
            y = copy_box[3] - stack.height if copy_box[1] > H / 2 else copy_box[1]
        _paste(canvas, stack, copy_box[0], y)
    if logo_rect is not None:
        _paste(canvas, logo_rect[0], logo_rect[1][0], logo_rect[1][1])
    meta.update({**placement.meta, **smeta})
    return canvas


def _headline_for_banner(layer: TextLayer, avail_w: float, avail_h: float, min_cap: float) -> tuple[Image.Image | None, bool]:
    """Largest headline that fits; falls back to the model's short wording
    when the full one would be unreadable."""

    art = getattr(layer, "panel_art", None)
    if art is not None:
        k = min(avail_w / art.width, avail_h / art.height)
        if k <= 0:
            return None, False
        return render_layer(layer, k, avail_w), False

    def fit(target: TextLayer) -> Image.Image | None:
        best = None
        for single in (True, False):
            low, high = 0.02, 4.0
            for _ in range(16):
                mid = (low + high) / 2
                image = render_text_block(target, mid, avail_w * 4, single_line=single)
                if image.width <= avail_w and image.height <= avail_h:
                    low = mid
                else:
                    high = mid
            if low > 0.021:
                image = render_text_block(target, low, avail_w * 4, single_line=single)
                if best is None or image.height > best[0].height * 1.05:
                    best = (image, low)
        if best is None:
            return None
        cap = _layer_cap(target) * best[1]
        return best[0] if cap >= min_cap else None

    def fit_any(target: TextLayer) -> Image.Image | None:
        nonlocal min_cap
        saved, min_cap = min_cap, 0.0
        try:
            return fit(target)
        finally:
            min_cap = saved

    full = fit(layer)
    if full is not None:
        return full, False
    if not layer.short_lines:
        return fit_any(layer), False
    short = TextLayer(
        element=v7.CopyElement(
            id=layer.element.id, role=layer.role, translate=False, source_lines=list(layer.short_lines),
            target_lines=list(layer.short_lines), ocr_ids=[], align=layer.element.align, uppercase=layer.element.uppercase,
            font_style=layer.element.font_style, font_weight=layer.element.font_weight,
        ),
        calibrations=[max(layer.calibrations, key=lambda c: c["size"])] if layer.calibrations else [],
        color=layer.color,
        priority=layer.priority,
    )
    short.element.lines = layer.element.lines[:1]
    image = fit(short) if layer.short_lines else None
    if image is not None:
        return image, True
    # Nothing reaches the comfort size: use the largest full headline that fits.
    return fit_any(layer), False


def _compose_banner(model: CreativeModel, W: int, H: int, meta: dict[str, Any]) -> Image.Image:
    """Leaderboards and mobile banners - one row, in priority order:
    logo, headline and CTA always; hero thumbnail when there is room for a
    recognisable crop; the offer badge when it stays readable; sub copy and
    fine print never."""
    if not model.texts and not model.logo:
        scene = place_scene(model, W, H)
        meta.update(scene.meta)
        return scene.image
    background = model.panel.color if model.panel is not None else model.copy_backdrop
    canvas = Image.new("RGBA", (W, H), tuple(background) + (255,))
    pad = max(3.0, 0.12 * H)
    x = 0.0
    hero_w = model.hero_box[2] - model.hero_box[0]
    hero_h = model.hero_box[3] - model.hero_box[1]
    show_scene = (W / H >= 4.5 or W >= 600) and H >= 40
    attached_any = any(model.attached_badges)
    scene_w = int(round(v7._clamp(H * hero_w / max(1, hero_h) * 1.15, H * 1.2, W * 0.3))) if show_scene else 0
    photo = getattr(model, "original_scene", None)
    native_strip = show_scene and photo is not None and 1.6 <= photo.width / photo.height <= 0.45 * W / H
    offer = _movable_offer(model) if show_scene else None
    if offer is not None:
        scene_w = round(W * 0.38)
        placement = _campaign_scene(model, scene_w, H, offer, banner=True)
        canvas.paste(placement.image, (0, 0))
        meta.update(placement.meta)
        x = scene_w + pad
    elif native_strip:
        scene_w = round(H * photo.width / photo.height)
        canvas.paste(photo.resize((scene_w, H), Image.Resampling.LANCZOS), (0, 0))
        x = scene_w + pad
        meta["scene"] = "original-photo-strip"
    scene_logo = None
    if show_scene and offer is None and not native_strip and model.logo_home == "scene" and model.logo is not None:
        scene_logo = _scale_sprite(model.logo, H * 0.24, max_w=scene_w * 0.55)
    brand_column = 0
    if scene_logo is not None and W >= 600:
        scene_logo = _scale_sprite(model.logo, H * 0.42, max_w=W * 0.12)
        brand_column = round(scene_logo.width + pad)
        scene_w = min(round(W * 0.32), scene_w + brand_column)
    if show_scene and offer is None and not native_strip:
        scene_top = pad + scene_logo.height if scene_logo is not None and not brand_column else 2
        placement = place_scene(model, scene_w, H, (brand_column + 2, scene_top, scene_w - 2, H - 2), with_badges=attached_any, fill=0.96)
        canvas.paste(placement.image, (0, 0))
        meta.update(placement.meta)
        x = scene_w + pad
    if scene_logo is not None:
        logo_y = (H - scene_logo.height) / 2 if brand_column else pad * 0.5
        _paste(canvas, scene_logo, pad * 0.5, logo_y)
    elif offer is None and model.logo is not None and not (native_strip and model.logo_home == "scene"):
        logo = _scale_sprite(model.logo, H * 0.42, max_w=W * 0.22)
        if _contrast(model.logo, tuple(background)) < 2.0:
            chip = Image.new("RGBA", (int(logo.width + 2 * pad), H), _logo_backdrop(model) + (255,))
            _paste(chip, logo, pad, (H - logo.height) / 2)
            _paste(canvas, chip, x, 0)
            x += chip.width + pad
        else:
            _paste(canvas, logo, x + pad * (0 if x else 1), (H - logo.height) / 2)
            x += logo.width + pad * (1 if x else 2)
    cta_layer = next((l for l in model.texts if l.role in {"cta", "button"} or l.button is not None), None)
    cta_img = None
    if cta_layer is not None:
        scale = (H * 0.50) / max(1, (cta_layer.box[3] - cta_layer.box[1]))
        cta_img = render_layer(cta_layer, scale, W * 0.20)
        cta_img.thumbnail((max(1, int(W * 0.20)), max(1, round(H - 2 * pad))), Image.Resampling.LANCZOS)
    right = W - pad - (cta_img.width + pad if cta_img is not None else 0)
    badge_img = None
    free_badges = [b for b, a in zip(model.badges, model.attached_badges) if not a]
    if offer is None and free_badges and not attached_any and not native_strip and H >= 48:
        badge_img = _scale_sprite(free_badges[0], H * 0.84, max_w=W * 0.16)
        if right - x - badge_img.width - pad < W * 0.17 or badge_img.height < max(18, H * 0.33):
            badge_img = None
        else:
            right -= badge_img.width + pad
    headline = next((layer for layer in model.texts if layer.role == "headline"), None)
    if headline is None:
        headline = min((layer for layer in model.texts if layer is not cta_layer), key=lambda layer: layer.priority, default=None)
    headline_right = right
    qualifiers = [layer for layer in model.texts if layer is not headline and layer is not cta_layer and layer.priority == 1]
    for layer in reversed(qualifiers):
        available = max(1, (headline_right - x) / (1 + len(qualifiers)))
        source_height = max(1, layer.box[3] - layer.box[1])
        qualifier = render_layer(layer, (H - 2 * pad) / source_height, available)
        qualifier.thumbnail((max(1, int(available)), max(1, int(H - 2 * pad))), Image.Resampling.LANCZOS)
        headline_right -= qualifier.width
        _paste(canvas, qualifier, headline_right, (H - qualifier.height) / 2)
        headline_right -= pad
    if headline is not None:
        avail_w, avail_h = headline_right - x, H - 2 * pad
        image, used_short = _headline_for_banner(headline, avail_w, avail_h, max(7.0, 0.11 * H))
        if image is not None:
            _paste(canvas, image, x + (avail_w - image.width) / 2, (H - image.height) / 2)
            meta["headlineShortVersion"] = used_short
            meta["elements"] = [headline.element.id, *(layer.element.id for layer in qualifiers)]
    if badge_img is not None:
        _paste(canvas, badge_img, right + pad, (H - badge_img.height) / 2)
        meta["bannerBadge"] = True
    if cta_img is not None and cta_layer is not None:
        _paste(canvas, cta_img, W - pad - cta_img.width, (H - cta_img.height) / 2)
        meta.setdefault("elements", []).append(cta_layer.element.id)
    meta["bannerSceneShown"] = show_scene
    return canvas


def _contrast(sprite: Sprite, background: tuple[int, int, int]) -> float:
    arr = np.asarray(sprite.image).astype(np.float64)
    alpha = arr[..., 3] / 255.0
    if alpha.sum() < 1:
        return 21.0
    colour = (arr[..., :3] * alpha[..., None]).sum(axis=(0, 1)) / alpha.sum()

    def lum(c: np.ndarray) -> float:
        c = c / 255.0
        c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])

    a, b = lum(colour), lum(np.array(background, dtype=np.float64))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _logo_backdrop(model: CreativeModel) -> tuple[int, int, int]:
    assert model.logo is not None
    x0, y0, x1, y1 = model.logo.box
    region = np.asarray(model.clean)[y0:y1, x0:x1].reshape(-1, 3)
    return tuple(int(v) for v in np.median(region, axis=0))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def compose_adjusted(model: CreativeModel, W: int, H: int, zoom: float = 1.0, dx: float = 0.0, dy: float = 0.0, *, content_box: Box | None = None, native_cta: bool = False) -> tuple[Image.Image, dict[str, Any]]:
    adjustments = {"zoom": zoom, "dx": dx, "dy": dy}
    token = SCENE_ADJUST.set(adjustments if (zoom, dx, dy) != (1.0, 0.0, 0.0) else {})
    try:
        image, meta = compose(model, W, H, content_box=content_box, native_cta=native_cta)
    finally:
        SCENE_ADJUST.reset(token)
    meta["manualAdjust"] = adjustments
    return image, meta


def resize_creative(
    image_path: Path,
    targets: list[tuple[str, int, int]],
    *,
    vision_caller: v7.VisionCaller | None = None,
    ocr_lines: list[v7.OcrLine] | None = None,
    model: CreativeModel | None = None,
    content_boxes: dict[str, Box] | None = None,
    native_cta_placements: set[str] | None = None,
    inpaint: Callable[[Image.Image, Image.Image], Image.Image | None] | None = None,
) -> tuple[dict[str, tuple[Image.Image, dict[str, Any]]], CreativeModel]:
    model = model or decompose(image_path, vision_caller=vision_caller, ocr_lines=ocr_lines, inpaint=inpaint)

    def render(target: tuple[str, int, int]) -> tuple[str, tuple[Image.Image, dict[str, Any]]]:
        placement_id, width, height = target
        started = time.time()
        content_box = (content_boxes or {}).get(placement_id)
        try:
            image, meta = compose(model, width, height, content_box=content_box, native_cta=placement_id in (native_cta_placements or ()))
            meta.update({"provider": "local", "strategy": f"resize_v7_{meta.get('family')}", "productionReady": True})
        except Exception as exc:  # pragma: no cover - defensive
            import traceback

            traceback.print_exc()
            print(f"[resize-v7] compose failed for {placement_id}: {exc}", flush=True)
            if placement_id in (native_cta_placements or ()):
                raise v7.LocalizeError("Unable to render the creative for the native CTA placement.") from exc
            image = preserve_source(Image.open(image_path).convert("RGB"), width, height, content_box)
            meta = {"provider": "local", "strategy": "resize_v7_failed", "productionReady": False, "error": str(exc)[:300]}
        meta["seconds"] = round(time.time() - started, 2)
        return placement_id, (image, meta)

    # Placements are independent; generative background calls are I/O bound,
    # so run them side by side to keep large requests inside gateway limits.
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, int(os.getenv("ADAPTIFAI_RESIZE_V7_WORKERS", "4")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(render, targets))
    return results, model
