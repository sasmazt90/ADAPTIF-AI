import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["ADAPTIFAI_RESIZE_V7_OUTPAINT"] = "0"
os.environ["ADAPTIFAI_V7_OPENAI_INPAINT"] = "0"
os.environ.pop("OPENAI_API_KEY", None)

from app import localize_v7 as v7  # noqa: E402
from app import resize_v7 as r7  # noqa: E402

ORANGE = (255, 80, 0)
DARK = (26, 26, 26)
WHITE = (250, 250, 250)


def make_split_creative(path: Path) -> list[v7.OcrLine]:
    """600x1200: studio-gradient scene with a hero and a framed badge on top,
    flat orange copy panel with headline, sub, button and fine print below."""
    w, h = 600, 1200
    image = Image.new("RGB", (w, h), ORANGE)
    scene = np.zeros((700, w, 3), dtype=np.float64)
    ys = np.linspace(0, 1, 700)[:, None]
    xs = np.linspace(0, 1, w)[None, :]
    base = 70 + 90 * ys + 30 * xs
    scene[..., 0], scene[..., 1], scene[..., 2] = base, base + 8, base + 14
    image.paste(Image.fromarray(scene.astype(np.uint8)), (0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((110, 330, 490, 640), radius=40, fill=(12, 14, 16))  # hero
    draw.polygon([(330, 180), (560, 180), (545, 310), (315, 310)], outline=WHITE, width=3)  # badge frame
    big = v7.load_font("sans", 850, 80, 70)
    small = v7.load_font("sans", 700, 90, 26)
    head = v7.load_font("sans", 850, 75, 64)
    sub = v7.load_font("sans", 400, 95, 30)
    cta = v7.load_font("sans", 600, 100, 26)
    fine = v7.load_font("sans", 400, 100, 20)
    logo = v7.load_font("sans", 900, 100, 56)
    draw.text((440, 270), "15%", font=big, fill=WHITE, anchor="ms")
    draw.text((440, 205), "UP TO", font=small, fill=WHITE, anchor="ms")
    draw.text((50, 110), "ACME", font=logo, fill=WHITE, anchor="ls")
    draw.text((300, 800), "RENT PREMIUM.", font=head, fill=DARK, anchor="ms")
    draw.text((300, 870), "LOVE THE DRIVE.", font=head, fill=DARK, anchor="ms")
    draw.text((300, 950), "More comfort. More to enjoy.", font=sub, fill=(40, 30, 25), anchor="ms")
    draw.rounded_rectangle((170, 1020, 430, 1090), radius=14, fill=DARK)
    draw.text((300, 1065), "Rent now", font=cta, fill=WHITE, anchor="ms")
    draw.text((50, 1160), "*Terms apply.", font=fine, fill=(60, 30, 10), anchor="ls")
    image.save(path)

    def box(text, font, x, y, anchor, pad=5):
        x0, y0, x1, y1 = draw.textbbox((x, y), text, font=font, anchor=anchor)
        return (int(x0) - pad, int(y0) - pad, int(x1) + pad, int(y1) + pad)

    return [
        v7.OcrLine(1, "ACME", box("ACME", logo, 50, 110, "ls")),
        v7.OcrLine(2, "UP TO", box("UP TO", small, 440, 205, "ms", 3)),
        v7.OcrLine(3, "15%", box("15%", big, 440, 270, "ms", 3)),
        v7.OcrLine(4, "RENT PREMIUM.", box("RENT PREMIUM.", head, 300, 800, "ms")),
        v7.OcrLine(5, "LOVE THE DRIVE.", box("LOVE THE DRIVE.", head, 300, 870, "ms")),
        v7.OcrLine(6, "More comfort. More to enjoy.", box("More comfort. More to enjoy.", sub, 300, 950, "ms")),
        v7.OcrLine(7, "Rent now", box("Rent now", cta, 300, 1065, "ms")),
        v7.OcrLine(8, "*Terms apply.", box("*Terms apply.", fine, 50, 1160, "ls")),
    ]


ANALYSIS = {
    "hero_box_xyxy": [110, 330, 490, 640],
    "elements": [
        {"id": "logo", "box_ids": [1], "role": "logo", "priority": 1, "source_lines": ["ACME"], "font_weight": 900, "uppercase": True},
        {"id": "badge", "box_ids": [2, 3], "role": "badge", "priority": 1, "source_lines": ["UP TO", "15%"], "container_box_xyxy": [312, 176, 564, 314], "uniform_size": False},
        {"id": "head", "box_ids": [4, 5], "role": "headline", "priority": 1, "source_lines": ["RENT PREMIUM.", "LOVE THE DRIVE."], "font_weight": 850, "uppercase": True, "short_lines": ["RENT PREMIUM."]},
        {"id": "sub", "box_ids": [6], "role": "subheadline", "priority": 2, "source_lines": ["More comfort. More to enjoy."], "font_weight": 400},
        {"id": "cta", "box_ids": [7], "role": "cta", "priority": 1, "source_lines": ["Rent now"], "container_box_xyxy": [170, 1020, 430, 1090], "font_weight": 600},
        {"id": "fine", "box_ids": [8], "role": "disclaimer", "priority": 3, "source_lines": ["*Terms apply."], "align": "left", "font_weight": 400},
    ],
}


def fake_caller(system_prompt, payload, images):
    import json

    return json.loads(json.dumps(ANALYSIS))


class ResizeV7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "creative.png"
        cls.lines = make_split_creative(cls.path)
        cls.model = r7.decompose(cls.path, vision_caller=fake_caller, ocr_lines=cls.lines)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_decomposition_finds_design_layers(self):
        m = self.model
        self.assertIsNotNone(m.panel)
        self.assertEqual(m.panel.side, "bottom")
        self.assertLess(np.abs(np.array(m.panel.color) - np.array(ORANGE)).max(), 6)
        self.assertIsNotNone(m.logo)
        self.assertEqual(len(m.badges), 1)
        cta = next(t for t in m.texts if t.role == "cta")
        self.assertIsNotNone(cta.button, "the filled CTA shape is detected and redrawn")
        self.assertEqual(m.logo_home, "scene")
        self.assertEqual(m.attached_badges, [False])

    def test_clean_scene_has_no_copy_but_keeps_badge(self):
        clean = np.asarray(self.model.clean).astype(int)
        scene = np.asarray(self.model.scene_clean).astype(int)
        # Headline area on the panel is plain orange again.
        self.assertLess(np.abs(clean[760:880, 80:520] - np.array(ORANGE)).max(), 30)
        # The badge was designed onto the scene: it is still in scene_clean, gone from clean.
        self.assertGreater(scene[230:280, 400:480].max(), 230)
        self.assertLess(clean[230:280, 400:480].max(), 200)

    def test_every_size_is_exact_and_uses_the_right_family(self):
        expected = {
            (300, 600): "same-aspect",
            (1080, 1080): "stack",
            (1080, 1920): "stack",
            (1200, 628): "side",
            (728, 90): "banner",
            (320, 50): "banner",
            (160, 600): "stack",
            (300, 250): "stack",
        }
        results, _ = r7.resize_creative(self.path, [(f"{w}x{h}", w, h) for w, h in expected], model=self.model)
        for (w, h), family in expected.items():
            image, meta = results[f"{w}x{h}"]
            self.assertEqual(image.size, (w, h))
            self.assertEqual(meta["family"], family, f"{w}x{h}")
            self.assertTrue(meta["productionReady"], meta)

    def test_small_sizes_drop_fine_print_but_keep_headline_and_cta(self):
        _image, meta = r7.compose(self.model, 300, 250)
        self.assertIn("head", meta["elements"])
        self.assertIn("cta", meta["elements"])
        self.assertNotIn("fine", meta["elements"])

    def test_story_keeps_copy_inside_overlay_bands_after_editing(self):
        from app.main import placement_overlay_zones

        width, height = 540, 960
        box = r7.placement_content_box(width, height, placement_overlay_zones("story-image"))
        self.assertEqual(box, (0, 154, 540, 729))
        original = r7.compose(self.model, width, height, content_box=box)
        edited = r7.compose_adjusted(self.model, width, height, zoom=1.7, dx=24, dy=-24, content_box=box)
        for image, meta in (original, edited):
            self.assertEqual(image.size, (width, height))
            self.assertEqual(meta["safeContentBox"], list(box))
            self.assertIn("head", meta["elements"])
            self.assertIn("cta", meta["elements"])
            pixels = np.asarray(image)
            _, top, _, bottom = box
            # The photographic band continues the lighting gradient, without source copy.
            self.assertLess(np.abs(pixels[top - 1].astype(int) - pixels[top]).max(), 5)
            self.assertLess(pixels[:top].max(), 220)
            self.assertTrue(np.all(pixels[bottom:] == pixels[bottom - 1]))

    def test_landscape_keeps_the_offer_and_excludes_the_adchoices_corner(self):
        from app.main import placement_overlay_zones

        box = r7.placement_content_box(1200, 628, placement_overlay_zones("google-responsive-landscape"))
        image, meta = r7.compose(self.model, 1200, 628, content_box=box)
        self.assertTrue(meta["badgesInScene"])
        self.assertEqual(meta["safeContentBox"], [0, 76, 1200, 628])
        # White badge pixels remain on the right side of the photographic panel.
        self.assertGreater((np.asarray(image)[box[1]:, 400:meta["sceneWidth"]].min(axis=2) > 225).sum(), 100)

    def test_extension_preserves_the_fitted_pixels_and_continues_the_gradient(self):
        ramp = np.repeat(np.arange(80, 120, dtype=np.uint8)[:, None, None], 12, axis=1)
        source = np.repeat(ramp, 3, axis=2)
        result = np.asarray(r7.extend_to_frame(Image.fromarray(source), 20, 60, 4, 10))
        np.testing.assert_array_equal(result[10:50, 4:16], source)
        self.assertLess(result[0, 8, 0], source[0, 0, 0])
        self.assertGreater(result[-1, 8, 0], source[-1, 0, 0])

    def test_campaign_hierarchy_in_story_landscape_and_banner(self):
        for width, height in [(1080, 1151), (1200, 552), (728, 90)]:
            with self.subTest(size=(width, height)):
                _, meta = r7.compose(self.model, width, height)
                logo, offer, hero = (meta[key] for key in ("brandBox", "offerBox", "heroBox"))
                self.assertEqual(meta["badgeMode"], "separate-from-hero")
                self.assertFalse(r7._overlaps(logo, offer))
                self.assertGreaterEqual(max(hero[0]-offer[2], offer[0]-hero[2], hero[1]-offer[3], offer[1]-hero[3]), 3)
                self.assertFalse(r7._overlaps(logo, hero))
                for left, top, right, bottom in (logo, offer, hero):
                    self.assertTrue(0 <= left < right <= width and 0 <= top < bottom <= height)
                if meta["family"] != "banner":
                    scene_width = meta.get("sceneWidth", width)
                    scene_height = meta.get("sceneHeight", height)
                    self.assertLessEqual(logo[0], .06 * scene_width)
                    self.assertLessEqual(logo[1], .06 * scene_height)
                    self.assertGreater(hero[2]-hero[0], .55 * scene_width)
                    self.assertGreater(offer[2]-offer[0], .32 * scene_width)
                    self.assertGreater(meta["headlineSize"][0], .65 * meta.get("panelWidth", width))

    def test_dense_copy_does_not_move_the_photo_panel_boundary(self):
        source = Image.open(self.path).convert("RGB")
        # A wide headline and button interrupt most scanlines in the panel.
        draw = ImageDraw.Draw(source)
        draw.rectangle((35, 720, 565, 790), fill=DARK)
        panel = r7.detect_panel(source)
        self.assertEqual(panel.side, "bottom")
        self.assertEqual(panel.box[1], 700)
        self.assertEqual(self.model.original_scene.tobytes(), source.crop(self.model.scene_box).tobytes())

    def test_resize_uses_the_original_headline_artwork(self):
        headline = next(layer for layer in self.model.texts if layer.role == "headline")
        rendered = r7.render_layer(headline, 1.0, self.model.size[0])
        self.assertEqual(rendered.tobytes(), headline.panel_art.tobytes())
        self.assertLess(np.asarray(rendered)[..., :3].min(), 60)

    def test_wide_photo_stays_intact_in_banner(self):
        photo = self.model.original_scene.crop((0, 0, 600, 270))
        model = replace(self.model, original_scene=photo)
        banner, meta = r7.compose(model, 728, 90)
        self.assertEqual(meta["scene"], "original-photo-strip")
        expected = photo.resize((200, 90), Image.Resampling.LANCZOS)
        self.assertEqual(banner.crop((0, 0, 200, 90)).convert("RGB").tobytes(), expected.tobytes())

    def test_offer_condition_survives_banner_and_large_story_keeps_secondary_copy(self):
        layers = [replace(layer, priority=1) if layer.role == "subheadline" else layer for layer in self.model.texts]
        _, banner = r7.compose(replace(self.model, texts=layers), 728, 90)
        self.assertIn("sub", banner["elements"])
        _, story = r7.compose(self.model, 1080, 1920, content_box=(0, 308, 1080, 1459))
        self.assertEqual(story["elements"], ["head", "sub", "cta", "fine"])

    def test_native_button_is_placement_specific_and_survives_edit(self):
        from app.main import _placement_has_native_cta
        for pid in ("instagram-story", "story-image", "social-feed-square", "wide-landscape", "google-responsive-landscape"):
            self.assertTrue(_placement_has_native_cta(pid))
        for pid in ("custom-display", "gdn-728x90"):
            self.assertFalse(_placement_has_native_cta(pid))
        safe = (0, 308, 1080, 1459)
        targets = [("story-image", 1080, 1920), ("custom-display", 1080, 1920)]
        results, _ = r7.resize_creative(self.path, targets, model=self.model,
            content_boxes={p: safe for p, _, _ in targets}, native_cta_placements={"story-image"})
        story = results["story-image"][1]
        self.assertIn("cta", results["custom-display"][1]["elements"])
        self.assertNotIn("cta", story["elements"])
        self.assertGreater(story["panelHeight"], 0)
        self.assertLessEqual(story["panelHeight"], (safe[3]-safe[1]) * .36)
        for zoom, dx, dy in ((.5, -40, -40), (2, 40, 40)):
            _, edit = r7.compose_adjusted(self.model, 1080, 1920, zoom, dx, dy, content_box=safe, native_cta=True)
            self.assertNotIn("cta", edit["elements"])
            self.assertFalse(r7._overlaps(edit["offerBox"], edit["heroBox"]))

    def test_leaderboard_retains_only_primary_copy(self):
        image, meta = r7.compose(self.model, 728, 90)
        self.assertEqual(image.size, (728, 90))
        self.assertEqual(meta["elements"], ["head", "cta"])
        self.assertTrue(meta["bannerSceneShown"])

    def test_safe_scene_encloses_hero_after_zoom_and_pan(self):
        safe = (20, 30, 240, 165)
        token = r7.SCENE_ADJUST.set({"zoom": 2.0, "dx": 40, "dy": -40})
        try:
            scene = r7.place_scene(self.model, 260, 180, safe, with_badges=False)
        finally:
            r7.SCENE_ADJUST.reset(token)
        x0, y0, x1, y1 = self.model.hero_box
        ox, oy = scene.offset
        scale = scene.scale
        self.assertGreaterEqual(x0 * scale + ox, safe[0] - 0.01)
        self.assertGreaterEqual(y0 * scale + oy, safe[1] - 0.01)
        self.assertLessEqual(x1 * scale + ox, safe[2] + 0.01)
        self.assertLessEqual(y1 * scale + oy, safe[3] + 0.01)

    def test_upscale_keeps_layout_and_sharp_copy(self):
        image, meta = r7.compose(self.model, 1200, 2400)
        self.assertEqual(meta["family"], "same-aspect")
        arr = np.asarray(image).astype(int)
        # Headline re-set at 2x lands where it was (scaled), in the dark ink colour.
        band = arr[1540:1760, 200:1000]
        self.assertLess(band.min(), 60)

    def test_square_keeps_hero_large(self):
        _image, meta = r7.compose(self.model, 1080, 1080)
        self.assertGreater(meta["sceneHeight"], 1080 * 0.55, "the copy panel stays thin; the hero gets the room")

    def test_hero_cut_by_frame_stays_cut(self):
        model = r7.CreativeModel(**{**self.model.__dict__, "hero_box": (0, 330, 490, 640)})
        self.assertTrue(r7._touching_edges(model)["left"])
        placement = r7.place_scene(model, 900, 500, (0, 0, 900, 500))
        self.assertLessEqual(placement.offset[0], 0.0)

    def test_editor_zoom_and_shift(self):
        base, _ = r7.compose(self.model, 1080, 1080)
        moved, meta = r7.compose_adjusted(self.model, 1080, 1080, zoom=1.2, dx=10, dy=0)
        self.assertEqual(moved.size, (1080, 1080))
        self.assertEqual(meta["manualAdjust"]["zoom"], 1.2)
        self.assertFalse(np.array_equal(np.asarray(base), np.asarray(moved)))

    def test_membrane_fill_is_seamless(self):
        canvas = np.zeros((60, 120, 3))
        known = np.zeros((60, 120), dtype=bool)
        canvas[:, 40:80] = np.linspace(100, 140, 40)[None, :, None]
        known[:, 40:80] = True
        filled = r7._harmonic_fill(canvas, known, grain=False)
        self.assertLess(abs(filled[30, 39, 0] - 100), 4)
        self.assertLess(abs(filled[30, 80, 0] - 140), 4)


if __name__ == "__main__":
    unittest.main()
