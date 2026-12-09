"""CPU-only contract tests for the isolated REF2VA image-reference path.

Run: python -m unittest tests.test_ref2va_images
"""
import unittest

import torch
from PIL import Image

from engine.ref2va_images import (
    build_ref2va_image_layout,
    patchify_reference_latent,
    prepare_reference_image,
    resolve_reference_image_size,
)


class Ref2VAImageTests(unittest.TestCase):
    def test_reference_resize_preserves_canvas_policy(self):
        self.assertEqual(resolve_reference_image_size(512, 512), (512, 512))
        self.assertEqual(resolve_reference_image_size(4096, 2048), (4096, 2048))
        with self.assertRaises(ValueError):
            resolve_reference_image_size(5000, 500)

    def test_prepare_image_does_not_crop(self):
        source = Image.new("RGB", (640, 480), (12, 34, 56))
        prepared, info = prepare_reference_image(source)
        self.assertEqual(prepared.size, (640, 480))
        self.assertFalse(info["cropped"])
        self.assertEqual(info["resize_policy"], "max_short_edge_2048_no_upscale_nearest_32")

    def test_patchify_reference_latent(self):
        latent = torch.zeros((1, 24, 1, 4, 6), dtype=torch.float32)
        rows = patchify_reference_latent(latent)
        self.assertEqual(tuple(rows.shape), (6, 96))

    def test_image_only_ref2va_layout(self):
        tags = torch.ones((5,), dtype=torch.long)
        shapes = [(1, 24, 1, 8, 8), (1, 24, 1, 8, 8)]
        layout = build_ref2va_image_layout(
            tags,
            shapes,
            target_latent_frames=2,
            target_latent_height=4,
            target_latent_width=4,
            target_audio_latents=3,
        )
        self.assertEqual(layout["sequence_length"], 51)
        self.assertEqual(layout["num_condition_video_rows"], 32)
        self.assertEqual(layout["num_condition_audio_rows"], 0)
        self.assertEqual(layout["position_ids"].dtype, torch.float64)
        self.assertEqual(layout["position_ids"].shape, (51, 3))
        self.assertEqual(layout["video_indices"].numel(), 40)
        self.assertEqual(layout["audio_indices"].numel(), 6)
        self.assertEqual(layout["text_indices"].numel(), 5)
        self.assertEqual(layout["reference_segments"], [(5, 21), (21, 37)])
        self.assertEqual(layout["audio_segment"], (37, 43))
        self.assertEqual(layout["target_video_segment"], (43, 51))
        self.assertTrue(torch.equal(layout["token_tags"][:5], tags))
        self.assertTrue(torch.all(layout["token_tags"][5:37] == 0))\n        self.assertTrue(torch.all(layout["token_tags"][37:43] == 2))\n        self.assertTrue(torch.all(layout["token_tags"][43:] == 0))


if __name__ == "__main__":
    unittest.main()
