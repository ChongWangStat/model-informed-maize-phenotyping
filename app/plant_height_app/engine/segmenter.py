"""Instance segmentation: Segment Anything (ViT-B) prompted with points; the image embedding is computed once per frame.
The encoder runs under torch.inference_mode() and the previous frame's embedding is released before the next one is
computed, so memory does not grow along a long series."""
from __future__ import annotations
import gc
import numpy as np

class Segmenter:
    def __init__(self, checkpoint, device: str = "cpu"):
        import torch
        from segment_anything import sam_model_registry, SamPredictor
        self.torch = torch
        sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint)); sam.to(device); sam.eval()
        for p in sam.parameters(): p.requires_grad_(False)
        self.pred = SamPredictor(sam); self._key = None
    def set_image(self, key, im_rgb_uint8: np.ndarray):
        if key == self._key: return
        self.pred.reset_image(); gc.collect()
        with self.torch.inference_mode(): self.pred.set_image(im_rgb_uint8)
        self._key = key
    def predict(self, point_coords, point_labels, multimask_output=True):
        with self.torch.inference_mode():
            return self.pred.predict(point_coords=point_coords, point_labels=point_labels, multimask_output=multimask_output)
