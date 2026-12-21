import ctypes
import os
from pathlib import Path
from types import FunctionType

import numpy as np
import torch
from detectron2.modeling.proposal_generator import rpn
from detectron2.modeling.roi_heads import fast_rcnn, roi_heads
from detectron2.structures import BitMasks, Boxes

W = 1536


def canonical(b, w):
    x, y, r, h = b.unbind(-1)
    left = x.remainder(w)
    return torch.stack((left, y, left + (r - x).clamp(0, w), h), -1)


def overlap(a, b, w, crowd=None):
    a = canonical(a, w)[:, None]
    b = canonical(b, w)[None]
    dx = sum(
        (
            torch.minimum(a[..., 2], b[..., 2] + shift)
            - torch.maximum(a[..., 0], b[..., 0] + shift)
        ).clamp_min(0)
        for shift in (-w, 0, w)
    )
    dy = (
        torch.minimum(a[..., 3], b[..., 3]) - torch.maximum(a[..., 1], b[..., 1])
    ).clamp_min(0)
    inter = dx * dy
    aa = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]).clamp_min(0)
    ab = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]).clamp_min(0)
    denom = aa + ab - inter
    if crowd is not None:
        denom = torch.where(crowd, aa, denom)
    return inter / denom.clamp_min(1e-9)


class CircularBoxes(Boxes):
    def clip(self, size):
        self.tensor = canonical(self.tensor, size[1])
        self.tensor[:, 1::2].clamp_(0, size[0])


class Regression:
    def __init__(self, base):
        self.base = base

    def get_deltas(self, src, tgt):
        shift = ((src[:, 0] + src[:, 2] - tgt[:, 0] - tgt[:, 2]) / (2 * W)).round() * W
        tgt = tgt.clone()
        tgt[:, 0::2] += shift[:, None]
        return self.base.get_deltas(src, tgt)

    def apply_deltas(self, deltas, boxes):
        return self.base.apply_deltas(deltas, boxes)


def circular_nms(boxes, scores, groups, threshold, limit):
    order = scores.argsort(descending=True, stable=True)
    b = boxes[order].detach().float().cpu().contiguous().numpy()
    g = groups[order].long().cpu().contiguous().numpy()
    keep = np.empty(len(b), dtype=np.int64)
    func = _library().suppress
    count = func(
        b.ctypes.data, g.ctypes.data, len(b), W, threshold, limit, keep.ctypes.data
    )
    return order[torch.from_numpy(keep[:count]).to(order.device)]


_lib = None


def _library():
    """Load the compiled NMS helper on first use instead of at import time."""
    global _lib
    if _lib is None:
        default = Path(__file__).with_name("nms.dll" if os.name == "nt" else "nms.so")
        lib = ctypes.CDLL(str(Path(os.environ.get("PANO_NMS", default)).resolve()))
        lib.suppress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _lib = lib
    return _lib


def with_globals(func, **updates):
    return FunctionType(
        func.__code__,
        dict(func.__globals__, **updates),
        func.__name__,
        func.__defaults__,
        func.__closure__,
    )


def install(head):
    def iou(a, b):
        return overlap(a.tensor, b.tensor, W)

    rpn.pairwise_iou = roi_heads.pairwise_iou = iou

    def limited(func, idx):
        def call(*args, **kw):
            import inspect

            arg = inspect.signature(func).bind(*args, **kw).arguments
            limit = arg[idx]

            def nms(b, s, g, t):
                return circular_nms(b, s, g, t, len(b) if limit < 0 else limit)

            return with_globals(func, Boxes=CircularBoxes, batched_nms=nms)(*args, **kw)

        return call

    rpn.find_top_rpn_proposals = limited(rpn.find_top_rpn_proposals, "post_nms_topk")
    fast_rcnn.fast_rcnn_inference_single_image = limited(
        fast_rcnn.fast_rcnn_inference_single_image, "topk_per_image"
    )
    roi = head.model.roi_heads
    for layer in (head.model.proposal_generator, roi.box_predictor):
        layer.box2box_transform = Regression(layer.box2box_transform)
    for pool in (roi.box_pooler, roi.mask_pooler):
        base = pool.forward

        def periodic(features, boxes, base=base):
            shifted = [
                Boxes(b.tensor + b.tensor.new_tensor([W, 0, W, 0])) for b in boxes
            ]
            return base([x.repeat(1, 1, 1, 3) for x in features], shifted)

        pool.forward = periodic
    crop = BitMasks.crop_and_resize

    def wrapcrop(masks, boxes, size):
        out = boxes.new_empty((len(boxes), size, size), dtype=torch.bool)
        cross = (boxes[:, 2] > W - 1) | (boxes[:, 0] < 1)
        if (~cross).any():
            out[~cross] = crop(masks[~cross], boxes[~cross], size)
        for ids in cross.nonzero().flatten().split(8):
            if len(ids):
                out[ids] = crop(
                    BitMasks(masks.tensor[ids].repeat(1, 1, 3)),
                    boxes[ids] + boxes.new_tensor([W, 0, W, 0]),
                    size,
                )
        return out

    BitMasks.crop_and_resize = wrapcrop
