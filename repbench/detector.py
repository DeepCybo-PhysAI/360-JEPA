import os
import pickle
from pathlib import Path

import torch
from detectron2.config import LazyCall, LazyConfig, instantiate
from detectron2.layers import ShapeSpec
from detectron2.modeling import Backbone
from detectron2.structures import ImageList
from torch import nn

HERE = Path(os.environ.get("DETECTRON2_ROOT", "external/detectron2"))
SIZE = (768, 1536)


class CachedBackbone(Backbone):
    def output_shape(self):
        return {"last_feat": ShapeSpec(channels=1024, stride=16)}

    def forward(self, x):
        return {"last_feat": x}


class Probe(nn.Module):
    def __init__(self, weights):
        super().__init__()
        config = LazyConfig.load(
            str(HERE / "configs/common/models/mask_rcnn_vitdet.py")
        ).model
        config.backbone.net = LazyCall(CachedBackbone)()
        config.backbone.in_feature = "last_feat"
        config.backbone.square_pad = 0
        config.roi_heads.num_classes = 7
        self.model = instantiate(config)
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        assert not unexpected and set(missing) == set(new_outputs()), (
            missing,
            unexpected,
        )

    def forward(self, features, target=None):
        images = ImageList(features.new_empty((1, 1, 1, 1)), [SIZE])
        pyramid = self.model.backbone(features.float())
        truth = [target] if target is not None else None
        props, rpn_loss = self.model.proposal_generator(images, pyramid, truth)
        detections, roi_loss = self.model.roi_heads(images, pyramid, props, truth)
        if self.training:
            return sum(rpn_loss.values()) + sum(roi_loss.values())
        return detections[0]


def new_outputs():
    return [
        f"{layer}.{param}"
        for layer in (
            "roi_heads.box_predictor.cls_score",
            "roi_heads.box_predictor.bbox_pred",
            "roi_heads.mask_head.predictor",
        )
        for param in ("weight", "bias")
    ]


def coco_head(path):
    import hashlib

    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        if (
            digest.hexdigest()
            != "c4dd4e1f0abcac6700d0d3bb118d1e0e7576dea264e1de17983bf56ddee36013"
        ):
            raise ValueError("Expected the official ViTDet-L COCO checkpoint")
        f.seek(0)
        state = pickle.load(f, encoding="latin1")["model"]
    return {
        k: torch.as_tensor(v)
        for k, v in state.items()
        if not k.startswith("backbone.net.") and k not in new_outputs()
    }
