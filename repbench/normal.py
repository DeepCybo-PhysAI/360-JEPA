import json

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from pano_jepa import precision


def normal(model, data, dest):
    manifest = json.loads((data / "manifest.json").read_text())
    encoder = model
    name = "normal"

    def get_features(names):
        features, labels = [], []
        with torch.no_grad():
            for i in range(0, len(names), 8):
                rgbs = []
                for key in names[i : i + 8]:
                    for suffix, target in [("rgb", rgbs), ("normal", labels)]:
                        with Image.open(data / (key + "." + suffix + ".png")) as im:
                            target.append(
                                torch.from_numpy(np.array(im)).permute(2, 0, 1)
                            )
                x = torch.stack(rgbs).cuda().float().div_(255)
                x = (
                    x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                with precision.autocast():
                    z = encoder(x[:, :, None])
                assert z.shape[1:] == (512, 1024)
                features.append(
                    precision.store(z.transpose(1, 2).reshape(-1, 1024, 16, 32)).cpu()
                )
        return torch.cat(features), torch.stack(labels)

    xt, yt = get_features(manifest["train"])
    xe, ye = get_features(manifest["test"])
    torch.manual_seed(42)
    head = torch.nn.Conv2d(1024, 3, 1).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    order = torch.Generator().manual_seed(42)

    def outputs(x, codes):
        pred = F.interpolate(
            head(x.cuda().float()),
            size=(512, 1024),
            mode="bilinear",
            align_corners=False,
        )
        codes = codes.cuda()
        valid = ~(codes == 128).all(1)
        gt = codes.float() / 127.5 - 1.0
        assert valid.any()
        return pred, gt, valid

    for epoch in range(8):
        for idx in torch.randperm(len(xt), generator=order).split(8):
            p, g, v = outputs(xt[idx], yt[idx])
            loss = (1 - F.cosine_similarity(p, g, dim=1)[v]).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(name, epoch + 1, loss.item(), flush=True)

    errors = []
    with torch.no_grad():
        for i in range(0, len(xe), 8):
            p, g, v = outputs(xe[i : i + 8], ye[i : i + 8])
            p = F.normalize(p, dim=1)
            p = F.normalize((p + 1) * 127.5 * 2 / 255 - 1, dim=1)
            g = F.normalize(g, dim=1)
            angles = 2 * torch.atan2((p - g).norm(dim=1), (p + g).norm(dim=1))
            errors.append(angles[v].rad2deg().cpu())
    e = torch.cat(errors)
    score = {str(t): 100 * (e < t).float().mean().item() for t in (11.25, 22.5, 30)}
    score.update(
        mean=e.mean().item(),
        median=e.median().item(),
        rmse=e.square().mean().sqrt().item(),
    )
    torch.save(head.cpu().state_dict(), dest / "normal_head.pt")
    return score
