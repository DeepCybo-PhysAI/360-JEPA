import torch

MIN_DEPTH = 0.1
MAX_DEPTH = 5.12


@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    n_valid = 0
    sum_d1 = 0.0
    sum_d2 = 0.0
    sum_d3 = 0.0
    sum_sq = 0.0
    sum_abs = 0.0
    sum_abs_rel = 0.0
    for batch in dataloader:
        rgb = batch["sphere_rgb"].cuda(non_blocking=True)
        target = batch["sphere_gt_depth"].cuda(non_blocking=True)
        mask = batch["sphere_valid_mask"].cuda(non_blocking=True)
        pred = model(rgb).squeeze(-1)
        pred = pred.clamp(MIN_DEPTH, MAX_DEPTH)
        target = target.clamp(MIN_DEPTH, MAX_DEPTH)
        mask_f = mask.float()
        thresh = torch.max(target / pred, pred / target)
        sum_d1 += ((thresh < 1.25).float() * mask_f).sum().item()
        sum_d2 += ((thresh < 1.25**2).float() * mask_f).sum().item()
        sum_d3 += ((thresh < 1.25**3).float() * mask_f).sum().item()
        diff = pred - target
        sum_sq += (diff**2 * mask_f).sum().item()
        sum_abs += (diff.abs() * mask_f).sum().item()
        sum_abs_rel += (diff.abs() / target * mask_f).sum().item()
        n_valid += mask_f.sum().item()
    n = max(n_valid, 1)
    return {
        "delta1": sum_d1 / n,
        "delta2": sum_d2 / n,
        "delta3": sum_d3 / n,
        "rmse": (sum_sq / n) ** 0.5,
        "mae": sum_abs / n,
        "abs_rel": sum_abs_rel / n,
    }
