import argparse
import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from pano_jepa import models
from pano_jepa.data import Panoramas, normalize
from pano_jepa.geometry import area, directions, masks, warp


def options():
    parser = argparse.ArgumentParser(
        description="One-pass 360-JEPA adaptation with torchrun"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="Spawn this many local workers without torchrun (single node).",
    )
    return parser.parse_args()


def save(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def report(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def backend():
    """Return the distributed backend: NCCL when available, Gloo otherwise."""
    override = os.environ.get("PANO_JEPA_BACKEND")
    if override:
        return override
    return "nccl" if dist.is_nccl_available() else "gloo"


def device():
    """Return the training device: CUDA, then MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def peak_memory_mib(dev):
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if dev == "mps":
        return torch.mps.current_allocated_memory() / 2**20
    return 0.0


def launch(args):
    """Spawn local workers without torchrun's TCPStore rendezvous.

    torchrun cannot start on native Windows wheels built without libuv, while
    the env:// rendezvous used by init_process_group defaults to USE_LIBUV=0.
    """
    count = args.nproc_per_node
    if count not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8 processes per node")
    if device() == "mps":
        raise ValueError("MPS training runs in a single process; omit --nproc-per-node.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(count),
        LOCAL_WORLD_SIZE=str(count),
    )
    script = str(Path(__file__).resolve())
    procs = []
    try:
        for rank in range(count):
            child = dict(env, RANK=str(rank), LOCAL_RANK=str(rank))
            procs.append(
                subprocess.Popen([sys.executable, script, *sys.argv[1:]], env=child)
            )
        codes = [proc.wait() for proc in procs]
    except BaseException:
        for proc in procs:
            proc.terminate()
        raise
    if any(codes):
        raise SystemExit(max(codes))


def main():
    args = options()
    if "LOCAL_RANK" not in os.environ and args.nproc_per_node > 1:
        launch(args)
        return
    out = args.output
    dev = device()
    launched = "LOCAL_RANK" in os.environ
    if dev == "mps" and launched and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError(
            "MPS training runs in a single process; launch train.py without torchrun."
        )
    distributed = launched and dev != "mps"
    if distributed:
        rank = int(os.environ["LOCAL_RANK"])
        if dev == "cuda":
            torch.cuda.set_device(rank)
        dist.init_process_group(backend())
        if dist.get_world_size() != int(os.environ["LOCAL_WORLD_SIZE"]):
            raise ValueError("Use a single node")
        world = dist.get_world_size()
    else:
        rank, world = 0, 1
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["objective"] not in ("patch_ce", "continuous_l1") or cfg[
        "target_frame"
    ] not in ("same", "cross"):
        raise ValueError("Invalid objective or target_frame")
    use_ibot = cfg["objective"] == "patch_ce"
    cross = cfg["target_frame"] == "cross"
    n, batch, width = 4, 32, 1024
    if world not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8 GPUs")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    folder = out
    folder.mkdir(parents=True, exist_ok=True)
    rows = Panoramas(args.manifest)
    steps = len(rows) // batch
    if not steps:
        raise ValueError("The manifest must contain at least 32 samples")
    cohort = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[
        : steps * batch
    ]
    ids = (
        cohort
        if cfg["seed"] == 42
        else cohort[
            torch.randperm(
                len(cohort), generator=torch.Generator().manual_seed(cfg["seed"])
            )
        ]
    )
    order = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    signature = {
        "config": cfg,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "world": world,
        "order": order,
    }
    if (out / "encoder.pt").exists():
        raise FileExistsError("Completed run. Choose a new output directory.")
    student = models.encoder(cfg).to(dev).train()
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    predictor = models.predictor(cfg).to(dev)
    if distributed:
        ddp_kwargs = dict(
            device_ids=[rank] if dev == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )
        enc = DDP(student, **ddp_kwargs)
        pred = DDP(predictor, **ddp_kwargs)
    else:
        enc, pred = student, predictor
    aux = torch.nn.ModuleDict().to(dev)
    if use_ibot:
        aux["prototypes"] = torch.nn.Sequential(
            torch.nn.Linear(width, 2048),
            torch.nn.GELU(),
            torch.nn.Linear(2048, cfg["prototypes"]),
        ).to(dev)
        target_head = copy.deepcopy(aux["prototypes"]).eval().requires_grad_(False)
        center = torch.zeros(cfg["prototypes"], device=dev)
    if distributed:
        heads = {
            k: DDP(v, device_ids=[rank] if dev == "cuda" else None)
            for k, v in aux.items()
        }
    else:
        heads = aux
    active = (
        list(student.parameters())
        + list(predictor.parameters())
        + list(aux.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": student.parameters(), "lr": cfg["encoder_lr"]},
            {
                "params": list(predictor.parameters()) + list(aux.parameters()),
                "lr": cfg["predictor_lr"],
            },
        ],
        weight_decay=cfg["weight_decay"],
    )
    mgen = torch.Generator().manual_seed(cfg["mask_seed"])
    rgen = np.random.RandomState(cfg["rotation_seed"])
    resume = folder / "resume.pt"
    done = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["signature"] != signature:
            raise ValueError("Resume configuration mismatch")
        state["rgen"][1] = state["rgen"][1].numpy().astype(np.uint32)
        for model, key in [
            (student, "student"),
            (teacher, "teacher"),
            (predictor, "predictor"),
        ]:
            model.load_state_dict(state[key])
        aux.load_state_dict(state["aux"])
        if use_ibot:
            target_head.load_state_dict(state["target_head"])
            center.copy_(state["center"])
        opt.load_state_dict(state["opt"])
        done = state["step"]
        mgen.set_state(state["mgen"])
        rgen.set_state(tuple(state["rgen"]))
        del state
    if rank == 0:
        report(out / "settings.json", signature)
    indices = ids.reshape(-1, 8, n)[done:, rank::world].reshape(-1)
    loader = DataLoader(
        torch.utils.data.Subset(rows, indices.tolist()),
        batch_size=batch // world,
        num_workers=2,
    )
    pixels = directions(256, 512, dev)
    high_pixels = directions(384, 768, dev)
    patches = directions(16, 32, dev)
    start = time.monotonic()
    for step, (low_batch, high_batch) in enumerate(loader, done + 1):
        vis, hid = masks(batch, mgen, dev)
        rotations = []
        for _ in range(4):
            axes = rgen.normal(size=(8, 3))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            rotations.append(axes * rgen.uniform(0, np.pi / 2, (8, 1)))
        matrices = Rotation.from_rotvec(np.concatenate(rotations)).as_matrix()
        update_loss = torch.zeros((), device=dev)
        for virtual_rank, lo, hi in zip(
            range(rank, 8, world), low_batch.split(n), high_batch.split(n)
        ):
            sl = slice(virtual_rank * n, (virtual_rank + 1) * n)
            mat = torch.tensor(matrices[sl], device=dev, dtype=torch.float32)
            gh, gw = 24, 48
            hidden = hid[sl]
            x = warp(normalize(lo.to(dev))[:, :, 0], pixels, mat)[:, :, None]
            indices_for_logits = torch.cat([hidden, vis[sl]], dim=1)
            torch.manual_seed(cfg["seed"] * 1000000 + step * 8 + virtual_rank)
            transform = mat if cross else torch.eye(3, device=mat.device).expand_as(mat)
            image = normalize(hi.to(dev))
            if not cross:
                image = warp(image[:, :, 0], high_pixels, mat)[:, :, None]
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                tokens = teacher(image)
            if use_ibot:
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                    logits = target_head(tokens).float()
                mean = logits.mean((0, 1))
                if distributed:
                    dist.all_reduce(mean)
                center.lerp_(mean / world, 1 - cfg["center_momentum"])
                grid = logits.transpose(1, 2).reshape(n, -1, gh, gw)
                aligned = warp(grid, patches, transform).flatten(2).transpose(1, 2)
                q = (
                    (
                        aligned.gather(
                            1,
                            indices_for_logits[:, :, None].expand(
                                -1, -1, logits.shape[-1]
                            ),
                        )
                        - center
                    )
                    / cfg["teacher_temp"]
                ).softmax(-1)
                del grid, logits, aligned
            else:
                field = (
                    F.layer_norm(tokens.float(), (width,))
                    .transpose(1, 2)
                    .reshape(n, width, gh, gw)
                )
                aligned = warp(field, patches, transform).flatten(2).transpose(1, 2)
                targets = F.layer_norm(aligned, (width,)).gather(
                    1, indices_for_logits[:, :, None].expand(-1, -1, width)
                )
            with torch.autocast(dev, dtype=torch.bfloat16):
                features = enc(x, masks=[vis[sl]])
                a, b = pred(features, vis[sl], hidden, mod="image")
                if use_ibot:
                    student_logits = heads["prototypes"](
                        torch.cat([a, b], dim=1)
                    ).float()
                    error = -(
                        q * (student_logits / cfg["student_temp"]).log_softmax(-1)
                    ).sum(-1)
                else:
                    error = (torch.cat([a, b], dim=1).float() - targets).abs().mean(-1)
                masked_error = error[:, : hidden.shape[1]]
                weights = area(hid)
                denom = weights.reshape(4, 8, -1)[virtual_rank // 2].sum()
                loss = 2 * (masked_error * weights[sl]).sum() / denom
                weights = area(vis)
                denom = weights.reshape(4, 8, -1)[virtual_rank // 2].sum()
                loss = (
                    loss
                    + cfg["context_weight"]
                    * 2
                    * (error[:, hidden.shape[1] :] * weights[sl]).sum()
                    / denom
                )
            (loss * (world / 8)).backward()
            update_loss += loss.detach() * (world / 8)
        grad = torch.nn.utils.clip_grad_norm_(active, 1, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(
                list(teacher.parameters()), list(student.parameters()), 1 - cfg["ema"]
            )
        if use_ibot:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(target_head.parameters()),
                    list(aux["prototypes"].parameters()),
                    1 - cfg["ema"],
                )
        if step == 1 or step % 32 == 0 or step == steps:
            avg = update_loss.clone()
            if distributed:
                dist.all_reduce(avg)
            avg /= world
            peak = torch.tensor(peak_memory_mib(dev), device=dev)
            if distributed:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                rec = {
                    "step": step,
                    "seconds": time.monotonic() - start,
                    "from_step": done,
                    "loss": avg.item(),
                    "grad": grad.item(),
                    "gpus": world,
                    "peak_allocated_mib": peak.item(),
                }
                report(out / "progress.json", rec)
                with (out / "loss.jsonl").open("a") as stream:
                    stream.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
        if step % 625 == 0 or step == steps:
            if rank == 0:
                if step == steps:
                    save(folder / "encoder.pt", student.state_dict())
                else:
                    rng = list(rgen.get_state())
                    rng[1] = torch.from_numpy(rng[1].astype(np.int64))
                    save(
                        resume,
                        {
                            "signature": signature,
                            "aux": aux.state_dict(),
                            "target_head": target_head.state_dict()
                            if use_ibot
                            else None,
                            "center": center if use_ibot else None,
                            "step": step,
                            "student": student.state_dict(),
                            "teacher": teacher.state_dict(),
                            "predictor": predictor.state_dict(),
                            "opt": opt.state_dict(),
                            "mgen": mgen.get_state(),
                            "rgen": rng,
                        },
                    )
            if distributed:
                dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
