"""Food-101 trainer for Kaggle (GPU T4 x2) -- FA23-BCS-120.

Two modes, chosen automatically:
  * First run  (checkpoint dataset has no model.pt):
        ImageNet-pretrained ResNet-50, fine-tuned on ALL of train.txt for 15-20 epochs
        with DistributedDataParallel on every visible GPU. Also times one epoch on
        1 GPU so the report can show the 1-GPU vs 2-GPU speedup.
  * Retrain    (checkpoint dataset has model.pt):
        load that model, train 5 more epochs on the new batch rows + 30,000 random
        train.txt images, evaluate on test.txt.

Outputs in /kaggle/working: model.pt, metrics.json, train.txt, test.txt, run_log.json.
The split is rebuilt here with the exact code of split.py (Appendix A), so the
model never sees test.txt or the instructor's reserved 10%.
"""
import csv
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

# ----------------------------------------------------------------------------- config
STUDENT_ID = "FA23-BCS-120"
SEED = 726590325
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))

FIRST_MIN_EPOCHS, FIRST_MAX_EPOCHS = 15, 20   # first run: 15-20 epochs (adaptive, see below)
FIRST_TARGET_MIN = float(os.environ.get("TARGET_MIN", 55))  # aim for ~1 hour of training
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000                         # random train.txt images mixed into a retrain
BATCH_PER_GPU = int(os.environ.get("BATCH_PER_GPU", 96))
IMG = int(os.environ.get("IMG_SIZE", 224))
FIRST_LR, RETRAIN_LR = 0.04, 0.004            # SGD, for a global batch of 192 (scaled linearly)
RUN_SPEEDUP_BENCH = os.environ.get("BENCH", "1") == "1"
# test hooks (never set on Kaggle): cap dataset sizes for a quick CPU smoke test
LIMIT_TRAIN = int(os.environ.get("LIMIT_TRAIN", 0))
LIMIT_TEST = int(os.environ.get("LIMIT_TEST", 0))
FORCE_EPOCHS = int(os.environ.get("FORCE_EPOCHS", 0))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- split (== split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):                 # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)       # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ----------------------------------------------------------------------------- locate inputs
def find_inputs():
    """Walk /kaggle/input (shallowly) for Food-101, the batch dataset and the checkpoint."""
    food = batch_dir = ckpt_dir = None
    for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
        p = Path(dirpath)
        if food is None and "images" in dirnames and (p / "meta" / "classes.txt").exists():
            food = p
        if "latest.json" in filenames:
            batch_dir = p
        if "model.pt" in filenames:
            ckpt_dir = p
        depth = len(p.relative_to(INPUT_ROOT).parts)
        # never descend into the 101k image files
        dirnames[:] = [] if depth >= 6 else [d for d in dirnames if d not in ("images", "meta", "__MACOSX")]
    return food, batch_dir, ckpt_dir


# ----------------------------------------------------------------------------- data
class FoodDS(Dataset):
    def __init__(self, items, img_root, train):
        self.items, self.root, self.train = items, Path(img_root), train
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(IMG, scale=(0.25, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.PILToTensor(),
            ])
        else:  # MUST match app/main.py
            self.tf = transforms.Compose([
                transforms.Resize(int(IMG * 256 / 224)),
                transforms.CenterCrop(IMG),
                transforms.PILToTensor(),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rid, y = self.items[i]
        img = Image.open(self.root / f"{rid}.jpg")
        if self.train:
            img.draft("RGB", (IMG, IMG))  # let libjpeg decode at reduced scale -> less CPU per image
        return self.tf(img.convert("RGB")), y


def gpu_normalize(x, dev):
    x = x.to(dev, non_blocking=True).float()
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.contiguous(memory_format=torch.channels_last)


def build_model(n_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


# ----------------------------------------------------------------------------- DDP worker
def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    return port


def worker(rank, world, job):
    """One process per GPU. job: dict describing what to train (picklable)."""
    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world,
                            init_method=f"tcp://127.0.0.1:{job['port']}")
    dev = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED + rank)

    classes = job["classes"]
    model = build_model(len(classes), pretrained=job["pretrained"])
    if job.get("init_state"):
        model.load_state_dict(torch.load(job["init_state"], map_location="cpu", weights_only=True)["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if use_cuda else None)

    cpus = os.cpu_count() or 4
    nw = max(1, cpus // world) if use_cuda else 0
    train_ds = FoodDS(job["train_items"], job["img_root"], train=True)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED)
    loader = DataLoader(train_ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=nw,
                        pin_memory=use_cuda, drop_last=True, persistent_workers=nw > 0,
                        prefetch_factor=4 if nw > 0 else None)

    lr = job["lr"] * (BATCH_PER_GPU * world) / 192
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 1e-4},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    steps_per_epoch = max(1, len(loader))
    warmup = steps_per_epoch if job["warmup"] else 0

    epochs = job["epochs"]            # may be decided after epoch 1 (adaptive)
    epoch_times, history = [], []
    step = 0
    if use_cuda: torch.cuda.synchronize()
    dist.barrier()
    t_run = time.time()
    ep = 0
    while ep < (epochs or 10**9):
        model.train()
        sampler.set_epoch(ep)
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for x, y in loader:
            total = steps_per_epoch * (epochs or FIRST_MAX_EPOCHS)
            if step < warmup:
                cur = lr * (step + 1) / warmup
            else:
                cur = 0.5 * lr * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
            for g in opt.param_groups: g["lr"] = cur
            x = gpu_normalize(x, dev); y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run_loss += loss.item() * y.size(0); seen += y.size(0); step += 1
        if use_cuda: torch.cuda.synchronize()
        dist.barrier()
        dt = time.time() - t0
        epoch_times.append(dt)
        stats = torch.tensor([run_loss, seen], dtype=torch.float64, device=dev)
        dist.all_reduce(stats)
        tl = (stats[0] / max(1, stats[1])).item()
        history.append({"epoch": ep + 1, "train_loss": round(tl, 4), "seconds": round(dt, 1)})
        if rank == 0:
            log(f"[{world} GPU] epoch {ep + 1}/{epochs or '?'}  loss={tl:.4f}  {dt:.1f}s  "
                f"({seen * world / dt:.0f} img/s)")
        if job.get("bench_only"):
            break
        if epochs == 0:  # adaptive: decide the epoch count from the first epoch's speed
            want = min(FIRST_MAX_EPOCHS, max(FIRST_MIN_EPOCHS, round(FIRST_TARGET_MIN * 60 / dt)))
            want = max(2, min(want, int(80 * 60 / dt)))   # graded: train_minutes must stay <= 90
            e = torch.tensor([FORCE_EPOCHS or want], device=dev)
            dist.broadcast(e, 0)
            epochs = int(e.item())
            if rank == 0: log(f"epoch 1 took {dt:.0f}s -> training {epochs} epochs in total")
        ep += 1

    result = {"world": world, "epochs": len(epoch_times), "epoch_seconds": epoch_times, "history": history}
    if not job.get("bench_only"):
        acc = evaluate(model, job["test_items"], job["img_root"], rank, world, dev, use_cuda)
        result["train_minutes"] = (time.time() - t_run) / 60
        result["accuracy"] = acc
        if rank == 0:
            torch.save({"arch": "resnet50", "img_size": IMG, "classes": classes,
                        "state_dict": model.module.state_dict()}, WORK / "model.pt")
            log(f"saved model.pt  test top-1 = {acc:.4f}")
    if rank == 0:
        (WORK / f"_result_{job['tag']}.json").write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


@torch.no_grad()
def evaluate(model, test_items, img_root, rank, world, dev, use_cuda):
    model.eval()
    shard = test_items[rank::world]          # exact sharding, no padding/duplicates
    ds = FoodDS(shard, img_root, train=False)
    nw = max(1, (os.cpu_count() or 4) // world) if use_cuda else 0
    dl = DataLoader(ds, batch_size=BATCH_PER_GPU * 2, num_workers=nw, pin_memory=use_cuda)
    correct = torch.zeros(2, dtype=torch.float64, device=dev)
    for x, y in dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
            pred = model(gpu_normalize(x, dev)).argmax(1)
        correct[0] += (pred.cpu() == y).sum().item(); correct[1] += y.numel()
    dist.all_reduce(correct)
    return (correct[0] / correct[1]).item()


def run(world, job):
    job["port"] = free_port()
    mp.spawn(worker, args=(world, job), nprocs=world, join=True)
    return json.loads((WORK / f"_result_{job['tag']}.json").read_text())


# ----------------------------------------------------------------------------- main
def main():
    t_script = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    log(f"torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
    log(f"GPU count = {n_gpu}  " + ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpu)))
    log(f"CPU count = {os.cpu_count()}")
    if n_gpu == 0 and os.environ.get("ALLOW_CPU") != "1":
        sys.exit("ERROR: no GPU in this Kaggle session. Phone-verify the Kaggle account and keep "
                 "enable_gpu=true / machine_shape=NvidiaTeslaT4 (GPU T4 x2) in kernel-metadata.json.")
    world = max(1, n_gpu)

    food, batch_dir, ckpt_dir = find_inputs()
    log(f"food-101: {food}\nbatch dataset: {batch_dir}\ncheckpoint dataset: {ckpt_dir}")
    if food is None:
        sys.exit("Food-101 (meta/ + images/) not found under " + str(INPUT_ROOT))
    img_root = food / "images"

    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    (WORK / "train.txt").write_text("\n".join(train_ids))
    (WORK / "test.txt").write_text("\n".join(test_ids))
    log(f"split: train={len(train_ids)} test={len(test_ids)}")

    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    to_items = lambda ids: [(r, cidx[r.split("/")[0]]) for r in ids]
    train_items, test_items = to_items(train_ids), to_items(test_ids)
    if LIMIT_TRAIN: train_items = random.Random(0).sample(train_items, LIMIT_TRAIN)
    if LIMIT_TEST: test_items = test_items[:LIMIT_TEST]

    latest = {}
    if batch_dir is not None:
        latest = json.loads((batch_dir / "latest.json").read_text())
    log(f"latest.json: {latest}")
    model_version = latest.get("model_version", "build-0")

    common = {"classes": classes, "img_root": str(img_root), "test_items": test_items}
    if ckpt_dir is None:
        # ------------------------------------------------------------ FIRST RUN
        log("MODE: first run (no checkpoint) -> ImageNet-pretrained ResNet-50 on all of train.txt")
        build_model(len(classes), pretrained=True)  # download weights once, before the workers start
        speed = {}
        if RUN_SPEEDUP_BENCH and world >= 2:
            log("speedup benchmark: one epoch on 1 GPU ...")
            r1 = run(1, {**common, "tag": "bench1", "train_items": train_items, "pretrained": True,
                         "lr": FIRST_LR, "warmup": True, "epochs": 1, "bench_only": True})
            speed["epoch_seconds_1gpu"] = round(r1["epoch_seconds"][0], 1)
        r = run(world, {**common, "tag": "main", "train_items": train_items, "pretrained": True,
                        "lr": FIRST_LR, "warmup": True, "epochs": FORCE_EPOCHS if LIMIT_TRAIN else 0})
        if speed:
            speed[f"epoch_seconds_{world}gpu"] = round(r["epoch_seconds"][0], 1)
            speed["speedup"] = round(speed["epoch_seconds_1gpu"] / r["epoch_seconds"][0], 2)
            speed["efficiency"] = round(speed["speedup"] / world, 2)
            log(f"SPEEDUP: 1 GPU {speed['epoch_seconds_1gpu']}s/epoch vs {world} GPUs "
                f"{r['epoch_seconds'][0]:.1f}s/epoch -> x{speed['speedup']}")
        metrics = {
            "accuracy": round(r["accuracy"], 4),
            "model_version": model_version,
            "trained_on_batch": "none",
            "gpus": world,
            "train_minutes": round(r["train_minutes"], 1),
            "student_id": STUDENT_ID,
            "mode": "first_run",
            "epochs": r["epochs"],
            "train_images": len(train_items),
            "speedup_bench": speed,
            "history": r["history"],
        }
    else:
        # ------------------------------------------------------------ RETRAIN
        prev = json.loads((ckpt_dir / "metrics.json").read_text()) if (ckpt_dir / "metrics.json").exists() else {}
        batch_name = latest.get("batch", "none")
        batch_items, skipped = [], 0
        bfile = batch_dir / latest["batch_file"] if batch_dir is not None and latest.get("batch_file") else None
        if bfile is not None and bfile.exists():
            with open(bfile, newline="") as f:
                for row in csv.DictReader(f):
                    rid = (row.get("image_id") or "").strip().removesuffix(".jpg")
                    lab = (row.get("label") or "").strip()      # class ALWAYS from the label column
                    if lab in cidx and (img_root / f"{rid}.jpg").exists():
                        batch_items.append((rid, cidx[lab]))
                    else:
                        skipped += 1
        log(f"MODE: retrain from checkpoint (prev acc={prev.get('accuracy')}, "
            f"version={prev.get('model_version')}) on {batch_name}: {len(batch_items)} rows "
            f"({skipped} skipped) + {RETRAIN_EXTRA} random train.txt images")
        rng = random.Random(f"{SEED}-{batch_name}-{model_version}")
        extra = rng.sample(train_items, min(RETRAIN_EXTRA, len(train_items)))
        r = run(world, {**common, "tag": "retrain", "train_items": batch_items + extra, "pretrained": False,
                        "init_state": str(ckpt_dir / "model.pt"), "lr": RETRAIN_LR, "warmup": False,
                        "epochs": FORCE_EPOCHS or RETRAIN_EPOCHS})
        metrics = {
            "accuracy": round(r["accuracy"], 4),
            "model_version": model_version,
            "trained_on_batch": batch_name,
            # gpus / train_minutes describe the FIRST full training run -> carried over unchanged
            "gpus": prev.get("gpus", world),
            "train_minutes": prev.get("train_minutes"),
            "student_id": STUDENT_ID,
            "mode": "retrain",
            "previous_accuracy": prev.get("accuracy"),
            "previous_model_version": prev.get("model_version"),
            "retrain_gpus": world,
            "retrain_minutes": round(r["train_minutes"], 1),
            "batch_rows": len(batch_items),
            "epochs": r["epochs"],
            "history": r["history"],
            "first_run": {k: prev.get(k) for k in ("train_minutes", "kaggle_minutes", "speedup_bench", "epochs")},
        }

    metrics["kaggle_minutes"] = round((time.time() - t_script) / 60, 1)
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for p in WORK.glob("_result_*.json"): p.unlink()
    log("metrics.json:\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
