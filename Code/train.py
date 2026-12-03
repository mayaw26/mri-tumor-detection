# fine-tuning convnext-tiny (pretrained on imagenet) on the preprocessed brisc 2025 mri images
# classes: glioma, meningioma, no_tumor, pituitary
#
# how to run:
#   python train.py --npz brisc_preprocessed.npz

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.fftpack import dct
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]  # alphabetical, label 0 to 3

# ImageNet normalization for pretrained ConvNeXt-Tiny
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


def phash(image):
    # perceptual hash (same steps as the imagehash library): shrink to 32x32,
    # take the dct, keep the 8x8 low frequencies and compare each one to the median
    small = Image.fromarray((image * 255).round().astype(np.uint8)).resize((32, 32), Image.LANCZOS)
    freqs = dct(dct(np.asarray(small, dtype=float), axis=0), axis=1)[:8, :8]
    return (freqs > np.median(freqs)).flatten()


def find_near_duplicates(images, max_bits=6):
    # two images count as near duplicates if their hashes differ by 6 bits or less,
    # anything linked through a chain of near duplicates ends up in the same group
    hashes = np.array([phash(im) for im in images]).astype(np.int32)
    same_bits = hashes @ hashes.T + (1 - hashes) @ (1 - hashes).T
    close = (64 - same_bits) <= max_bits
    rows, cols = np.nonzero(close)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(images), len(images)))
    _, groups = connected_components(graph, directed=False)
    return groups


def make_val_split(images, labels):
    # the npz only has train and test, so we take ~15% of train as validation
    # near duplicates are kept on the same side so the same image doesn't end up in both train and val
    groups = find_near_duplicates(images)
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0)
    train_idx, val_idx = next(folds.split(images, labels, groups))
    return np.sort(train_idx), np.sort(val_idx)


def load_data(args):
    data = np.load(args.npz)
    mri_train = data["mri_train"]
    mri_test = data["mri_test"]
    y_train = np.array([CLASSES.index(label) for label in data["label_train"]])
    y_test = np.array([CLASSES.index(label) for label in data["label_test"]])

    # converting grayscale images to three-channel PyTorch tensors
    # (expand instead of repeat so it doesn't store 3 copies of every image in memory)
    mri_train = torch.from_numpy(mri_train).float().unsqueeze(1).expand(-1, 3, -1, -1)
    mri_test = torch.from_numpy(mri_test).float().unsqueeze(1).expand(-1, 3, -1, -1)

    tr, va = make_val_split(data["mri_train"], y_train)

    splits = {}
    splits["train"] = {"x": mri_train[tr], "y": y_train[tr],
                       "id": data["idx_train"][tr], "plane": data["plane_train"][tr]}
    splits["val"] = {"x": mri_train[va], "y": y_train[va],
                     "id": data["idx_train"][va], "plane": data["plane_train"][va]}
    splits["test"] = {"x": mri_test, "y": y_test,
                      "id": data["idx_test"], "plane": data["plane_test"]}

    # quick check that every split has all 4 classes
    counts = {}
    for name in splits:
        counts[name] = np.bincount(splits[name]["y"], minlength=4)
    print("Split x class counts:\n", pd.DataFrame(counts, index=CLASSES).T)
    return splits


class MRIDataset(Dataset):
    def __init__(self, split, transform):
        self.images = split["x"]
        self.labels = split["y"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


# images are already 224x224 and between 0 and 1 so we don't need to resize
# small rotations/shifts/zoom, left-right flip and brightness/contrast changes for training only
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    normalize,
])
eval_transform = normalize


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    # cuda on colab, mps on a mac, otherwise cpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_epoch(model, loader, loss_fn, optimizer, scaler, scheduler, device):
    model.train()
    use_amp = device.type == "cuda"  # mixed precision only works well on cuda
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            loss = loss_fn(model(x), y)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    use_amp = device.type == "cuda"
    all_probs = []
    all_labels = []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            probs = model(x).softmax(1)
        all_probs.append(probs.float().cpu())
        all_labels.append(y)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def make_optimizer(model, lr, head_lr_mult, weight_decay, head_only):
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    # freeze the backbone when we're only training the head
    for p in backbone_params:
        p.requires_grad = not head_only
    for p in head_params:
        p.requires_grad = True

    groups = [{"params": head_params, "lr": lr * head_lr_mult}]
    if not head_only:
        groups.append({"params": backbone_params, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def make_scheduler(optimizer, total_steps, warmup_steps):
    # lr goes up linearly for the warmup steps, then follows a cosine curve down
    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def train_one(args, splits, seed, out_dir):
    set_seed(seed)
    device = get_device()
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=len(CLASSES),
                              drop_rate=0.2, drop_path_rate=args.drop_path)
    model = model.to(device)

    train_loader = DataLoader(MRIDataset(splits["train"], train_transform), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(MRIDataset(splits["val"], eval_transform), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(MRIDataset(splits["test"], eval_transform), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    checkpoint = out_dir / f"best_seed{seed}.pt"
    best_f1 = -1
    bad_epochs = 0
    history = []

    # stage 1 ("head"): backbone frozen, only the new classifier layer learns
    # stage 2 ("full"): everything unfrozen, backbone gets a smaller lr than the head
    for stage, num_epochs in [("head", args.warmup_epochs), ("full", args.epochs)]:
        if num_epochs == 0:
            continue
        steps = num_epochs * len(train_loader)
        if stage == "head":
            optimizer = make_optimizer(model, args.lr * 10, 1.0, args.wd, head_only=True)
            scheduler = make_scheduler(optimizer, steps, warmup_steps=0)
        else:
            optimizer = make_optimizer(model, args.lr, args.head_lr_mult, args.wd, head_only=False)
            scheduler = make_scheduler(optimizer, steps, warmup_steps=len(train_loader))

        for epoch in range(num_epochs):
            start = time.time()
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer, scaler, scheduler, device)
            probs, labels = predict(model, val_loader, device)
            preds = probs.argmax(1)
            val_acc = accuracy_score(labels, preds)
            val_f1 = f1_score(labels, preds, average="macro")
            history.append({"stage": stage, "epoch": epoch, "train_loss": train_loss,
                            "val_acc": val_acc, "val_f1": val_f1})

            # only used by tune.py, lets optuna stop a bad trial early
            if getattr(args, "report", None):
                args.report(len(history) - 1, val_f1)

            print(f"[seed {seed}][{stage} {epoch + 1}/{num_epochs}] loss {train_loss:.4f} "
                  f"val_acc {val_acc:.4f} val_macroF1 {val_f1:.4f} ({time.time() - start:.0f}s)")

            # save the model whenever val macro f1 improves, stop if it hasn't for a while
            if val_f1 > best_f1:
                best_f1 = val_f1
                bad_epochs = 0
                torch.save(model.state_dict(), checkpoint)
            elif stage == "full":
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print("early stop")
                    break

    history = pd.DataFrame(history)
    history.to_csv(out_dir / f"trainlog_seed{seed}.csv", index=False)

    # when tuning we stop here, the test set doesn't get used at all
    if getattr(args, "no_test", False):
        if not getattr(args, "keep_ckpt", True):
            checkpoint.unlink(missing_ok=True)
        return {"seed": seed, "best_val_macroF1": best_f1,
                "epochs_run": len(history), "best_epoch": int(history["val_f1"].idxmax())}

    # load the best checkpoint and test it once (no test time augmentation)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    probs, labels = predict(model, test_loader, device)
    preds = probs.argmax(1)

    test = pd.DataFrame({
        "id": splits["test"]["id"],
        "plane": splits["test"]["plane"],
        "label": [CLASSES[i] for i in labels],
        "pred": [CLASSES[i] for i in preds],
    })
    test["correct"] = test["label"] == test["pred"]
    test.to_csv(out_dir / f"test_preds_seed{seed}.csv", index=False)

    print(classification_report(labels, preds, target_names=CLASSES, digits=4))
    return {
        "seed": seed,
        "model": MODEL_NAME,
        "best_val_macroF1": best_f1,
        "test_acc": accuracy_score(labels, preds),
        "test_f1_weighted": f1_score(labels, preds, average="weighted"),
        "test_f1_macro": f1_score(labels, preds, average="macro"),
        "per_plane_acc": test.groupby("plane")["correct"].mean().to_dict(),
        "confusion_matrix": confusion_matrix(labels, preds, labels=range(len(CLASSES))).tolist(),
        "report": classification_report(labels, preds, target_names=CLASSES, output_dict=True, digits=4),
    }


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="brisc_preprocessed.npz")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup_epochs", type=int, default=3)  # epochs with the backbone frozen
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head_lr_mult", type=float, default=10.0)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--drop_path", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--workers", type=int, default=0)  # images are already in memory so 0 is fine
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="runs")
    return parser


def summarize(results):
    # mean and std across the seeds
    summary = {}
    for key in ["test_acc", "test_f1_weighted", "test_f1_macro"]:
        values = [r[key] for r in results]
        summary[key] = (float(np.mean(values)), float(np.std(values)))
    return summary


def main():
    args = build_parser().parse_args()
    splits = load_data(args)

    out_dir = Path(args.out) / MODEL_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in args.seeds:
        results.append(train_one(args, splits, seed, out_dir))

    summary = summarize(results)
    print(f"\n{MODEL_NAME}: " + "  ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()))

    with open(out_dir / "results.json", "w") as f:
        json.dump({"args": vars(args), "summary": summary, "runs": results}, f, indent=2)


if __name__ == "__main__":
    main()
