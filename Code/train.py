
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
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

# same order as the y column in splits.csv
CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
PLANES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}


def get_plane(path):
    # filenames look like brisc2025_train_00001_gl_ax_t1.jpg
    code = Path(path).stem.split("_")[4]
    return PLANES.get(code, code)


def load_splits(args):
    df = pd.read_csv(args.splits_csv)

    if args.inspect:
        print(df.head())
        print("\ncolumns:", list(df.columns))
        for col in df.columns:
            if df[col].nunique() < 15:
                print(f"\n{col}: {df[col].value_counts().to_dict()}")
        raise SystemExit

    root = Path(args.image_root)
    df["filepath"] = [str(root / rel) for rel in df["rel"]]

    exists = df["filepath"].map(lambda p: Path(p).is_file())
    if not exists.all():
        print(f"WARNING: {(~exists).sum()} images missing on disk, skipping them")
        df = df[exists]
    if len(df) == 0:
        raise SystemExit(f"No images found in {root}, check --image_root")

    df["label"] = df["label"].str.strip().str.lower()
    df["plane"] = df["filepath"].map(get_plane)
    df["y"] = df["label"].map(CLASSES.index)
    df = df[df["exclude_reason"].isna()]
    df["split"] = df["split"].str.strip().str.lower()

    print("Split x class counts:\n", pd.crosstab(df["split"], df["label"]))
    return df


class MRIDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["filepath"].tolist()
        self.labels = df["y"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # MRIs are grayscale but the pretrained models expect 3 channels
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


class PadToSquare:
    # some images are 216x369, so pad with black instead of stretching them
    def __call__(self, img):
        w, h = img.size
        size = max(w, h)
        new_img = Image.new(img.mode, (size, size))
        new_img.paste(img, ((size - w) // 2, (size - h) // 2))
        return new_img


def get_transforms(model, size):
    config = timm.data.resolve_data_config({}, model=model)
    normalize = T.Normalize(config["mean"], config["std"])

    train_transform = T.Compose([
        PadToSquare(),
        T.Resize((size, size)),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        normalize,
    ])
    eval_transform = T.Compose([
        PadToSquare(),
        T.Resize((size, size)),
        T.ToTensor(),
        normalize,
    ])
    return train_transform, eval_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_epoch(model, loader, loss_fn, optimizer, scaler, scheduler, device):
    model.train()
    use_amp = device.type == "cuda"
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
def predict(model, loader, device, flip_tta=False):
    model.eval()
    use_amp = device.type == "cuda"
    all_probs = []
    all_labels = []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            probs = model(x).softmax(1)
            if flip_tta:
                # average with the prediction on the left-right flipped image
                flipped = model(torch.flip(x, dims=[3])).softmax(1)
                probs = (probs + flipped) / 2
        all_probs.append(probs.float().cpu())
        all_labels.append(y)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def make_optimizer(model, lr, head_lr_mult, weight_decay, head_only):
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    for p in backbone_params:
        p.requires_grad = not head_only
    for p in head_params:
        p.requires_grad = True

    groups = [{"params": head_params, "lr": lr * head_lr_mult}]
    if not head_only:
        groups.append({"params": backbone_params, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def make_scheduler(optimizer, total_steps, warmup_steps):
    # linear warmup, then cosine decay
    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def train_one(args, df, seed, out_dir):
    set_seed(seed)
    device = get_device()
    model = timm.create_model(args.model, pretrained=True, num_classes=len(CLASSES),
                              drop_rate=0.2, drop_path_rate=args.drop_path)
    model = model.to(device)
    train_transform, eval_transform = get_transforms(model, args.img_size)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    def make_loader(data, transform, shuffle):
        return DataLoader(MRIDataset(data, transform), batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=(device.type == "cuda"),
                          persistent_workers=args.workers > 0, drop_last=shuffle)

    train_loader = make_loader(train_df, train_transform, True)
    val_loader = make_loader(val_df, eval_transform, False)
    test_loader = make_loader(test_df, eval_transform, False)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    checkpoint = out_dir / f"best_seed{seed}.pt"
    best_f1 = -1
    bad_epochs = 0
    history = []

    # stage 1: freeze the backbone and only train the new head for a few epochs
    # stage 2: unfreeze everything, backbone gets a smaller learning rate than the head
    stages = [("head", args.warmup_epochs), ("full", args.epochs)]
    for stage, num_epochs in stages:
        if num_epochs == 0:
            continue
        head_only = stage == "head"
        if head_only:
            optimizer = make_optimizer(model, args.lr * 10, 1.0, args.wd, head_only=True)
            scheduler = make_scheduler(optimizer, num_epochs * len(train_loader), warmup_steps=0)
        else:
            optimizer = make_optimizer(model, args.lr, args.head_lr_mult, args.wd, head_only=False)
            scheduler = make_scheduler(optimizer, num_epochs * len(train_loader), warmup_steps=len(train_loader))

        for epoch in range(num_epochs):
            start = time.time()
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer, scaler, scheduler, device)
            probs, labels = predict(model, val_loader, device)
            preds = probs.argmax(1)
            val_acc = accuracy_score(labels, preds)
            val_f1 = f1_score(labels, preds, average="macro")
            history.append({"stage": stage, "epoch": epoch, "train_loss": train_loss,
                            "val_acc": val_acc, "val_f1": val_f1})

            # tune.py passes this in so optuna can stop bad trials early
            if getattr(args, "report", None):
                args.report(len(history) - 1, val_f1)

            print(f"[seed {seed}][{stage} {epoch + 1}/{num_epochs}] loss {train_loss:.4f} "
                  f"val_acc {val_acc:.4f} val_macroF1 {val_f1:.4f} ({time.time() - start:.0f}s)")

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

    # during tuning we only care about validation, the test set isn't touched
    if getattr(args, "no_test", False):
        if not getattr(args, "keep_ckpt", True):
            checkpoint.unlink(missing_ok=True)
        return {"seed": seed, "best_val_macroF1": best_f1,
                "epochs_run": len(history), "best_epoch": int(history["val_f1"].idxmax())}

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    probs, labels = predict(model, test_loader, device, flip_tta=True)
    preds = probs.argmax(1)

    test_df = test_df.copy()
    test_df["pred"] = [CLASSES[i] for i in preds]
    test_df["correct"] = preds == labels
    test_df[["filepath", "label", "plane", "pred", "correct"]].to_csv(
        out_dir / f"test_preds_seed{seed}.csv", index=False)

    print(classification_report(labels, preds, target_names=CLASSES, digits=4))
    return {
        "seed": seed,
        "model": args.model,
        "best_val_macroF1": best_f1,
        "test_acc": accuracy_score(labels, preds),
        "test_f1_weighted": f1_score(labels, preds, average="weighted"),
        "test_f1_macro": f1_score(labels, preds, average="macro"),
        "per_plane_acc": test_df.groupby("plane")["correct"].mean().to_dict(),
        "confusion_matrix": confusion_matrix(labels, preds, labels=range(len(CLASSES))).tolist(),
        "report": classification_report(labels, preds, target_names=CLASSES, output_dict=True, digits=4),
    }


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_csv", required=True)
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--inspect", action="store_true", help="just print the csv info and exit")
    parser.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup_epochs", type=int, default=3, help="epochs with the backbone frozen")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head_lr_mult", type=float, default=10.0)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--drop_path", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="runs")
    return parser


def summarize(results):
    summary = {}
    for key in ["test_acc", "test_f1_weighted", "test_f1_macro"]:
        values = [r[key] for r in results]
        summary[key] = (float(np.mean(values)), float(np.std(values)))
    return summary


def main():
    args = build_parser().parse_args()
    df = load_splits(args)

    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [train_one(args, df, seed, out_dir) for seed in args.seeds]
    summary = summarize(results)
    print(f"\n{args.model}: " + "  ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()))

    with open(out_dir / "results.json", "w") as f:
        json.dump({"args": vars(args), "summary": summary, "runs": results}, f, indent=2)


if __name__ == "__main__":
    main()
