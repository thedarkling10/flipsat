import csv
import time

import torch
import torch.nn.functional as F

import config
from src.data import normalize


def augment(xb: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[2])
    k = int(torch.randint(0, 4, (1,)).item())
    return torch.rot90(xb, k, dims=[2, 3]) if k else xb


@torch.no_grad()
def accuracy(model, X_u8, y, norm, batch=config.EVAL_BATCH) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(y), batch):
        out = model(normalize(X_u8[i:i + batch], norm))
        correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(y)


def train(model, Xtr, ytr, Xva, yva, norm, epochs=config.EPOCHS, log_path=None):
    gen = torch.Generator(device="cpu").manual_seed(config.SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    steps = epochs * ((len(ytr) + config.BATCH_SIZE - 1) // config.BATCH_SIZE)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.LR, total_steps=steps)
    best_acc, best_state, rows = -1.0, None, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ytr), generator=gen).to(ytr.device)
        loss_sum = 0.0
        for i in range(0, len(ytr), config.BATCH_SIZE):
            idx = perm[i:i + config.BATCH_SIZE]
            xb = normalize(augment(Xtr[idx]), norm)
            loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
        va = accuracy(model, Xva, yva, norm)
        rows.append({"epoch": ep, "train_loss": loss_sum / len(ytr), "val_acc": va})
        print(f"epoch {ep:2d}  loss {loss_sum / len(ytr):.4f}  val_acc {va:.4f}  "
              f"({time.time() - t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if log_path:
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    return model, best_acc
