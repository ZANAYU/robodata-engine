import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from robodata_engine.ml.features import build_xy, load_labels

class TinyMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()

    logs = pd.read_csv(args.data)
    labels = load_labels(args.labels)
    X, y = build_xy(logs, labels)
    if len(y) < 30:
        raise SystemExit("Not enough labeled rows. Label at least ~30 rows in the UI (normal/anomaly).")

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    ds = TensorDataset(X_t, y_t)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True)

    model = TinyMLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(args.epochs):
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item())
        print(f"epoch {ep+1}/{args.epochs} loss={total/len(dl):.4f}")

    torch.save(model.state_dict(), args.out)
    print(f"✅ Saved torch model to {args.out}")

if __name__ == "__main__":
    main()
