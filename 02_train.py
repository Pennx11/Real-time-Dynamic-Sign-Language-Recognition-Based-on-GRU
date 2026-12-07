import json

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

from config import (
    CLASSES,
    MODEL_PATH,
    LABEL_MAP_PATH,
    CONFUSION_PATH,
    EPOCHS,
    BATCH_SIZE,
    LR,
    VAL_RATIO,
    TEST_PERSONS,
    VAL_PERSONS
)
from dataset import scan_samples, split_by_person, SignDataset
from model import GRUModel

samples = scan_samples()
if not samples:
    raise SystemExit("没有找到数据，请先运行 01_capture.py")

found_labels = sorted({item["label"] for item in samples})
unknown = [label for label in found_labels if label not in CLASSES]
if unknown:
    print("提示：发现 config.CLASSES 之外的类别：", unknown)

labels = found_labels if found_labels else CLASSES
label2idx = {label: i for i, label in enumerate(labels)}
idx2label = {i: label for label, i in label2idx.items()}

train_items, val_items, test_items = split_by_person(
    samples,
    VAL_PERSONS,
    TEST_PERSONS,
    VAL_RATIO
)

print(f"训练片段：{len(train_items)}")
print(f"验证片段：{len(val_items)}")
print(f"测试片段：{len(test_items)}")

train_loader = DataLoader(
    SignDataset(train_items, label2idx),
    batch_size=BATCH_SIZE,
    shuffle=True
)
val_loader = DataLoader(
    SignDataset(val_items, label2idx),
    batch_size=BATCH_SIZE,
    shuffle=False
)
test_loader = DataLoader(
    SignDataset(test_items, label2idx),
    batch_size=BATCH_SIZE,
    shuffle=False
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GRUModel(len(labels)).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            pred = output.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    acc = correct / max(total, 1)
    print(
        f"Epoch {epoch + 1:02d} | "
        f"loss={total_loss / max(len(train_loader), 1):.4f} | "
        f"val_acc={acc:.4f}"
    )

    if acc >= best_acc:
        best_acc = acc
        torch.save(
            {
                "model_state": model.state_dict(),
                "labels": labels
            },
            MODEL_PATH
        )
        with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
            json.dump(label2idx, f, ensure_ascii=False, indent=2)

print("训练完成，最佳验证准确率：", best_acc)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

all_true = []
all_pred = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        output = model(x)
        pred = output.argmax(dim=1).cpu().numpy()
        all_pred.extend(pred.tolist())
        all_true.extend(y.numpy().tolist())

if all_true:
    print(classification_report(
        all_true,
        all_pred,
        target_names=labels,
        zero_division=0
    ))

    cm = confusion_matrix(all_true, all_pred, labels=list(range(len(labels))))
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(CONFUSION_PATH, dpi=150)
    print("混淆矩阵已保存：", CONFUSION_PATH)
else:
    print("没有测试集，可增加 p03 的数据后重新训练。")
