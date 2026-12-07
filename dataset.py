import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

from config import DATA_DIR, SEQ_LEN


def scan_samples():
    samples = []

    for path in DATA_DIR.glob("*/*.npz"):
        label = path.parent.name
        name = path.stem
        person = name.split("_")[0] if "_" in name else "unknown"
        samples.append({
            "path": str(path),
            "label": label,
            "person": person
        })

    return samples


def split_by_person(samples, val_persons, test_persons, val_ratio=0.2):
    by_person = defaultdict(list)
    for item in samples:
        by_person[item["person"]].append(item)

    test = []
    val = []
    train = []

    for person, items in by_person.items():
        if person in test_persons:
            test.extend(items)
        elif person in val_persons:
            val.extend(items)
        else:
            train.extend(items)

    # 还没有指定人员时，按片段划分，仅用于先跑通
    if not val and not test:
        print("警告：未找到指定的验证/测试人员，当前按片段划分。")
        print("正式项目应尽量使用不同人员做测试，避免准确率虚高。")

        all_items = samples.copy()
        random.seed(42)
        random.shuffle(all_items)

        n_val = max(1, int(len(all_items) * val_ratio))
        val = all_items[:n_val]
        test = all_items[n_val:n_val * 2]
        train = all_items[n_val * 2:]

    return train, val, test


class SignDataset(Dataset):
    def __init__(self, samples, label2idx):
        self.samples = samples
        self.label2idx = label2idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        data = np.load(item["path"])["data"].astype(np.float32)

        if len(data) >= SEQ_LEN:
            data = data[:SEQ_LEN]
        else:
            pad = np.repeat(data[-1:], SEQ_LEN - len(data), axis=0)
            data = np.concatenate([data, pad], axis=0)

        x = torch.tensor(data, dtype=torch.float32)
        y = torch.tensor(
            self.label2idx[item["label"]],
            dtype=torch.long
        )
        return x, y
