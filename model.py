"""
Fashion-MNIST Classifier in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_fashion_mnist
import urllib.request
import tempfile
import os
import gzip
import numpy as np
import torch

def load_fashion_mnist(n_train=10000, n_test=2000):
    # TODO: download the four idx gz files once, parse with np.frombuffer, return float tensors in 0-1 and int64 labels.
    base_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    base_dir = tempfile.gettempdir()
    
    files = [
        "train-images-idx3-ubyte.gz", 
        "train-labels-idx1-ubyte.gz", 
        "t10k-images-idx3-ubyte.gz", 
        "t10k-labels-idx1-ubyte.gz"
    ]
    datas = []

    for file in files:
        path = os.path.join(base_dir, file)
        if not os.path.exists(path):
            urllib.request.urlretrieve(base_url + file, path)

        with gzip.open(path) as f:
            content = f.read()
        offset = 8 if "labels" in file else 16
        data = np.frombuffer(content, dtype=np.uint8, offset=offset).copy()
        
        if "images" in file:
            data = data.reshape(-1, 28, 28)
            data = torch.tensor(data, dtype=torch.float32) / 255.0
        else:
            data = torch.tensor(data, dtype=torch.int64)
        data = data[:n_test] if "t10k" in file else data[:n_train]
        
        datas.append(data)

    return {
        'X_train': datas[0],
        'y_train': datas[1],
        'X_test': datas[2],
        'y_test': datas[3],
    }

# Step 2 - FashionDataset
from torch.utils.data import Dataset
import torch

class FashionDataset(Dataset):
    def __init__(self, X, y, mean=0.2860, std=0.3530):
        # TODO: store X, y, mean, std
        self.X = X
        self.y = y
        self.mean = mean
        self.std = std

    def __len__(self):
        # TODO
        return len(self.y)

    def __getitem__(self, i):
        # TODO: ((X[i] - mean) / std, y[i])
        item = (self.X[i] - self.mean) / self.std
        label = self.y[i]
        return item, label

# Step 3 - make_loaders
import torch
from torch.utils.data import DataLoader

def make_loaders(data, batch_size=64, val_size=2000, seed=42):
    # TODO: last val_size training images -> validation; seeded shuffled train loader; return loaders + sizes.
    g = torch.Generator().manual_seed(seed)

    X_train = data['X_train'][:-val_size]
    y_train = data['y_train'][:-val_size]
    X_val = data['X_train'][-val_size:]
    y_val = data['y_train'][-val_size:]
    X_test = data['X_test']
    y_test = data['y_test']
    
    train_dataset = FashionDataset(X_train, y_train)
    val_dataset = FashionDataset(X_val, y_val)
    test_dataset = FashionDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "sizes": (len(train_dataset), len(val_dataset), len(test_dataset))
    }

# Step 4 - MLP
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, hidden1=300, hidden2=100, n_classes=10):
        super().__init__()
        # TODO: fc1 (784 -> hidden1), fc2 (hidden1 -> hidden2), out (hidden2 -> n_classes)
        self.fc1 = nn.Linear(in_features=784, out_features=hidden1)
        self.fc2 = nn.Linear(in_features=hidden1, out_features=hidden2)
        self.out = nn.Linear(in_features=hidden2, out_features=n_classes)

    def forward(self, x):
        # TODO: flatten, ReLU after fc1 and fc2, return logits
        logits = torch.flatten(x, start_dim=1)
        logits = torch.relu(self.fc1(logits))
        logits = torch.relu(self.fc2(logits))
        logits = self.out(logits)
        return logits

def count_parameters(model):
    # TODO: number of trainable parameters as an int
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 5 - train_one_epoch
def train_one_epoch(model, loader, loss_fn, optimizer):
    # TODO: model.train(); per batch: zero_grad, forward, loss, backward, step; return mean batch loss.
    model.train()
    losses = 0
    sizes = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()

        losses += loss.item()
        sizes += 1

    return losses / sizes

# Step 6 - evaluate
import torch

def evaluate(model, loader, loss_fn):
    # TODO: eval mode + no_grad; return (mean loss over examples, accuracy) as floats.
    total = 0.0
    acc = 0.0
    n = 0.0
    model.eval()

    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            total += loss.item() * len(yb)
            acc += (yb == logits.argmax(dim=1)).sum().item()
            n += len(yb)

    return total / n, acc / n

# Step 7 - fit
import torch
import torch.nn as nn
import copy

def fit(model, loaders, epochs=5, lr=0.05, seed=42):
    # TODO: seeded SGD training with a validation pass per epoch; restore the best-val-accuracy weights; return history.
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = {
        'best_epoch': -1, 
        'train_loss': [], 
        'val_acc': [], 
        'val_loss': [],
    }
    best_acc = -1

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, loaders['train'], loss_fn, optimizer)
        val_loss, val_acc = evaluate(model, loaders['val'], loss_fn)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        if best_acc < val_acc:
            best_acc = val_acc
            history['best_epoch'] = int(epoch)
            best = copy.deepcopy(model.state_dict())
    
    model.load_state_dict(best)

    return history

# Step 8 - lr_range_test
import torch
import torch.nn as nn
from itertools import islice

def lr_range_test(make_model, loader, lrs, n_batches=20, seed=42):
    # TODO: fresh seeded model per lr; mean loss over the first n_batches; return {lr: loss}.
    results = {}
    criterion = nn.CrossEntropyLoss()

    for lr in lrs:
        torch.manual_seed(seed)
        model = make_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        total_loss = 0.0
        n = 0.0

        model.train()
        for xb, yb in islice(loader, n_batches):
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item()
            n += 1
            loss.backward()
            optimizer.step()
        
        results[float(lr)] = total_loss / n

    return results

# Step 9 - random_search
import torch
import numpy as np

def random_search(loaders, n_trials=4, epochs=2, seed=42):
    # TODO: seeded random configurations of (hidden1, hidden2, lr); fit each; return trials and the best.
    rng = np.random.default_rng(seed)
    hiddens1 = [100, 200, 300]
    hiddens2 = [50, 100]
    lrs = [0.01, 0.05, 0.1]
    results = {
        "trials": [],
        "best": {},
    }
    best = -1

    for trial in range(n_trials):
        torch.manual_seed(seed)
        hidden1 = int(rng.choice(hiddens1))
        hidden2 = int(rng.choice(hiddens2))
        lr = float(rng.choice(lrs))
        model = MLP(
          hidden1=hidden1,
          hidden2=hidden2,
        )

        history = fit(model, loaders, epochs=epochs, lr=lr, seed=seed)
        curr = {
            "hidden1": hidden1, 
            "hidden2": hidden2, 
            "lr": lr, 
            "val_acc": history["val_acc"][history["best_epoch"]],
        }
        results["trials"].append(curr)

        if best < curr["val_acc"]:
            best = curr["val_acc"]
            results["best"] = curr

    return results

# Step 10 - test_accuracy
import torch.nn as nn

def test_accuracy(model, loaders):
    # TODO: accuracy on loaders['test'] via evaluate.
    _, acc = evaluate(model, loaders['test'], nn.CrossEntropyLoss())
    return acc

# Step 11 - save_model
import torch

def save_model(model, path):
    # TODO: torch.save({'state_dict': ..., 'config': {'hidden1', 'hidden2', 'n_classes'}}, path)
    ckpt = {
        "state_dict": model.state_dict(),
        "config": {
            "hidden1": model.fc1.out_features, 
            "hidden2": model.fc2.out_features, 
            "n_classes": model.out.out_features,
        }
    }
    torch.save(ckpt, path)

def load_model(path):
    # TODO: rebuild MLP from the config, load the state dict, eval(), return it.
    ckpt = torch.load(path, weights_only=True)
    model = MLP(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

# Step 12 - predict_classes
import torch
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def predict_classes(model, images):
    # TODO: uint8 (n, 28, 28) -> float 0-1 -> standardize -> eval/no_grad -> class names.
    tensor = torch.tensor(images) / 255.0
    tensor_standard = (tensor - 0.2860) / 0.3530
    
    model.eval()
    with torch.no_grad():
        logits = model(tensor_standard)
    
    classes = torch.argmax(logits, dim=1)
    return [CLASS_NAMES[i] for i in classes]

