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

# Step 3 - make_loaders (not yet solved)
# TODO: implement

# Step 4 - MLP (not yet solved)
# TODO: implement

# Step 5 - train_one_epoch (not yet solved)
# TODO: implement

# Step 6 - evaluate (not yet solved)
# TODO: implement

# Step 7 - fit (not yet solved)
# TODO: implement

# Step 8 - lr_range_test (not yet solved)
# TODO: implement

# Step 9 - random_search (not yet solved)
# TODO: implement

# Step 10 - test_accuracy (not yet solved)
# TODO: implement

# Step 11 - save_model (not yet solved)
# TODO: implement

# Step 12 - predict_classes (not yet solved)
# TODO: implement

