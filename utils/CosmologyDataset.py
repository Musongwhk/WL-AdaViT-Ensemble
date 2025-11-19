from torch.utils.data import Dataset
import numpy as np
import torch

class CosmologyDataset(Dataset):
    """
    Custom PyTorch Dataset
    """
    def __init__(self, data, labels=None,
                 transform=None,
                 label_transform=None,
                 f_traditional=None):
        self.data = data
        self.labels = labels
        self.transform = transform
        self.label_transform = label_transform
        self.f_traditional = f_traditional

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx].astype(np.float32)  # Convert from float16 to float32
        if self.transform:
            image = self.transform(image)
        f_traditional = None
        if self.f_traditional is not None:
            f_traditional = self.f_traditional[idx].astype(np.float32)
        if self.labels is not None:
            label = self.labels[idx].astype(np.float32)
            label = torch.from_numpy(label)
            if self.label_transform:
                label = self.label_transform(label)
            return image, label, f_traditional
        else:
            return image, f_traditional


class CosmologyDataset_wo_Kappa(Dataset):
    """
    Custom PyTorch Dataset
    """

    def __init__(self, labels=None,
                 transform=None,
                 label_transform=None,
                 f_traditional=None):
        self.labels = labels
        self.transform = transform
        self.label_transform = label_transform
        self.f_traditional = f_traditional # 附加的“传统特征（非图像）”

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        f_traditional = None
        if self.f_traditional is not None:
            f_traditional = self.f_traditional[idx].astype(np.float32)
        if self.labels is not None:
            label = self.labels[idx].astype(np.float32)
            label = torch.from_numpy(label)
            if self.label_transform:
                label = self.label_transform(label)
            return label, f_traditional
        else:
            return f_traditional