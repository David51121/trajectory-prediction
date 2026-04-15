
import torch
from torch.utils.data import Dataset

class TrajDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        to_t = lambda x: torch.tensor(x, dtype=torch.float32)
        return {k: to_t(v) for k,v in self.data[idx].items()}
