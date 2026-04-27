import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from generate_data import load_date_data

PAD_IDX = 0
BOS_IDX = 1


def stoi(str):
    return torch.LongTensor([ord(char) for char in str])

def itos(arr):
    values = arr.tolist() if isinstance(arr, torch.Tensor) else list(arr)
    return ''.join([chr(x) for x in values if x > BOS_IDX])

def make_decoder_input(target: torch.Tensor) -> torch.Tensor:
    bos = torch.full((target.size(0), 1), BOS_IDX, dtype=target.dtype, device=target.device)
    return torch.cat([bos, target[:, :-1]], dim=1)

class DateDataset(Dataset):
    def __init__(self, lines):
        self.lines = lines

    def __getitem__(self, index):
        line = self.lines[index]
        return stoi(line[0].strip()), stoi(line[1].strip())

    def __len__(self):
        return len(self.lines)

def get_dataloader(filename):
    def collate_fn(batch):
        x, y = zip(*batch)      # 拆解为src， tgt
        x_pad = pad_sequence(x, batch_first=True, padding_value=PAD_IDX)
        y_pad = pad_sequence(y, batch_first=True, padding_value=PAD_IDX)
        return x_pad, y_pad

    lines = load_date_data(filename)
    dataset = DateDataset(lines)
    return DataLoader(dataset, 32, collate_fn=collate_fn)
