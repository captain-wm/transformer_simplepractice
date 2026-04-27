from pathlib import Path

import torch

from Attention import AttentionModel
from data import get_dataloader, itos, stoi

#device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
device = 'cpu'
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model.pth'

test_dataloader = get_dataloader(BASE_DIR / 'data' / 'test.txt')


def test():
    model = AttentionModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    accuracy = 0
    dataset_len = len(test_dataloader.dataset)

    for x, y in test_dataloader:
        x = x.to(device)
        y = y.to(device)

        with torch.no_grad():
            prediction = model(x)

        score = (torch.sum(prediction == y, -1) == 10).float()
        accuracy += torch.sum(score).item()

    print(f'Accuracy: {accuracy/dataset_len}')

def test2():
    from generate_data import generate_date

    model = AttentionModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    for _ in range(20):
        x, y = generate_date()
        origin_x = x
        x = stoi(x).unsqueeze(0).to(device)
        hat_y = model(x)        # [1, 10]
        hat_y = hat_y.squeeze(0)
        hat_y = itos(hat_y)

        print(f'input: {origin_x}, formatted: {y}, predict: {hat_y}')

if __name__ == '__main__':
    test2()
