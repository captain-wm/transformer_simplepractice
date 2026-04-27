import torch
from pathlib import Path

from Attention import AttentionModel
from data import PAD_IDX, get_dataloader, itos, make_decoder_input

device = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model.pth'

train_dataloader = get_dataloader(BASE_DIR / 'data' / 'train.txt')

def train():
    model = AttentionModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    for epoch in range(20):
        loss_sum = 0
        dataset_len = len(train_dataloader.dataset)

        for x, y in train_dataloader:
            x = x.to(device)
            y = y.to(device)
            decoder_input = make_decoder_input(y)
            hat_y = model(x, decoder_input)

            n, Tx, _ = hat_y.shape
            hat_y = torch.reshape(hat_y, (n*Tx, -1))
            label_y = torch.reshape(y, (n*Tx,))
            loss = criterion(hat_y, label_y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)     # ?
            optimizer.step()

            loss_sum += loss.item() * n

        print('epoch: {}, loss: {}'.format(epoch, loss_sum / dataset_len))
    torch.save(model.state_dict(), MODEL_PATH)



if __name__ == '__main__':
     train()





