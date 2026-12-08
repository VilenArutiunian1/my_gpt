import torch
from torch import nn

class Trainer:
    def __init__(self, model, train_dataloader, val_dataloader, optim, loss_fn, device, scheduler):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optim = optim
        self.loss_fn = loss_fn
        self.device = device
        self.scheduler = scheduler


    def train_epoch(self):
        self.model.train()

        total_loss = 0.0

        for x, y in self.train_dataloader:
            self.optim.zero_grad()

            x = x.to(self.device)
            y = y.to(self.device)

            predicted_y = self.model(x)

            predicted_y = predicted_y.reshape(-1, predicted_y.shape[-1])
            y = y.reshape(-1)

            loss = self.loss_fn(predicted_y, y)
            total_loss += loss.item()

            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optim.step()
            self.scheduler.step()

        return total_loss / len(self.train_dataloader)


    def train(self, num_epochs):
        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()

            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )

            self.save_checkpoint("checkpoint.pt", epoch + 1)


    def save_checkpoint(self, path, epoch):
        checkpoint = {
            "model": self.model.state_dict(),
            "optim": self.optim.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch
        }

        torch.save(checkpoint, path)


    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model"])
        self.optim.load_state_dict(checkpoint["optim"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])

        return checkpoint["epoch"]


    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        for x, y in self.val_dataloader:
            x = x.to(self.device)
            y = y.to(self.device)

            predicted_y = self.model(x)

            predicted_y = predicted_y.reshape(-1, predicted_y.shape[-1])
            y = y.reshape(-1)

            loss = self.loss_fn(predicted_y, y)

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

        return total_loss / total_tokens
            