import torch
import torch.nn as nn
import torch.optim as optim 
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "mps"

class Network(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),
            nn.Flatten(),

            nn.Linear(4096, 512),

            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 10)
        )

    def forward(self, x):
        return self.net(x)
        
def get_loaders(batch_size):
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    train_data = datasets.CIFAR10("data", train=True, download=True, transform=train_transform)
    test_data = datasets.CIFAR10("data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, len(train_data), len(test_data)

def train_epoch(model, loader, criterion, optimizer, n_samples):
    model.train()
    total_loss, correct = 0.0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
    return total_loss / n_samples, correct / n_samples
    
def evaluate(model, loader, n_samples):
    model.eval()
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()

    return correct / n_samples
    
def train(epochs, eta, batch_size, path):
    train_loader, test_loader, n_train, n_test = get_loaders(batch_size)

    model = Network().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = eta)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Device: {device}")
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,}\n")

    for epoch in range(1, epochs + 1):
        loss, acc = train_epoch(model, train_loader, criterion, optimizer, n_train)
        scheduler.step()

        print(
            f"Epoch: {epoch:02d} | "
            f"loss: {loss:.4f} | "
            f"train acc: {acc * 100:.2f}%"
        )

    test_acc = evaluate(model, test_loader, n_test)
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")