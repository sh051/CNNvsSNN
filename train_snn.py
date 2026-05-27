import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.snn import SimpleSNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

model = SimpleSNN().to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()

    total_correct = 0
    total = 0

    for images, labels in tqdm(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        spike_recording = model(images)

        outputs = spike_recording.sum(dim=0)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        _, predicted = outputs.max(1)

        total_correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    acc = 100 * total_correct / total

    print(f"Epoch {epoch+1}: Accuracy = {acc:.2f}%")

torch.save(model.state_dict(), "snn_model.pth")
print("SNN model saved!")