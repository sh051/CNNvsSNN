import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.snn import SimpleSNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(test_dataset, batch_size=8, shuffle=True)

model = SimpleSNN().to(device)

model.load_state_dict(torch.load("snn_model.pth"))

model.eval()

images, labels = next(iter(test_loader))

images = images.to(device)

with torch.no_grad():

    spike_recording = model(images)

    outputs = spike_recording.sum(dim=0)

    _, preds = outputs.max(1)

fig, axes = plt.subplots(1, 8, figsize=(15, 3))

for i in range(8):

    axes[i].imshow(images[i].cpu().squeeze(), cmap="gray")

    axes[i].set_title(f"P:{preds[i].item()}")

    axes[i].axis("off")

plt.tight_layout()

plt.savefig("snn_predictions.png")

plt.show()