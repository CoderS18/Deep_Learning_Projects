# ============================================================
#  CNN (Convolutional Neural Network) with PyTorch
#  Dataset : MNIST (handwritten digits 0-9)
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ─────────────────────────────────────────
# 1.  DEVICE  (use GPU if available)
# ─────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ─────────────────────────────────────────
# 2.  HYPER-PARAMETERS
# ─────────────────────────────────────────
BATCH_SIZE  = 64
EPOCHS      = 5
LEARNING_RATE = 0.001


# ─────────────────────────────────────────
# 3.  DATA  (download + transform)
# ─────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),                # PIL image → Tensor [0,1]
    transforms.Normalize((0.5,), (0.5,)) # normalize to [-1, 1]
])

train_data = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples : {len(train_data)}")
print(f"Test samples     : {len(test_data)}")


# ─────────────────────────────────────────
# 4.  MODEL  (CNN architecture)
# ─────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        # --- Convolutional layers ---
        # Each Conv layer learns visual features (edges, shapes, patterns)
        self.conv_layers = nn.Sequential(
            # Block 1 : 1 channel in → 32 filters out
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),                    # activation (non-linearity)
            nn.MaxPool2d(kernel_size=2),  # 28×28 → 14×14

            # Block 2 : 32 channels in → 64 filters out
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 14×14 → 7×7
        )

        # --- Fully-connected layers ---
        # Flatten then classify
        self.fc_layers = nn.Sequential(
            nn.Flatten(),              # 64 × 7 × 7 = 3136
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),          # randomly drop 25% neurons → reduces overfitting
            nn.Linear(128, 10),        # 10 output classes (digits 0-9)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x  # raw logits (CrossEntropyLoss applies softmax internally)


model = CNN().to(device)
print(f"\nModel Architecture:\n{model}")


# ─────────────────────────────────────────
# 5.  LOSS & OPTIMIZER
# ─────────────────────────────────────────
criterion = nn.CrossEntropyLoss()          # good default for classification
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ─────────────────────────────────────────
# 6.  TRAINING LOOP
# ─────────────────────────────────────────
def train(epoch):
    model.train()
    total_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()        # clear old gradients
        outputs = model(images)      # forward pass
        loss = criterion(outputs, labels)
        loss.backward()              # backpropagation
        optimizer.step()             # update weights

        total_loss += loss.item()

        if (batch_idx + 1) % 200 == 0:
            print(f"  Epoch [{epoch}/{EPOCHS}]  "
                  f"Step [{batch_idx+1}/{len(train_loader)}]  "
                  f"Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"  → Avg Training Loss: {avg_loss:.4f}")


# ─────────────────────────────────────────
# 7.  EVALUATION
# ─────────────────────────────────────────
def evaluate():
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():  # no gradient needed during evaluation
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)  # pick class with highest score
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"  → Test Accuracy: {accuracy:.2f}%\n")
    return accuracy


# ─────────────────────────────────────────
# 8.  RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n===== Starting Training =====\n")
    for epoch in range(1, EPOCHS + 1):
        print(f"\n[Epoch {epoch}]")
        train(epoch)
        evaluate()

    # Save the trained model
    torch.save(model.state_dict(), "cnn_mnist.pth")
    print("Model saved to cnn_mnist.pth")