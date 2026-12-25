from torch import nn


class LeNet5Modern(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # C1: 1x28x28 -> 6x28x28 (padding=2 giữ nguyên kích thước)
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            # S2: 6x28x28 -> 6x14x14
            nn.MaxPool2d(kernel_size=2, stride=2),
            # C3: 6x14x14 -> 16x10x10 (kernel 5x5, không padding)
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            # S4: 16x10x10 -> 16x5x5
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # C5: 16*5*5 = 400 -> 120
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            # F6: 120 -> 84
            nn.Linear(120, 84),
            nn.ReLU(),
            # Output: 84 -> 10
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
