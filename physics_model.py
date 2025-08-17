import torch as th
import torch.nn as nn

class PhysicsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=3, out_channels=2, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


def train(model, dataloader, epochs=5, lr=1e-3):
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = th.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")

def main():
    # Instantiate the model
    model = PhysicsNet()

    # Create a dummy input tensor with shape (batch_size, features)
    dummy_input = th.randn(1, 3, 100)  # batch size 1, 3 features, 100 time steps

    # Perform a forward pass
    output = model(dummy_input)

    # Print the shape of the output tensor
    print("Output shape:", output.shape)
 
if __name__ == "__main__":
    main()
