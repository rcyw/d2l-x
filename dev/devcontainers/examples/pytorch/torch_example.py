import torch
import torch.nn as nn
import torch.optim as optim


def main():
    """
    Simple PyTorch example demonstrating a basic neural network
    """
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    # Create a simple model
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 1)
    )

    print("\nModel architecture:")
    print(model)

    # Create random input and target
    x = torch.randn(100, 10)
    y = torch.randn(100, 1)

    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # Train for a few iterations
    print("\nTraining for 5 iterations:")
    for epoch in range(5):
        # Forward pass
        y_pred = model(x)
        loss = criterion(y_pred, y)

        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/5, Loss: {loss.item():.4f}")

    print("\nPyTorch is working correctly!")


if __name__ == "__main__":
    main()
