import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset


def generate_sample_data(n_samples=100):
    """Generate synthetic data for visualization"""
    X = torch.linspace(-3, 3, n_samples).reshape(-1, 1)
    # Create a non-linear pattern with some noise
    y = X.pow(3) + 0.5 * X.pow(2) - 2 * X + torch.randn_like(X) * 1.5
    return X, y


def plot_data_and_predictions(X, y, model=None):
    """Plot the data and model predictions if a model is provided"""
    plt.figure(figsize=(10, 6))

    # Convert tensors to numpy for plotting
    X_np = X.detach().numpy().flatten()
    y_np = y.detach().numpy().flatten()

    # Plot the original data
    plt.scatter(X_np, y_np, color='blue', alpha=0.5, label='Data points')

    # If a model is provided, plot its predictions
    if model is not None:
        with torch.no_grad():
            # Sort X for smooth line plotting
            X_sorted, indices = torch.sort(X, dim=0)
            y_pred = model(X_sorted)

            # Convert to numpy for plotting
            X_sorted_np = X_sorted.detach().numpy().flatten()
            y_pred_np = y_pred.detach().numpy().flatten()

            plt.plot(X_sorted_np, y_pred_np, color='red',
                     linewidth=2, label='Model prediction')

    plt.title('Data Visualization with PyTorch and Matplotlib')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def train_simple_model(X, y, epochs=100):
    """Train a simple neural network model"""
    # Create a simple model
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 1)
    )

    # Loss function and optimizer
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Create DataLoader
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Training loop
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, batch_y in dataloader:
            # Forward pass
            y_pred = model(batch_X)
            loss = criterion(y_pred, batch_y)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    # Plot the loss curve
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()

    return model


def main():
    """Main function to demonstrate matplotlib with PyTorch"""
    print("Generating sample data...")
    X, y = generate_sample_data(200)

    # Plot the original data
    print("\nPlotting original data...")
    plot_data_and_predictions(X, y)

    # Train a model
    print("\nTraining a simple neural network...")
    model = train_simple_model(X, y, epochs=100)

    # Plot data with model predictions
    print("\nPlotting data with model predictions...")
    plot_data_and_predictions(X, y, model)


if __name__ == "__main__":
    main()
