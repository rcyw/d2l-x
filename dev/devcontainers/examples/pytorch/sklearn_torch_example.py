import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns


class SimpleNN(torch.nn.Module):
    """A simple neural network for classification"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleNN, self).__init__()
        self.layer1 = torch.nn.Linear(input_dim, hidden_dim)
        self.layer2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = torch.nn.Linear(hidden_dim, output_dim)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x


def prepare_data(dataset_type='classification'):
    """Prepare dataset using scikit-learn"""
    if dataset_type == 'classification':
        # Generate a random n-class classification problem
        X, y = make_classification(
            n_samples=1000,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            n_classes=3,
            random_state=42
        )
    else:
        # Generate a moons dataset
        X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    return (X_train, y_train, X_test, y_test,
            X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)


def train_model(model, X_train, y_train, epochs=100, batch_size=32):
    """Train the PyTorch model"""
    # Loss function and optimizer
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Convert data to dataset and dataloader
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True)

    # Training loop
    losses = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in dataloader:
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    return losses


def evaluate_model(model, X_test, y_test):
    """Evaluate the model using scikit-learn metrics"""
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted = torch.max(outputs, 1)

    # Convert tensors to numpy arrays
    y_true = y_test.numpy()
    y_pred = predicted.numpy()

    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.show()

    return accuracy


def visualize_decision_boundary(model, X, y):
    """Visualize the decision boundary of the model"""
    # Set min and max values for the grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    # Create a mesh grid
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))

    # Flatten the grid points
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Convert to tensor
    grid_tensor = torch.FloatTensor(grid)

    # Get predictions
    model.eval()
    with torch.no_grad():
        outputs = model(grid_tensor)
        _, predicted = torch.max(outputs, 1)

    # Reshape the predictions back to the grid shape
    Z = predicted.numpy().reshape(xx.shape)

    # Plot the decision boundary
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')

    # Plot the original data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, s=40,
                          edgecolor='k', cmap='viridis')
    plt.colorbar(scatter)

    plt.title('Decision Boundary')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()


def main():
    """Main function to demonstrate scikit-learn with PyTorch"""
    print("Preparing data using scikit-learn...")
    data = prepare_data(dataset_type='classification')
    (X_train, y_train, X_test, y_test, X_train_tensor, y_train_tensor,
     X_test_tensor, y_test_tensor) = data

    # Get the number of features and classes
    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))

    print("\nDataset information:")
    print(f"Number of training samples: {X_train.shape[0]}")
    print(f"Number of testing samples: {X_test.shape[0]}")
    print(f"Number of features: {n_features}")
    print(f"Number of classes: {n_classes}")

    # Create and train the model
    print("\nCreating and training the model...")
    model = SimpleNN(input_dim=n_features, hidden_dim=32, output_dim=n_classes)
    losses = train_model(model, X_train_tensor, y_train_tensor, epochs=100)

    # Plot the training loss
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()

    # Evaluate the model
    print("\nEvaluating the model...")
    evaluate_model(model, X_test_tensor, y_test_tensor)

    # Visualize the decision boundary
    print("\nVisualizing the decision boundary...")
    # Combine train and test data for visualization
    X_combined = np.vstack((X_train, X_test))
    y_combined = np.hstack((y_train, y_test))
    visualize_decision_boundary(model, X_combined, y_combined)

    print("\nExample completed successfully!")


if __name__ == "__main__":
    main()
