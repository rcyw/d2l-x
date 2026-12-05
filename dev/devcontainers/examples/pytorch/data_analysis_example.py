import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def generate_synthetic_data(n_samples=1000):
    """Generate a synthetic dataset for demonstration"""
    # Create a pandas DataFrame with synthetic data
    np.random.seed(42)

    # Generate features
    age = np.random.normal(35, 10, n_samples).astype(int)
    age = np.clip(age, 18, 65)  # Clip to reasonable age range

    income = 20000 + 1000 * age + np.random.normal(0, 10000, n_samples)
    income = np.clip(income, 0, 200000)  # Clip to non-negative values

    experience = age - 18 + np.random.normal(0, 2, n_samples)
    experience = np.clip(experience, 0, 45)  # Clip to non-negative values

    education_years = np.random.normal(16, 3, n_samples).astype(int)
    # Clip to reasonable range
    education_years = np.clip(education_years, 8, 25)

    # Create some categorical features
    gender = np.random.choice(['Male', 'Female'], n_samples)
    department = np.random.choice(
        ['Sales', 'Engineering', 'Marketing', 'HR', 'Finance'], n_samples)

    # Create a target variable (e.g., job satisfaction) with some relationship to features
    satisfaction_base = 50 + 0.0001 * income + \
        0.5 * experience - 0.2 * (age - 40)**2
    satisfaction_base += np.where(department == 'Engineering', 5, 0)
    satisfaction_base += np.where(department == 'HR', -5, 0)
    satisfaction = satisfaction_base + np.random.normal(0, 10, n_samples)
    satisfaction = np.clip(satisfaction, 0, 100)  # Clip to 0-100 range

    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Income': income,
        'Experience': experience,
        'Education': education_years,
        'Gender': gender,
        'Department': department,
        'Satisfaction': satisfaction
    })

    return df


def explore_data(df):
    """Perform exploratory data analysis on the DataFrame"""
    print("Dataset shape:", df.shape)
    print("\nDataset info:")
    print(df.info())

    print("\nSummary statistics:")
    print(df.describe())

    print("\nCategorical columns distribution:")
    for col in df.select_dtypes(include=['object']).columns:
        print(f"\n{col} distribution:")
        print(df[col].value_counts())

    # Visualize distributions of numerical features
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(df.select_dtypes(include=['int64', 'float64']).columns):
        plt.subplot(2, 3, i+1)
        sns.histplot(df[col], kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.show()

    # Correlation matrix
    plt.figure(figsize=(10, 8))
    corr_matrix = df.select_dtypes(include=['int64', 'float64']).corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix')
    plt.show()

    # Boxplots for categorical variables
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    sns.boxplot(x='Gender', y='Satisfaction', data=df)
    plt.title('Satisfaction by Gender')

    plt.subplot(1, 2, 2)
    sns.boxplot(x='Department', y='Satisfaction', data=df)
    plt.title('Satisfaction by Department')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Scatter plots
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    sns.scatterplot(x='Age', y='Satisfaction', hue='Department', data=df)
    plt.title('Satisfaction vs Age by Department')

    plt.subplot(1, 2, 2)
    sns.scatterplot(x='Income', y='Satisfaction', hue='Gender', data=df)
    plt.title('Satisfaction vs Income by Gender')
    plt.tight_layout()
    plt.show()


class SatisfactionPredictor(torch.nn.Module):
    """PyTorch model to predict job satisfaction"""

    def __init__(self, input_dim):
        super(SatisfactionPredictor, self).__init__()
        self.layer1 = torch.nn.Linear(input_dim, 64)
        self.layer2 = torch.nn.Linear(64, 32)
        self.layer3 = torch.nn.Linear(32, 1)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x


def prepare_data_for_model(df):
    """Prepare the data for modeling"""
    # Create dummy variables for categorical features
    df_encoded = pd.get_dummies(
        df, columns=['Gender', 'Department'], drop_first=True)

    # Split features and target
    X = df_encoded.drop('Satisfaction', axis=1)
    y = df_encoded['Satisfaction']

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1)

    return (X_train, X_test, y_train, y_test,
            X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor,
            X.columns)


def train_satisfaction_model(model, X_train, y_train, epochs=200):
    """Train the PyTorch model"""
    # Loss function and optimizer
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    losses = []
    for epoch in range(epochs):
        # Forward pass
        y_pred = model(X_train)
        loss = criterion(y_pred, y_train)

        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # Plot the loss curve
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()

    return model


def evaluate_satisfaction_model(model, X_test, y_test):
    """Evaluate the model performance"""
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test)

    # Convert to numpy for evaluation
    y_true = y_test.numpy()
    y_pred = y_pred.numpy()

    # Calculate metrics
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")

    # Plot predictions vs actual
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([0, 100], [0, 100], 'r--')  # Perfect prediction line
    plt.xlabel('Actual Satisfaction')
    plt.ylabel('Predicted Satisfaction')
    plt.title('Actual vs Predicted Satisfaction')
    plt.grid(True, alpha=0.3)
    plt.show()

    return mse, rmse, mae


def analyze_feature_importance(model, feature_names):
    """Analyze feature importance based on model weights"""
    # Get the weights from the first layer
    weights = model.layer1.weight.data.abs().mean(dim=0).numpy()

    # Create a DataFrame with feature names and importance
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': weights
    })

    # Sort by importance
    importance_df = importance_df.sort_values('Importance', ascending=False)

    # Plot feature importance
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Importance', y='Feature', data=importance_df)
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.show()

    return importance_df


def main():
    """Main function to demonstrate pandas with PyTorch"""
    print("Generating synthetic employee data...")
    df = generate_synthetic_data(1000)

    print("\nExploring the data...")
    explore_data(df)

    print("\nPreparing data for modeling...")
    data = prepare_data_for_model(df)
    X_train, X_test, y_train, y_test, X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, feature_names = data

    print("\nTraining a PyTorch model to predict job satisfaction...")
    model = SatisfactionPredictor(input_dim=X_train_tensor.shape[1])
    model = train_satisfaction_model(
        model, X_train_tensor, y_train_tensor, epochs=200)

    print("\nEvaluating the model...")
    evaluate_satisfaction_model(model, X_test_tensor, y_test_tensor)

    print("\nAnalyzing feature importance...")
    analyze_feature_importance(model, feature_names)

    print("\nExample completed successfully!")


if __name__ == "__main__":
    main()
