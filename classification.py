import os
import urllib.request
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 0. Auto-Download Dataset (FIX FOR THE ERROR)
# ==========================================
os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
if not os.path.exists("data/titanic.csv"):
    urllib.request.urlretrieve(url, "data/titanic.csv")
    print("✅ Dataset downloaded successfully into 'data' folder!")

# ==========================================
# 1. Dataset Definition
# ==========================================
class TitanicDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==========================================
# 2. Model Architecture
# ==========================================
class TitanicNN(nn.Module):
    def __init__(self, input_size):
        super(TitanicNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1) # Raw logits output
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# 3. Preprocessing & Visualization Logic
# ==========================================
# ==========================================
# 3. Preprocessing & Visualization Logic
# ==========================================
def load_and_preprocess_titanic(filepath, output_dir):
    print(f"--- Loading Titanic Dataset from {filepath} ---")
    df = pd.read_csv(filepath)

    # 🟢 NEW FIX: Sabhi column names ko small letters (lowercase) mein convert kar do
    df.columns = df.columns.str.lower()

    # Handle missing values
    df['age'] = df['age'].fillna(df['age'].mean())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

    # Visualizations
    sns.countplot(x='survived', data=df)
    plt.title("Survival Count")
    plt.savefig(os.path.join(output_dir, "survival_count.png"))
    plt.close()

    # Drop non-numeric/unnecessary columns
    cols_to_drop = ['name', 'ticket', 'cabin', 'boat', 'body', 'home.dest', 'passengerid']
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    df.drop(existing_drops, axis=1, inplace=True)

    # Convert categorical to numerical
    df = pd.get_dummies(df, drop_first=True)

    # Split features and target
    X = df.drop('survived', axis=1).values.astype(np.float32)
    y = df['survived'].values.astype(np.float32)

    # Split and Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X.shape[1]

# ==========================================
# 4. Training Function
# ==========================================
def train_model(model, dataloader, criterion, optimizer, num_epochs=50):
    print("\n--- Starting Training ---")
    model.train()
    history = {'loss': [], 'accuracy': []}

    for epoch in range(num_epochs):
        batch_losses = []
        correct = 0
        total = 0
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            batch_losses.append(loss.item())
            
            # Accuracy calculation
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

        avg_loss = sum(batch_losses) / len(batch_losses)
        avg_acc = correct / total
        history['loss'].append(avg_loss)
        history['accuracy'].append(avg_acc)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}")

    return history

# ==========================================
# 5. Evaluation Function
# ==========================================
def evaluate_model(model, X_test, y_test, output_dir):
    print("\n--- Evaluation Results ---")
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32)
        logits = model(X_tensor)
        probs = torch.sigmoid(logits)
        y_pred = (probs > 0.5).float().numpy()

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Final Test Accuracy: {accuracy*100:.2f}%")
    
    # Save Report
    report = classification_report(y_test, y_pred)
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    # Confusion Matrix Visualization
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Titanic Survival Confusion Matrix")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

# ==========================================
# 6. Main Flow
# ==========================================
def main():
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    data_path = "data/titanic.csv" 
    
    # 1. Preprocess
    X_train, X_test, y_train, y_test, input_size = load_and_preprocess_titanic(data_path, output_dir)

    # 2. DataLoaders
    train_dataset = TitanicDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # 3. Model Setup
    model = TitanicNN(input_size)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. Training
    history = train_model(model, train_loader, criterion, optimizer, num_epochs=50)

    # 5. Evaluation
    evaluate_model(model, X_test, y_test, output_dir)

    # 6. Final Plots
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Loss')
    plt.title('Training Loss')
    plt.subplot(1, 2, 2)
    plt.plot(history['accuracy'], label='Accuracy', color='orange')
    plt.title('Training Accuracy')
    plt.savefig(os.path.join(output_dir, "training_history.png"))
    plt.close()
    
    # Save Model Weights
    torch.save(model.state_dict(), os.path.join(output_dir, "titanic_model.pth"))
    print(f"\n✅ Task complete. All output artifacts (graphs, text, models) saved in '{output_dir}' folder.")

if __name__ == "__main__":
    main()