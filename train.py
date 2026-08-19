import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model import MarketPredictorLSTM
from data_pipeline import fetch_historical_data, preprocess_data
import os

def train_model():
    print("Fetching data...")
    df = fetch_historical_data()
    
    print("Preprocessing data...")
    X, y = preprocess_data(df)
    
    # Convert to PyTorch tensors
    # Split into train and val (80/20)
    split_idx = int(len(X) * 0.8)
    X_train_t = torch.FloatTensor(X[:split_idx])
    y_train_t = torch.LongTensor(y[:split_idx])
    
    X_val_t = torch.FloatTensor(X[split_idx:])
    y_val_t = torch.LongTensor(y[split_idx:])
    
    train_data = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    
    val_data = TensorDataset(X_val_t, y_val_t)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    
    # Model Setup
    model = MarketPredictorLSTM(input_size=5, output_size=3)
    
    # Apply class weights to heavily penalize missing trades (Zero-Risk Bias)
    # Class 0: Sell (2.0), Class 1: Hold (0.2), Class 2: Buy (2.0)
    class_weights = torch.FloatTensor([2.0, 0.2, 2.0])
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    log_content = "# Training Log\n\n| Epoch | Training Loss | Validation Loss |\n|-------|---------------|-----------------|\n"
    
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        log_content += f"| {epoch+1} | {train_loss:.6f} | {val_loss:.6f} |\n"
        
    torch.save(model.state_dict(), "lstm_model.pth")
    print("Model saved to lstm_model.pth")
    
    # Save log artifact
    with open("training_log_content.txt", "w") as f:
        f.write(log_content)

if __name__ == "__main__":
    train_model()
