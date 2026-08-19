import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model import MarketPredictorLSTM
from data_pipeline_price import fetch_historical_data, preprocess_data
import os

def train_model():
    print("Fetching data for absolute price model...")
    df = fetch_historical_data()
    
    print("Preprocessing data...")
    X, y = preprocess_data(df, scaler_path="scaler_price.pkl")
    
    split_idx = int(len(X) * 0.8)
    X_train_t = torch.FloatTensor(X[:split_idx])
    y_train_t = torch.FloatTensor(y[:split_idx]).unsqueeze(1)
    
    X_val_t = torch.FloatTensor(X[split_idx:])
    y_val_t = torch.FloatTensor(y[split_idx:]).unsqueeze(1)
    
    train_data = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    
    val_data = TensorDataset(X_val_t, y_val_t)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    
    model = MarketPredictorLSTM(input_size=4)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    
    print("Starting training absolute price model...")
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
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
    torch.save(model.state_dict(), "lstm_model_price.pth")
    print("Model saved to lstm_model_price.pth")
    
if __name__ == "__main__":
    train_model()
