import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from synthetic_data import generate_sequence
from model import MarketPredictorLSTM

def main():
    print("Generating synthetic dataset (10,000 samples)...")
    num_samples = 10000
    seq_len = 80
    
    dataset_x = []
    dataset_y = []
    
    for i in range(num_samples):
        # Enforce exactly 50/50 split
        is_breakout = (i % 2 == 0)
        price, label = generate_sequence(is_breakout, seq_len)
        dataset_x.append(price)
        dataset_y.append(label)
        
    X = np.array(dataset_x)
    y = np.array(dataset_y)
    
    # Reshape for LSTM: (Batch, Sequence Length, Features) -> (10000, 80, 1)
    X = X.reshape(num_samples, seq_len, 1)
    
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    print(f"Dataset generated. X shape: {X_tensor.shape}, y shape: {y_tensor.shape}")
    
    # Initialize the model with input_size=1 since we only have raw price in the synthetic data
    model = MarketPredictorLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=3)
    
    # Unweighted loss as per Checkpoint 2
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 15
    print("Starting training loop...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")
        
    save_path = "synthetic_aggressive_weights.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Model weights saved to {save_path}")

if __name__ == "__main__":
    main()
