import numpy as np
import matplotlib.pyplot as plt

def generate_sequence(is_breakout, seq_len=80):
    # 1. Base Price & Unified Noise Generation
    base_price = np.full(seq_len, 100.0)
    noise = np.random.normal(loc=0.0, scale=0.3, size=seq_len)
    price = base_price + noise
    
    # 2. Realistic Breakout with Friction
    if is_breakout:
        # 3. The "Liquidity Grab" Fake-out
        price[58] -= 1.5
        price[59] -= 2.0
        
        # Breakout Curve Injection
        curve = np.zeros(seq_len)
        x = np.linspace(0, 5, 20)
        curve[-20:] = x ** 1.5 
        price += curve
        label = 2
    else:
        label = 1
        
    return price, label

def main():
    # 3. Dataset Assembly
    num_samples = 1000
    dataset_x = []
    dataset_y = []
    
    for _ in range(num_samples):
        is_breakout = np.random.rand() > 0.5
        price, label = generate_sequence(is_breakout)
        dataset_x.append(price)
        dataset_y.append(label)
        
    dataset_x = np.array(dataset_x)
    dataset_y = np.array(dataset_y)
    
    print(f"Generated {num_samples} sequences. X shape: {dataset_x.shape}, y shape: {dataset_y.shape}")
    
    # 4. Visualization
    breakout_idx = np.where(dataset_y == 2)[0][0]
    flat_idx = np.where(dataset_y == 1)[0][0]
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(dataset_x[flat_idx], color='gray', linewidth=2)
    plt.title("Synthetic Flat Noise (Label 1: HOLD)")
    plt.xlabel("Minute Bar")
    plt.ylabel("Price")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(dataset_x[breakout_idx], color='green', linewidth=2)
    plt.title("Synthetic Momentum Breakout (Label 2: BUY)")
    plt.xlabel("Minute Bar")
    plt.ylabel("Price")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    # Save the artifact inside the current conversation brain directory
    plt.savefig("/Users/arnavjoshi/.gemini/antigravity-ide/brain/80ee80e0-daee-465c-9d17-b518fbbf1746/synthetic_breakout.png", dpi=150)
    print("Saved plot to synthetic_breakout.png")

if __name__ == "__main__":
    main()
