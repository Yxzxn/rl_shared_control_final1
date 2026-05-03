from metrics.visualization import plot_all, plot_heatmap
import pandas as pd
import os

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    plot_all("logs/train_log.csv")
    plot_heatmap("logs/trigger_points.npy")
    
    df = pd.read_csv("logs/train_log.csv")
    print("\n===== TABLE I (Approximated) =====")
    print(f"MED: {df['MED'].mean():.4f}")
    print(f"Angle (2*phi): {df['angle'].mean():.2f} degrees")