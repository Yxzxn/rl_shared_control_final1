import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_all(log_path):
    if not os.path.exists(log_path):
        print(f"⚠️ Log file {log_path} not found.")
        return
        
    df = pd.read_csv(log_path)
    
    # 修复处：使用 .values 将 Pandas Series 转换为 Numpy Array，避免 Matplotlib 兼容性报错
    steps = df["step"].values
    reward = df["avg_reward"].values
    med = df["MED"].values
    r_task = df["r_task"].values
    angle = df["angle"].values

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0,0].plot(steps, reward, color='blue')
    axes[0,0].set_title("Total Reward")
    axes[0,0].grid(True)
    
    axes[0,1].plot(steps, med, color='red')
    axes[0,1].set_title("MED (Prediction Error)")
    axes[0,1].grid(True)
    
    axes[1,0].plot(steps, r_task, color='green')
    axes[1,0].set_title("Task Reward")
    axes[1,0].grid(True)
    
    axes[1,1].plot(steps, angle, color='purple')
    axes[1,1].set_title("Intention Angle (deg)")
    axes[1,1].grid(True)
    
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/training_curves.png")
    plt.close() # 及时关闭窗口释放内存

def plot_heatmap(trigger_file):
    if not os.path.exists(trigger_file):
        print(f"⚠️ Trigger points file {trigger_file} not found.")
        return
        
    points = np.load(trigger_file)
    if len(points) == 0: 
        print("⚠️ No trigger points recorded.")
        return
    
    plt.figure(figsize=(6,5))
    # 绘制热力图
    plt.hist2d(points[:,0], points[:,1], bins=40, cmap="plasma")
    plt.colorbar(label="Replanning Frequency")
    plt.title("Replanning Trigger Spatial Distribution (Fig. 4)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.savefig("results/heatmap.png")
    plt.close()