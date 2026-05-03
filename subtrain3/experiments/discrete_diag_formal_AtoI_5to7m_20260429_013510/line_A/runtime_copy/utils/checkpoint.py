import os
import glob
import torch


def _model_is_finite(net):
    for p in net.parameters():
        if not torch.isfinite(p).all():
            return False
    return True


def save_model(net, step, optimizer=None, dir_path="checkpoints"):
    """保存模型权重和优化器状态"""
    os.makedirs(dir_path, exist_ok=True)
    state = {'net': net.state_dict()}
    if optimizer is not None:
        state['optimizer'] = optimizer.state_dict()
        
    save_path = os.path.join(dir_path, f"model_step_{step}.pth")
    torch.save(state, save_path)
    print(f"✅ Model saved to {save_path}")

def load_latest_model(net, optimizer=None, dir_path="checkpoints", max_step=None):
    """自动寻找最新的权重文件并加载，返回起始step"""
    if not os.path.exists(dir_path):
        return 0
        
    checkpoints = glob.glob(os.path.join(dir_path, "model_step_*.pth"))
    if not checkpoints:
        return 0
        
    map_location = "cuda" if torch.cuda.is_available() else "cpu"
    filtered = []
    for ck in checkpoints:
        step_str = ck.split('_step_')[-1].split('.pth')[0]
        try:
            step = int(step_str)
        except Exception:
            print(f"⚠️ Skip checkpoint with unexpected name: {ck}")
            continue
        if (max_step is None) or (step <= int(max_step)):
            filtered.append(ck)
    if not filtered:
        print(f"⚠️ No checkpoint <= max_step={max_step}. Training from scratch.")
        return 0

    sorted_ckpts = sorted(
        filtered,
        key=lambda x: int(x.split('_step_')[-1].split('.pth')[0]),
        reverse=True,
    )
    for ckpt_path in sorted_ckpts:
        step = int(ckpt_path.split('_step_')[-1].split('.pth')[0])
        print(f"🔄 Trying checkpoint: {ckpt_path} (Step: {step})")
        try:
            checkpoint = torch.load(ckpt_path, map_location=map_location)
        except Exception as e:
            print(f"⚠️ Failed to read checkpoint, skip: {ckpt_path} | err={e}")
            continue

        try:
            if "net" in checkpoint:
                net.load_state_dict(checkpoint["net"])
            else:
                net.load_state_dict(checkpoint)
        except Exception as e:
            print(f"⚠️ Incompatible model state, skip: {ckpt_path} | err={e}")
            continue

        if not _model_is_finite(net):
            print(f"⚠️ Checkpoint has non-finite params, skip: {ckpt_path}")
            continue

        if optimizer is not None and "optimizer" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
            except Exception as e:
                print(
                    f"⚠️ Optimizer state incompatible, continue with fresh optimizer: "
                    f"{ckpt_path} | err={e}"
                )

        print(f"✅ Resumed from valid checkpoint: {ckpt_path}")
        return step

    print("⚠️ No valid finite checkpoint found. Training from scratch.")
    return 0
