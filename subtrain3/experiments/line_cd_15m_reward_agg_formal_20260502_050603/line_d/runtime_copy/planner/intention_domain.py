import numpy as np

def get_intention_direction(history, window=5):
    if history is None or len(history) < 2:
        return None
    hist = np.asarray(history, dtype=np.float32)
    # Use only the latest window to reduce direction lag during turns.
    u_window = min(int(max(window, 2)), int(len(hist)))
    hist = hist[-u_window:]
    # Eq.(4) sum over consecutive diffs telescopes to (last - first).
    u = hist[-1] - hist[0]
    norm = float(np.linalg.norm(u))
    if norm < 1e-5:
        return None
    return (u / norm).astype(np.float32)

def get_intention_domain(history, h, r):
    if len(history) < 2:
        return None

    hist = np.asarray(history, dtype=np.float32)
    # Keep apex from latest point; direction is computed on latest 5-point window.
    hist = hist[-min(5, int(len(hist))):]
    p = hist[-1]
    u = get_intention_direction(hist, window=5)
    if u is None:
        return None
    v = np.array([-u[1], u[0]])

    return {"apex": p, "u": u, "v": v, "h": float(h), "r": float(r)}
