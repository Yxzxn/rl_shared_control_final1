#!/usr/bin/env python3
"""
在不改训练代码的前提下，生成论文/答辩示意图（300 dpi）。

输出:
  subtrain3/figures/thesis/
    - network_architecture.png
    - flatten_state_space.png
    - map_coordinate_rotation.png
"""

from __future__ import annotations

import sys
import base64
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import re
import os
import shutil
import subprocess
import argparse
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import cv2
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import yaml
from matplotlib.colors import to_rgb
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

PALETTE = {
    # Global style (scientific, high-contrast, print friendly)
    "bg_top": "#EAF1F8",
    "bg_mid": "#F3F7FB",
    "bg_bottom": "#F7F9FC",
    "text_main": "#0F172A",
    "text_muted": "#334155",
    "stroke": "#1F2937",
    "panel_bg": "#FFFFFF",
    # Map and highlight
    "map_occ": "#364152",
    "map_free": "#F5F7FA",
    "mask_gray": "#8A97A6",
    "highlight_fill": "#FFF3D8",
    "highlight_edge": "#D97706",
    # Trajectories / status
    "hist": "#1F77B4",
    "path": "#D55E00",
    "human": "#0072B2",
    "robot": "#009E73",
    "goal": "#111827",
    # Vector-state blocks
    "seg_goal": "#D6E4FF",
    "seg_hist": "#BFD7FF",
    "seg_path": "#BDECCF",
    "seg_prev": "#FFE5A3",
    # Network blocks
    "cnn_face": "#DDEBFA",
    "cnn_edge": "#2F5C84",
    "mlp_policy": "#E6F4EA",
    "mlp_value": "#ECF7EE",
    "head": "#F8ECFA",
}

FS_MAIN_TITLE = 22
FS_SECTION = FS_MAIN_TITLE
FS_LABEL = FS_MAIN_TITLE
FS_TICK = FS_MAIN_TITLE
FS_DATA = FS_MAIN_TITLE

VECTOR_SEGMENTS = [
    ("goal_local\n2维", 2, PALETTE["seg_goal"]),
    ("γ_h\n20×2=40维", 40, PALETTE["seg_hist"]),
    ("τ_r\n100×2=200维", 200, PALETTE["seg_path"]),
    ("prev_action\n1维", 1, PALETTE["seg_prev"]),
]

CONCAT_VIS_MIN = 10.0
CONCAT_VIS_MAX = 44.0
CONCAT_VIS_GAMMA = 0.65

PREFERRED_YAW_BINS_DEG = (
    (15.0, 30.0),
    (60.0, 75.0),
    (105.0, 120.0),
    (150.0, 165.0),
    (195.0, 210.0),
    (240.0, 255.0),
    (285.0, 300.0),
    (330.0, 345.0),
)

_EXPORT_VSDX = False
_VSDX_WARN_PRINTED = False
_EXPORT_VSDX_HYBRID_EDITABLE = False
_VSDX_HYBRID_WARN_PRINTED = False
_EXPORT_WIN_VSDX_RAW = True


def _hex_from_rgba(rgba: Tuple[float, float, float, float]) -> str:
    r = int(np.clip(round(float(rgba[0]) * 255.0), 0, 255))
    g = int(np.clip(round(float(rgba[1]) * 255.0), 0, 255))
    b = int(np.clip(round(float(rgba[2]) * 255.0), 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def _color_payload(color_obj, alpha: Optional[float] = None) -> Dict[str, object]:
    try:
        rgba = mcolors.to_rgba(color_obj, alpha=alpha)
    except Exception:
        rgba = (0.0, 0.0, 0.0, 1.0 if alpha is None else float(alpha))
    return {
        "hex": _hex_from_rgba(rgba),
        "alpha": float(np.clip(rgba[3], 0.0, 1.0)),
        "rgba": [float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])],
    }


def _export_raw_matplotlib_data(fig: plt.Figure, out_png: Path, dpi: int) -> Tuple[Optional[Path], Optional[Path], str]:
    """
    Export raw plotting primitives directly from matplotlib Figure (not from SVG).
    Output:
      - <stem>.raw.json
      - <stem>.raw.npz
    """
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception as e:
        return None, None, f"draw renderer失败: {type(e).__name__}: {e}"

    try:
        tight_in = fig.get_tightbbox(renderer)
        pad_in = float(plt.rcParams.get("savefig.pad_inches", 0.1))
        tight_in = tight_in.padded(pad_in)
        tight_px = tight_in.transformed(fig.dpi_scale_trans)
    except Exception as e:
        return None, None, f"tight bbox失败: {type(e).__name__}: {e}"

    out_w = max(1, int(round(float(tight_px.width))))
    out_h = max(1, int(round(float(tight_px.height))))
    raw_dir = out_png.parent / "win_raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    json_path = raw_dir / f"{out_png.stem}.raw.json"
    npz_path = raw_dir / f"{out_png.stem}.raw.npz"

    arrays: Dict[str, np.ndarray] = {}

    def _arr_key(prefix: str, arr: np.ndarray) -> str:
        idx = len(arrays)
        key = f"{prefix}_{idx:04d}"
        arrays[key] = np.asarray(arr)
        return key

    def _to_out_xy(pts_disp: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_disp, dtype=np.float64).reshape(-1, 2)
        out = np.empty_like(pts, dtype=np.float64)
        out[:, 0] = pts[:, 0] - float(tight_px.x0)
        out[:, 1] = float(tight_px.height) - (pts[:, 1] - float(tight_px.y0))
        return out

    try:
        canvas_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    except Exception:
        canvas_rgba = None

    payload: Dict[str, object] = {
        "schema": "thesis_raw_plot_v1",
        "figure_name": out_png.stem,
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "png_path": str(out_png.resolve()),
        "export": {
            "dpi": int(dpi),
            "bbox_inches": "tight",
            "pad_inches": float(plt.rcParams.get("savefig.pad_inches", 0.1)),
        },
        "canvas": {
            "tight_bbox_px": {
                "x0": float(tight_px.x0),
                "y0": float(tight_px.y0),
                "x1": float(tight_px.x1),
                "y1": float(tight_px.y1),
                "width": float(tight_px.width),
                "height": float(tight_px.height),
            },
            "output_size_px": {"width": int(out_w), "height": int(out_h)},
            "figure_size_in": [float(fig.get_figwidth()), float(fig.get_figheight())],
            "figure_dpi": float(fig.dpi),
        },
        "axes": [],
        "axis_pngs": [],
        "figure_pngs": [],
        "primitives": {
            "texts": [],
            "lines": [],
            "polygons": [],
            "rects": [],
            "circles": [],
            "images": [],
        },
    }

    axes_all: List[plt.Axes] = []
    for ax0 in fig.axes:
        if ax0 not in axes_all:
            axes_all.append(ax0)
        for ch in list(getattr(ax0, "child_axes", []) or []):
            if ch not in axes_all:
                axes_all.append(ch)

    for ax_idx, ax in enumerate(axes_all):
        has_image = len(ax.images) > 0
        has_lines = len(ax.lines) > 0
        has_scatter = any(isinstance(c, PathCollection) for c in ax.collections)
        has_data = bool(has_image or has_lines or has_scatter)
        has_ticks = bool((len(ax.get_xticks()) > 0) and (len(ax.get_yticks()) > 0))
        has_labels = bool(str(ax.get_xlabel()).strip() or str(ax.get_ylabel()).strip())
        is_coord_panel = bool(ax.axison and has_data and (has_ticks or has_labels))

        try:
            abb = ax.get_window_extent(renderer)
            abb_pts = np.asarray([[abb.x0, abb.y0], [abb.x1, abb.y1]], dtype=np.float64)
            abb_out = _to_out_xy(abb_pts)
            bbox_out = {
                "x0": float(np.min(abb_out[:, 0])),
                "x1": float(np.max(abb_out[:, 0])),
                "y0": float(np.min(abb_out[:, 1])),
                "y1": float(np.max(abb_out[:, 1])),
            }
            payload["axes"].append(
                {
                    "ax_index": int(ax_idx),
                    "title": str(ax.get_title()),
                    "xlim": [float(ax.get_xlim()[0]), float(ax.get_xlim()[1])],
                    "ylim": [float(ax.get_ylim()[0]), float(ax.get_ylim()[1])],
                    "bbox_out_px": bbox_out,
                    "is_coord_panel": is_coord_panel,
                }
            )

            if canvas_rgba is not None:
                ch, cw = canvas_rgba.shape[:2]
                xi0 = max(0, min(cw, int(np.floor(float(abb.x0)))))
                xi1 = max(0, min(cw, int(np.ceil(float(abb.x1)))))
                yi0 = max(0, min(ch, int(np.floor(float(abb.y0)))))
                yi1 = max(0, min(ch, int(np.ceil(float(abb.y1)))))
                r0 = max(0, min(ch, ch - yi1))
                r1 = max(0, min(ch, ch - yi0))
                if (xi1 > xi0 + 1) and (r1 > r0 + 1):
                    crop = np.ascontiguousarray(canvas_rgba[r0:r1, xi0:xi1, :])
                    panel_name = f"{out_png.stem}.ax{ax_idx:02d}.png"
                    panel_path = raw_dir / panel_name
                    try:
                        cv2.imwrite(str(panel_path), cv2.cvtColor(crop, cv2.COLOR_RGBA2BGRA))
                        payload["axis_pngs"].append(
                            {
                                "ax_index": int(ax_idx),
                                "title": str(ax.get_title()),
                                "file": panel_name,
                                "abs_path": str(panel_path.resolve()),
                                "bbox_out_px": bbox_out,
                                "is_coord_panel": is_coord_panel,
                            }
                        )
                    except Exception:
                        pass
        except Exception:
            payload["axes"].append({"ax_index": int(ax_idx), "title": str(ax.get_title())})

        for im_idx, im in enumerate(ax.images):
            if not im.get_visible():
                continue
            try:
                arr = np.asarray(im.get_array())
                arr_key = _arr_key("image", arr)
                extent = im.get_extent()
                c0 = ax.transData.transform([float(extent[0]), float(extent[2])])
                c1 = ax.transData.transform([float(extent[1]), float(extent[3])])
                box_out = _to_out_xy(np.asarray([c0, c1], dtype=np.float64))
                x0 = float(np.min(box_out[:, 0]))
                x1 = float(np.max(box_out[:, 0]))
                y0 = float(np.min(box_out[:, 1]))
                y1 = float(np.max(box_out[:, 1]))
                payload["primitives"]["images"].append(
                    {
                        "ax_index": int(ax_idx),
                        "image_index": int(im_idx),
                        "array_key": arr_key,
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "origin": str(im.origin),
                        "extent_data": [float(extent[0]), float(extent[1]), float(extent[2]), float(extent[3])],
                        "bbox_out_px": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
                        "alpha": float(im.get_alpha() if im.get_alpha() is not None else 1.0),
                    }
                )
            except Exception:
                continue

        for ln_idx, ln in enumerate(ax.lines):
            if (not ln.get_visible()) or (len(ln.get_xdata(orig=False)) == 0):
                continue
            try:
                x = np.asarray(ln.get_xdata(orig=False), dtype=np.float64).reshape(-1)
                y = np.asarray(ln.get_ydata(orig=False), dtype=np.float64).reshape(-1)
                n = min(len(x), len(y))
                if n <= 0:
                    continue
                pts_data = np.stack([x[:n], y[:n]], axis=1)
                mask = np.isfinite(pts_data).all(axis=1)
                pts_data = pts_data[mask]
                if len(pts_data) <= 0:
                    continue
                pts_disp = ln.get_transform().transform(pts_data)
                pts_out = _to_out_xy(pts_disp)
                key = _arr_key("line_pts", pts_out.astype(np.float32))
                payload["primitives"]["lines"].append(
                    {
                        "ax_index": int(ax_idx),
                        "line_index": int(ln_idx),
                        "points_key": key,
                        "num_points": int(len(pts_out)),
                        "color": _color_payload(ln.get_color(), alpha=ln.get_alpha()),
                        "linewidth_pt": float(ln.get_linewidth()),
                        "linestyle": str(ln.get_linestyle()),
                        "marker": str(ln.get_marker()),
                        "zorder": float(ln.get_zorder()),
                    }
                )
            except Exception:
                continue

        for p_idx, pch in enumerate(ax.patches):
            if not pch.get_visible():
                continue
            try:
                path = pch.get_path()
                if path is None:
                    continue
                verts = path.vertices
                if verts is None or len(verts) < 2:
                    continue
                pts_disp = pch.get_transform().transform(np.asarray(verts, dtype=np.float64))
                pts_out = _to_out_xy(pts_disp)
                key = _arr_key("patch_pts", pts_out.astype(np.float32))
                entry = {
                    "ax_index": int(ax_idx),
                    "patch_index": int(p_idx),
                    "class": pch.__class__.__name__,
                    "points_key": key,
                    "num_points": int(len(pts_out)),
                    "edgecolor": _color_payload(pch.get_edgecolor()),
                    "facecolor": _color_payload(pch.get_facecolor()),
                    "linewidth_pt": float(pch.get_linewidth()),
                    "linestyle": str(pch.get_linestyle()),
                    "fill": bool(pch.get_fill()),
                    "zorder": float(pch.get_zorder()),
                }
                if isinstance(pch, Rectangle):
                    payload["primitives"]["rects"].append(entry)
                else:
                    payload["primitives"]["polygons"].append(entry)
            except Exception:
                continue

        for c_idx, col in enumerate(ax.collections):
            if (not col.get_visible()) or (not isinstance(col, PathCollection)):
                continue
            try:
                offs = np.asarray(col.get_offsets(), dtype=np.float64)
                if offs.ndim != 2 or offs.shape[0] <= 0:
                    continue
                pts_disp = col.get_offset_transform().transform(offs)
                pts_out = _to_out_xy(pts_disp)
                key = _arr_key("scatter_pts", pts_out.astype(np.float32))
                sizes = np.asarray(col.get_sizes(), dtype=np.float64).reshape(-1)
                size_key = _arr_key("scatter_sizes", sizes.astype(np.float32))
                fc = np.asarray(col.get_facecolors())
                ec = np.asarray(col.get_edgecolors())
                fc_payload = _color_payload(tuple(fc[0]) if fc.size >= 4 else "#000000")
                ec_payload = _color_payload(tuple(ec[0]) if ec.size >= 4 else "#000000")
                payload["primitives"]["circles"].append(
                    {
                        "ax_index": int(ax_idx),
                        "collection_index": int(c_idx),
                        "points_key": key,
                        "sizes_key": size_key,
                        "num_points": int(len(pts_out)),
                        "facecolor": fc_payload,
                        "edgecolor": ec_payload,
                        "linewidth_pt": float(np.mean(col.get_linewidths())) if len(col.get_linewidths()) > 0 else 0.0,
                        "zorder": float(col.get_zorder()),
                    }
                )
            except Exception:
                continue

    # Figure-level overlays (e.g., legend symbols) exported as PNG panels for Visio placement.
    if canvas_rgba is not None:
        try:
            ch, cw = canvas_rgba.shape[:2]
            for lg_idx, lg in enumerate(list(getattr(fig, "legends", []) or [])):
                try:
                    if not lg.get_visible():
                        continue
                    bb = lg.get_window_extent(renderer=renderer)
                    xi0 = max(0, min(cw, int(np.floor(float(bb.x0)))))
                    xi1 = max(0, min(cw, int(np.ceil(float(bb.x1)))))
                    yi0 = max(0, min(ch, int(np.floor(float(bb.y0)))))
                    yi1 = max(0, min(ch, int(np.ceil(float(bb.y1)))))
                    r0 = max(0, min(ch, ch - yi1))
                    r1 = max(0, min(ch, ch - yi0))
                    if (xi1 <= xi0 + 1) or (r1 <= r0 + 1):
                        continue

                    crop = np.ascontiguousarray(canvas_rgba[r0:r1, xi0:xi1, :]).copy()
                    # Keep legend frame + handle symbols rasterized, but punch out text area alpha
                    # so legend labels can be rebuilt as editable text boxes in Visio.
                    for t in list(getattr(lg, "get_texts", lambda: [])() or []):
                        try:
                            if (not t.get_visible()) or (len(str(t.get_text()).strip()) <= 0):
                                continue
                            tb = t.get_window_extent(renderer=renderer)
                            lx0 = int(np.floor(float(tb.x0) - float(xi0)))
                            lx1 = int(np.ceil(float(tb.x1) - float(xi0)))
                            ly0 = int(np.floor(float(yi1) - float(tb.y1)))
                            ly1 = int(np.ceil(float(yi1) - float(tb.y0)))
                            lx0 = max(0, min(crop.shape[1], lx0))
                            lx1 = max(0, min(crop.shape[1], lx1))
                            ly0 = max(0, min(crop.shape[0], ly0))
                            ly1 = max(0, min(crop.shape[0], ly1))
                            if (lx1 > lx0 + 1) and (ly1 > ly0 + 1):
                                crop[ly0:ly1, lx0:lx1, 3] = 0
                        except Exception:
                            continue

                    panel_name = f"{out_png.stem}.legend_icons{lg_idx:02d}.png"
                    panel_path = raw_dir / panel_name
                    cv2.imwrite(str(panel_path), cv2.cvtColor(crop, cv2.COLOR_RGBA2BGRA))
                    bb_out = _to_out_xy(np.asarray([[bb.x0, bb.y0], [bb.x1, bb.y1]], dtype=np.float64))
                    payload["figure_pngs"].append(
                        {
                            "kind": "figure_legend_icons",
                            "legend_index": int(lg_idx),
                            "file": panel_name,
                            "abs_path": str(panel_path.resolve()),
                            "bbox_out_px": {
                                "x0": float(np.min(bb_out[:, 0])),
                                "x1": float(np.max(bb_out[:, 0])),
                                "y0": float(np.min(bb_out[:, 1])),
                                "y1": float(np.max(bb_out[:, 1])),
                            },
                        }
                    )
                except Exception:
                    continue
        except Exception:
            pass

    for t_idx, txt in enumerate(fig.findobj(match=lambda a: hasattr(a, "get_text") and hasattr(a, "get_position"))):
        try:
            if not txt.get_visible():
                continue
            s = str(txt.get_text())
            if len(s.strip()) <= 0:
                continue
            ax_obj = getattr(txt, "axes", None)
            ax_index = -1
            if ax_obj is not None:
                try:
                    ax_index = int(axes_all.index(ax_obj))
                except Exception:
                    ax_index = -1
            pos = np.asarray(txt.get_transform().transform(txt.get_position()), dtype=np.float64).reshape(2)
            pos_out = _to_out_xy(pos.reshape(1, 2))[0]
            bb = txt.get_window_extent(renderer=renderer)
            bb_out = _to_out_xy(np.asarray([[bb.x0, bb.y0], [bb.x1, bb.y1]], dtype=np.float64))
            x0 = float(np.min(bb_out[:, 0]))
            x1 = float(np.max(bb_out[:, 0]))
            y0 = float(np.min(bb_out[:, 1]))
            y1 = float(np.max(bb_out[:, 1]))
            payload["primitives"]["texts"].append(
                {
                    "text_index": int(t_idx),
                    "ax_index": int(ax_index),
                    "text": s,
                    "position_out_px": {"x": float(pos_out[0]), "y": float(pos_out[1])},
                    "bbox_out_px": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
                    "fontsize_pt": float(txt.get_fontsize()),
                    "color": _color_payload(txt.get_color()),
                    "ha": str(txt.get_ha()),
                    "va": str(txt.get_va()),
                    "rotation_deg": float(txt.get_rotation()),
                    "zorder": float(txt.get_zorder()),
                }
            )
        except Exception:
            continue

    try:
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(npz_path, **arrays)
        return json_path, npz_path, (
            f"raw导出成功 texts={len(payload['primitives']['texts'])}, "
            f"lines={len(payload['primitives']['lines'])}, "
            f"patches={len(payload['primitives']['polygons']) + len(payload['primitives']['rects'])}, "
            f"scatters={len(payload['primitives']['circles'])}, images={len(payload['primitives']['images'])}"
        )
    except Exception as e:
        return None, None, f"写出raw失败: {type(e).__name__}: {e}"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _output_dir() -> Path:
    out = _project_root() / "subtrain3" / "figures" / "thesis"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _setup_zh_font() -> None:
    root = _project_root()
    local_font = root / "subtrain3" / "assets" / "fonts" / "NotoSansCJK-Regular.ttc"
    if local_font.exists():
        fm.fontManager.addfont(str(local_font))
        font_name = fm.FontProperties(fname=str(local_font)).get_name()
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "WenQuanYi Zen Hei",
            "SimHei",
            "Microsoft YaHei",
            "DejaVu Sans",
        ]
    plt.rcParams["axes.unicode_minus"] = False
    # 关键：让 SVG 保留可编辑文本（而不是把字形转成 path）
    plt.rcParams["svg.fonttype"] = "none"
    # 让文本保持为文本对象，便于在 AI/Inkscape/Office 中选中与编辑
    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.size"] = FS_LABEL
    plt.rcParams["axes.titlesize"] = FS_SECTION
    plt.rcParams["axes.labelsize"] = FS_LABEL
    plt.rcParams["xtick.labelsize"] = FS_TICK
    plt.rcParams["ytick.labelsize"] = FS_TICK


def _has_ab_structure() -> bool:
    root = _project_root()
    candidates = [
        root / "subtrain3" / "scripts" / "template_network_ab.py",
        root / "subtrain3" / "model" / "network_ab.py",
        root / "subtrain3" / "model" / "network.py",
    ]
    for p in candidates:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "split_actor_encoders" in txt or "policy_encoder_d" in txt:
            return True
    return False


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _conv_out_hw(hw: int, kernel: int = 5, stride: int = 2, padding: int = 2) -> int:
    return int(np.floor((int(hw) + 2 * int(padding) - int(kernel)) / int(stride) + 1))


def _adaptive_axis_limits(vals: np.ndarray, pad_frac: float = 0.15, min_span: float = 1.0) -> Tuple[float, float]:
    v = np.asarray(vals, dtype=np.float32).reshape(-1)
    if v.size <= 0:
        return (-min_span, min_span)
    lo = float(np.min(v))
    hi = float(np.max(v))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return (-min_span, min_span)
    span = max(float(hi - lo), float(min_span))
    pad = max(0.05 * span, float(span * pad_frac))
    c = 0.5 * (lo + hi)
    h = 0.5 * span + pad
    return (c - h, c + h)


def _adaptive_limits_2d(points_xy: np.ndarray, pad_frac: float = 0.15, min_span: float = 1.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.size == 0:
        return (-min_span, min_span), (-min_span, min_span)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    return (
        _adaptive_axis_limits(pts[:, 0], pad_frac=pad_frac, min_span=min_span),
        _adaptive_axis_limits(pts[:, 1], pad_frac=pad_frac, min_span=min_span),
    )


def _adaptive_point_size(n_pts: int, span_x: float, span_y: float, s_min: float = 3.0, s_max: float = 14.0) -> float:
    n = max(1, int(n_pts))
    sx = max(1e-6, float(span_x))
    sy = max(1e-6, float(span_y))
    area = sx * sy
    base = 90.0 / np.sqrt(float(n))
    density = float(n) / area
    density_factor = 1.0 / np.sqrt(1.0 + density / 8.0)
    s = base * density_factor
    return float(np.clip(s, s_min, s_max))


def _compress_segment_dims_for_display(
    segments: Iterable[Tuple[str, float, str]],
    min_w: float = CONCAT_VIS_MIN,
    max_w: float = CONCAT_VIS_MAX,
    gamma: float = CONCAT_VIS_GAMMA,
) -> List[Tuple[str, float, str]]:
    parts = list(segments)
    if len(parts) == 0:
        return []
    dims = np.asarray([max(1.0, float(p[1])) for p in parts], dtype=np.float64)
    logs = np.log10(dims + 1.0)
    lo = float(np.min(logs))
    hi = float(np.max(logs))
    if hi - lo < 1e-9:
        ws = np.full_like(logs, 0.5)
    else:
        ws = (logs - lo) / (hi - lo)
    ws = np.power(np.clip(ws, 0.0, 1.0), float(gamma))
    vis = float(min_w) + (float(max_w) - float(min_w)) * ws
    return [(parts[i][0], float(vis[i]), parts[i][2]) for i in range(len(parts))]


def _concat_segments_for_display(scene: Dict[str, np.ndarray]) -> List[Tuple[str, float, str]]:
    hist_l = np.asarray(scene.get("hist_local", np.zeros((20, 2), dtype=np.float32)))
    path_l = np.asarray(scene.get("path_local", np.zeros((100, 2), dtype=np.float32)))
    h_h = int(hist_l.shape[0]) if hist_l.ndim == 2 else 20
    h_r = int(path_l.shape[0]) if path_l.ndim == 2 else 100
    raw = [
        ("CNN输出", 32 * 13 * 13, "#CFE8FF"),
        ("goal", 2, PALETTE["seg_goal"]),
        ("γ_h", max(1, h_h * 2), PALETTE["seg_hist"]),
        ("τ_r", max(1, h_r * 2), PALETTE["seg_path"]),
        ("prev", 1, PALETTE["seg_prev"]),
    ]
    return _compress_segment_dims_for_display(raw)


def _format_binary_array_preview(name: str, arr: np.ndarray, max_rows: int = 9, max_cols: int = 18) -> str:
    a = np.asarray(arr, dtype=np.uint8)
    if a.ndim != 2:
        return f"{name} = <ndim={a.ndim}, expected 2D>"
    rows = int(a.shape[0])
    cols = int(a.shape[1])

    row_ids: List[int] = list(range(min(4, rows)))
    tail_rows = list(range(max(0, rows - 3), rows))
    for rid in tail_rows:
        if rid not in row_ids:
            row_ids.append(rid)
    row_ids = row_ids[:max_rows]

    head_cols = list(range(min(6, cols)))
    tail_cols = list(range(max(0, cols - 6), cols))
    col_ids: List[int] = []
    for cid in head_cols + tail_cols:
        if cid not in col_ids:
            col_ids.append(cid)
    if len(col_ids) > max_cols:
        col_ids = col_ids[: max_cols // 2] + col_ids[-(max_cols // 2) :]

    lines = [f"{name} shape={a.shape}"]
    lines.append("[")
    for ridx, r in enumerate(row_ids):
        vals = [str(int(a[r, c])) for c in col_ids]
        if cols > len(col_ids):
            vals.insert(len(head_cols), "...")
        row_text = "  [" + ", ".join(vals) + "]"
        if (rows > len(row_ids)) and (ridx == min(3, len(row_ids) - 1)):
            lines.append(row_text + ",")
            lines.append("  ...")
            continue
        if ridx < len(row_ids) - 1:
            row_text += ","
        lines.append(row_text)
    lines.append("]")
    return "\n".join(lines)


def _format_points_preview(name: str, pts: np.ndarray, max_rows: int = 12) -> str:
    p = np.asarray(pts, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 2:
        return f"{name} = <shape={p.shape}, expected (N,2)>"
    n = int(p.shape[0])
    idx: List[int] = list(range(min(5, n)))
    tail = list(range(max(0, n - 4), n))
    for t in tail:
        if t not in idx:
            idx.append(t)
    idx = idx[:max_rows]

    lines = [f"{name} shape={p.shape}", "["]
    for i, rid in enumerate(idx):
        x, y = float(p[rid, 0]), float(p[rid, 1])
        token = f"  [{x:.3f}, {y:.3f}]"
        if (n > len(idx)) and (i == min(4, len(idx) - 1)):
            lines.append(token + ",")
            lines.append("  ...")
            continue
        if i < len(idx) - 1:
            token += ","
        lines.append(token)
    lines.append("]")
    return "\n".join(lines)


def _vector_segments_from_scene(scene: Dict[str, np.ndarray]) -> Iterable[Tuple[str, int, str]]:
    hist_local = np.asarray(scene.get("hist_local", np.zeros((20, 2), dtype=np.float32)))
    path_local = np.asarray(scene.get("path_local", np.zeros((100, 2), dtype=np.float32)))
    h_h = int(hist_local.shape[0]) if hist_local.ndim == 2 else 20
    h_r = int(path_local.shape[0]) if path_local.ndim == 2 else 100
    return [
        ("goal_local\n2维", 2, PALETTE["seg_goal"]),
        (f"γ_h\n{h_h}×2={h_h*2}维", h_h * 2, PALETTE["seg_hist"]),
        (f"τ_r\n{h_r}×2={h_r*2}维", h_r * 2, PALETTE["seg_path"]),
        ("prev_action\n1维", 1, PALETTE["seg_prev"]),
    ]


def _find_latest_checkpoint(sub_root: Path, checkpoint_dir: str, max_step: Optional[int]) -> Path:
    ckpt_dir = (sub_root / checkpoint_dir).resolve()
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"checkpoint目录不存在: {ckpt_dir}")
    cands = sorted(ckpt_dir.glob("model_step_*.pth"))
    parsed = []
    for p in cands:
        try:
            step = int(p.name.split("_step_")[-1].split(".pth")[0])
        except Exception:
            continue
        if (max_step is None) or (step <= int(max_step)):
            parsed.append((step, p))
    if len(parsed) == 0:
        raise FileNotFoundError(f"未找到可用checkpoint (max_step={max_step}) 于 {ckpt_dir}")
    parsed.sort(key=lambda x: x[0], reverse=True)
    return parsed[0][1]


def _load_policy_for_rollout(config: dict, checkpoint: Path) -> Tuple[torch.nn.Module, torch.device, int]:
    train_cfg = config.get("train", {})
    env_cfg = config["env"]
    root = _project_root()
    sub_root = root / "subtrain3"
    if str(sub_root) not in sys.path:
        sys.path.insert(0, str(sub_root))
    from model.network import SharedControlNet  # pylint: disable=import-error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = SharedControlNet(
        history_len=env_cfg["H_h"],
        plan_len=env_cfg["H_r"],
        ppo_param_init=bool(train_cfg.get("ppo_param_init", True)),
        actor_head_scale=float(train_cfg.get("actor_head_scale", 0.01)),
        critic_head_scale=float(train_cfg.get("critic_head_scale", 1.0)),
        init_logstd=float(train_cfg.get("init_logstd", -1.0)),
        logstd_min=float(train_cfg.get("logstd_min", -3.0)),
        logstd_max=float(train_cfg.get("logstd_max", 0.2)),
        activation_fn=str(train_cfg.get("activation_fn", "relu")),
        activation_negative_slope=float(train_cfg.get("activation_negative_slope", 0.01)),
    ).to(device)
    state = torch.load(str(checkpoint), map_location=device)
    if isinstance(state, dict) and ("net" in state):
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    try:
        step = int(checkpoint.name.split("_step_")[-1].split(".pth")[0])
    except Exception:
        step = -1
    return net, device, step


def _policy_action_from_state(
    net: torch.nn.Module,
    state_map: np.ndarray,
    state_vec: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> Tuple[int, float, float]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        if deterministic:
            a_d = int(torch.argmax(logits, dim=-1).item())
            a_c = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        else:
            dist_d = torch.distributions.Categorical(logits=logits)
            dist_c = torch.distributions.Normal(mu_raw, std)
            a_d = int(dist_d.sample().item())
            z = dist_c.sample()
            a_c = (low + span * torch.sigmoid(z)).squeeze(0)
    a_c = a_c.detach().cpu().numpy().astype(np.float32)
    h = float(np.clip(float(a_c[0]), 0.5, 5.0))
    r = float(np.clip(float(a_c[1]), 0.1, 3.5))
    return a_d, h, r


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = PALETTE["panel_bg"],
    ec: str = PALETTE["stroke"],
    ls: str = "-",
    lw: float = 1.2,
    fontsize: int = FS_MAIN_TITLE,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        fc=fc,
        ec=ec,
        ls=ls,
        lw=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=PALETTE["text_main"],
    )


def _arrow(ax, p0: Tuple[float, float], p1: Tuple[float, float], lw: float = 1.2) -> None:
    arr = FancyArrowPatch(p0, p1, arrowstyle="->", mutation_scale=12, lw=lw, color=PALETTE["stroke"])
    ax.add_patch(arr)


def _draw_cnn_block(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    label: str,
    face: str = PALETTE["cnn_face"],
    edge: str = PALETTE["cnn_edge"],
    fontsize: int = FS_MAIN_TITLE,
) -> None:
    front = Rectangle((x, y), w, h, fc=face, ec=edge, lw=1.2)
    side = Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        fc=face,
        ec=edge,
        lw=1.0,
    )
    top = Polygon(
        [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        closed=True,
        fc=face,
        ec=edge,
        lw=1.0,
    )
    ax.add_patch(front)
    ax.add_patch(side)
    ax.add_patch(top)
    ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=fontsize, color=PALETTE["text_main"])


def _draw_gradient_band(
    ax,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    c0: str,
    c1: str,
    zorder: int = 0,
) -> None:
    n = 320
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    rgb0 = np.asarray(to_rgb(c0), dtype=np.float32)
    rgb1 = np.asarray(to_rgb(c1), dtype=np.float32)
    grad = rgb0[None, None, :] * (1.0 - t[:, :, None]) + rgb1[None, None, :] * t[:, :, None]
    grad = np.repeat(grad, 2, axis=1)
    ax.imshow(
        grad,
        origin="lower",
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        interpolation="bilinear",
        zorder=zorder,
        aspect="auto",
    )


def _save_fig_png_svg(fig: plt.Figure, out_png: Path, dpi: int = 300) -> Tuple[Path, Path]:
    global _VSDX_WARN_PRINTED, _VSDX_HYBRID_WARN_PRINTED
    out_svg = out_png.with_suffix(".svg")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    if _EXPORT_WIN_VSDX_RAW:
        raw_json, raw_npz, raw_msg = _export_raw_matplotlib_data(fig, out_png, dpi=dpi)
        if raw_json is not None and raw_npz is not None:
            print(f"[win-raw] {out_png.stem}: {raw_json.name}, {raw_npz.name} | {raw_msg}")
        else:
            print(f"[win-raw] 跳过 {out_png.stem}: {raw_msg}")
    _sanitize_svg_for_editability(out_svg)
    if _EXPORT_VSDX_HYBRID_EDITABLE:
        if not _VSDX_HYBRID_WARN_PRINTED:
            print("Hybrid VSDX: embedded PNG + editable text/frames overlay; visual fine-tuning in Visio may still be needed.")
            _VSDX_HYBRID_WARN_PRINTED = True
        out_vsdx, vsdx_msg = _try_export_vsdx_hybrid_from_png_svg(out_png, out_svg)
        if out_vsdx is not None:
            print(f"[vsdx] 已导出(可编辑混合): {out_vsdx} | {vsdx_msg}")
        else:
            print(f"[vsdx] 跳过 {out_svg.name}: {vsdx_msg}")
    elif _EXPORT_VSDX:
        if not _VSDX_WARN_PRINTED:
            print("VSDX is converted from SVG and may not be visually identical to PNG/SVG.")
            _VSDX_WARN_PRINTED = True
        out_vsdx, vsdx_msg = _try_export_vsdx_from_svg(out_svg)
        if out_vsdx is not None:
            print(f"[vsdx] 已导出: {out_vsdx}")
        else:
            print(f"[vsdx] 跳过 {out_svg.name}: {vsdx_msg}")
    return out_png, out_svg


def _try_export_vsdx_from_svg(svg_path: Path) -> Tuple[Optional[Path], str]:
    out_vsdx = svg_path.with_suffix(".vsdx")
    if out_vsdx.exists():
        try:
            out_vsdx.unlink()
        except Exception:
            pass

    try:
        from scripts.aspose_vsdx_exporter import export_svg_to_vsdx
    except Exception as e_scripts:
        try:
            # fallback when running from subtrain3/scripts as cwd
            from aspose_vsdx_exporter import export_svg_to_vsdx
        except Exception as e_local:
            return None, f"导入导出模块失败: scripts={e_scripts} | local={e_local}"

    try:
        ok = bool(export_svg_to_vsdx(svg_path, out_vsdx))
    except Exception as e:
        return None, f"export_svg_to_vsdx异常: {type(e).__name__}: {e}"

    if ok and out_vsdx.exists() and out_vsdx.stat().st_size > 0:
        return out_vsdx, "aspose_vsdx_exporter success"
    if out_vsdx.exists() and out_vsdx.stat().st_size > 0:
        return out_vsdx, "aspose_vsdx_exporter wrote file (returned False)"
    return None, "aspose_vsdx_exporter failed (no output)"


def _try_export_vsdx_hybrid_from_png_svg(png_path: Path, svg_path: Path) -> Tuple[Optional[Path], str]:
    """
    Export editable-hybrid VSDX:
      - base layer: PNG snapshot (layout fidelity, non-editable)
      - overlay: simplified editable text + frame rectangles
    Export path is unified through scripts.aspose_vsdx_exporter.
    """
    out_vsdx = svg_path.with_suffix(".vsdx")
    if out_vsdx.exists():
        try:
            out_vsdx.unlink()
        except Exception:
            pass

    if (not png_path.exists()) or (not svg_path.exists()):
        return None, f"缺少输入文件: png={png_path.exists()} svg={svg_path.exists()}"
    num_re = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

    def _num(v: Optional[str]) -> Optional[float]:
        if v is None:
            return None
        m = num_re.search(str(v))
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

    def _style_dict(el: ET.Element) -> Dict[str, str]:
        out: Dict[str, str] = {}
        st = (el.get("style") or "").strip()
        if st:
            for seg in st.split(";"):
                if ":" not in seg:
                    continue
                k, vv = seg.split(":", 1)
                k = k.strip().lower()
                vv = vv.strip()
                if k:
                    out[k] = vv
        for k in (
            "fill",
            "fill-opacity",
            "stroke",
            "stroke-width",
            "stroke-opacity",
            "stroke-dasharray",
            "opacity",
            "font-size",
            "font-family",
            "text-anchor",
        ):
            vv = el.get(k)
            if (vv is not None) and (k not in out):
                out[k] = str(vv).strip()
        return out

    def _norm_color(v: Optional[str], default: str = "#111111", allow_none: bool = False) -> Optional[str]:
        if v is None:
            return None if allow_none else default
        s = str(v).strip().lower()
        if s in ("", "none", "transparent"):
            return None if allow_none else default
        if s.startswith("#"):
            if len(s) == 4:
                return "#" + s[1] * 2 + s[2] * 2 + s[3] * 2
            return s
        m = re.match(r"rgb\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)", s)
        if m:
            vals = []
            for i in (1, 2, 3):
                try:
                    vv = int(round(float(m.group(i))))
                except Exception:
                    vv = 0
                vals.append(max(0, min(255, vv)))
            return "#%02x%02x%02x" % tuple(vals)
        named = {
            "black": "#000000",
            "white": "#ffffff",
            "gray": "#808080",
            "grey": "#808080",
            "red": "#ff0000",
            "green": "#008000",
            "blue": "#0000ff",
            "orange": "#ffa500",
            "yellow": "#ffff00",
            "purple": "#800080",
        }
        if s in named:
            return named[s]
        return default

    def _iter_svg(root: ET.Element, local_tag: str) -> Iterable[ET.Element]:
        want = local_tag.lower()
        for el in root.iter():
            tag = str(el.tag).lower()
            if tag.endswith("}" + want) or tag.endswith(want):
                yield el

    def _clamp01(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    try:
        root = ET.parse(str(svg_path)).getroot()
    except Exception as e:
        return None, f"解析SVG失败: {e}"

    w_pt = _num(root.get("width"))
    h_pt = _num(root.get("height"))
    if (w_pt is None) or (h_pt is None):
        vb = (root.get("viewBox") or "").replace(",", " ").split()
        if len(vb) == 4:
            try:
                w_pt = float(vb[2])
                h_pt = float(vb[3])
            except Exception:
                w_pt = None
                h_pt = None
    if (w_pt is None) or (h_pt is None):
        png_img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if png_img is None:
            return None, "无法读取PNG尺寸"
        h0, w0 = png_img.shape[:2]
        w_pt = float(w0)
        h_pt = float(h0)
    w_pt = max(1.0, float(w_pt))
    h_pt = max(1.0, float(h_pt))
    page_area = w_pt * h_pt

    text_items: List[Dict[str, object]] = []
    text_seen = set()
    for t in _iter_svg(root, "text"):
        txt = "".join(t.itertext()).strip()
        if len(txt) <= 0:
            continue
        x_attr = (t.get("x") or "").replace(",", " ").split()
        y_attr = (t.get("y") or "").replace(",", " ").split()
        x = _num(x_attr[0]) if len(x_attr) > 0 else None
        y = _num(y_attr[0]) if len(y_attr) > 0 else None
        if (x is None) or (y is None):
            continue
        st = _style_dict(t)
        fs = _num(st.get("font-size")) or 12.0
        fs = max(6.0, min(64.0, float(fs)))
        fill = _norm_color(st.get("fill"), default="#111111", allow_none=False)
        anchor = str(st.get("text-anchor", "start")).strip().lower()
        ff = str(st.get("font-family", "")).strip()
        if "," in ff:
            ff = ff.split(",", 1)[0].strip()
        ff = ff.strip("'\"")
        transform = str(t.get("transform", "") or "").strip()
        rot_deg = 0.0
        mrot = re.search(r"rotate\(\s*([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)", transform)
        if mrot:
            try:
                rot_deg = float(mrot.group(1))
            except Exception:
                rot_deg = 0.0

        key = (round(float(x), 2), round(float(y), 2), txt)
        if key in text_seen:
            continue
        text_seen.add(key)
        text_items.append(
            {
                "x": float(x),
                "y": float(y),
                "text": txt,
                "font_size": float(fs),
                "fill": str(fill),
                "anchor": anchor if anchor in ("start", "middle", "end") else "start",
                "font_family": ff,
                "transform": transform,
                "rot_deg": float(rot_deg),
            }
        )

    frame_items: List[Dict[str, object]] = []
    frame_seen = set()

    def _push_frame(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        stroke: Optional[str],
        fill: Optional[str],
        sw: float,
        sop: float,
        fop: float,
        dash: str = "",
    ) -> None:
        if (x1 - x0) < 4.0 or (y1 - y0) < 4.0:
            return
        area = (x1 - x0) * (y1 - y0)
        if area < 40.0 or area > 0.95 * page_area:
            return
        k = (
            round(x0, 1),
            round(y0, 1),
            round(x1, 1),
            round(y1, 1),
            str(stroke or ""),
            str(fill or ""),
            round(float(sw), 3),
            str(dash),
        )
        if k in frame_seen:
            return
        frame_seen.add(k)
        frame_items.append(
            {
                "x": x0,
                "y": y0,
                "w": x1 - x0,
                "h": y1 - y0,
                "stroke": stroke or "#334155",
                "fill": fill,
                "stroke_w": max(0.5, float(sw)),
                "stroke_opacity": _clamp01(float(sop)),
                "fill_opacity": _clamp01(float(fop)),
                "dash": dash,
            }
        )

    for r in _iter_svg(root, "rect"):
        x = _num(r.get("x"))
        y = _num(r.get("y"))
        rw = _num(r.get("width"))
        rh = _num(r.get("height"))
        if None in (x, y, rw, rh):
            continue
        st = _style_dict(r)
        stroke = _norm_color(st.get("stroke"), allow_none=True)
        fill = _norm_color(st.get("fill"), allow_none=True)
        opacity = _clamp01(_num(st.get("opacity")) or 1.0)
        sop = _clamp01((_num(st.get("stroke-opacity")) or 1.0) * opacity)
        fop = _clamp01((_num(st.get("fill-opacity")) or 1.0) * opacity)
        if stroke is None and (fill is None or fop <= 0.0):
            continue
        sw = _num(st.get("stroke-width")) or 1.0
        dash = str(st.get("stroke-dasharray", "")).strip()
        _push_frame(float(x), float(y), float(x + rw), float(y + rh), stroke, fill, float(sw), sop, fop, dash)

    for p in _iter_svg(root, "path"):
        st = _style_dict(p)
        stroke = _norm_color(st.get("stroke"), allow_none=True)
        if stroke is None:
            continue
        d = str(p.get("d", "") or "")
        if "z" not in d.lower():
            continue
        vals = [float(v) for v in num_re.findall(d)]
        if len(vals) < 8:
            continue
        if len(vals) % 2 == 1:
            vals = vals[:-1]
        xs = vals[0::2]
        ys = vals[1::2]
        if len(xs) < 3 or len(ys) < 3:
            continue
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        dx = maxx - minx
        dy = maxy - miny
        area = dx * dy
        if dx < 6.0 or dy < 6.0 or area < 120.0 or area > 0.95 * page_area:
            continue
        fill = _norm_color(st.get("fill"), allow_none=True)
        opacity = _clamp01(_num(st.get("opacity")) or 1.0)
        sop = _clamp01((_num(st.get("stroke-opacity")) or 1.0) * opacity)
        fop = _clamp01((_num(st.get("fill-opacity")) or 1.0) * opacity)
        sw = _num(st.get("stroke-width")) or 1.0
        dash = str(st.get("stroke-dasharray", "")).strip()
        _push_frame(minx, miny, maxx, maxy, stroke, fill, float(sw), sop, fop, dash)

    # Step 1: create a very simple hybrid SVG (image + overlays) as template seed input.
    png_b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    svg_lines: List[str] = []
    svg_lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    svg_lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.6f}pt" height="{h_pt:.6f}pt" viewBox="0 0 {w_pt:.6f} {h_pt:.6f}">'
    )
    svg_lines.append(
        f'<image x="0" y="0" width="{w_pt:.6f}" height="{h_pt:.6f}" preserveAspectRatio="none" href="data:image/png;base64,{png_b64}" />'
    )
    for fr in frame_items:
        style_parts = [
            f'stroke:{fr["stroke"]}',
            f'stroke-width:{float(fr["stroke_w"]):.3f}',
            f'stroke-opacity:{float(fr["stroke_opacity"]):.4f}',
        ]
        dash = str(fr["dash"]).strip()
        if dash:
            style_parts.append(f"stroke-dasharray:{dash}")
        fill_val = fr["fill"]
        if fill_val is None or float(fr["fill_opacity"]) <= 0.0:
            style_parts.append("fill:none")
        else:
            style_parts.append(f"fill:{fill_val}")
            style_parts.append(f'fill-opacity:{float(fr["fill_opacity"]):.4f}')
        svg_lines.append(
            f'<rect x="{float(fr["x"]):.6f}" y="{float(fr["y"]):.6f}" width="{float(fr["w"]):.6f}" height="{float(fr["h"]):.6f}" style="{";".join(style_parts)}" />'
        )
    for tx in text_items:
        style_parts = [
            f'fill:{tx["fill"]}',
            f'font-size:{float(tx["font_size"]):.4f}px',
            f'text-anchor:{tx["anchor"]}',
        ]
        ff = str(tx["font_family"])
        if ff:
            style_parts.append(f"font-family:{ff}")
        tr = str(tx["transform"]).strip()
        tr_attr = f' transform="{html.escape(tr, quote=True)}"' if tr else ""
        svg_lines.append(
            f'<text x="{float(tx["x"]):.6f}" y="{float(tx["y"]):.6f}" style="{";".join(style_parts)}"{tr_attr}>{html.escape(str(tx["text"]))}</text>'
        )
    svg_lines.append("</svg>")

    tmp_root = Path(tempfile.mkdtemp(prefix="hybrid_vsdx_"))
    hybrid_svg = tmp_root / f"{svg_path.stem}.hybrid.svg"
    seed_vsdx = tmp_root / f"{svg_path.stem}.seed.vsdx"
    try:
        hybrid_svg.write_text("\n".join(svg_lines), encoding="utf-8")
        mid_vsdx, mid_msg = _try_export_vsdx_from_svg(hybrid_svg)
        if (mid_vsdx is None) or (not mid_vsdx.exists()):
            return None, f"hybrid seed失败: {mid_msg}"
        shutil.copy2(mid_vsdx, seed_vsdx)

        # Step 2: rebuild page XML manually from parsed overlays (no Aspose shape-limit).
        sid = 1
        shape_xml: List[str] = []

        # Background image shape (non-editable), covers whole page.
        sid += 1
        shape_xml.append(
            "".join(
                [
                    "<Shape ID='1' NameU='.1' Name='.1' Type='Foreign'>",
                    f"<Cell N='PinX' V='{w_pt * 0.5}'/><Cell N='PinY' V='{h_pt * 0.5}'/>",
                    f"<Cell N='Width' V='{w_pt}'/><Cell N='Height' V='{h_pt}'/>",
                    "<Cell N='LocPinX' V='0'/><Cell N='LocPinY' V='0'/>",
                    "<Cell N='Angle' V='0' F='Inh'/>",
                    "<Cell N='ImgOffsetX' V='0'/><Cell N='ImgOffsetY' V='0'/>",
                    f"<Cell N='ImgWidth' V='{w_pt}'/><Cell N='ImgHeight' V='{h_pt}'/>",
                    "<Section N='Geometry'><Row T='MoveTo'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row>",
                    f"<Row T='LineTo'><Cell N='X' V='{w_pt}'/><Cell N='Y' V='0'/></Row>",
                    f"<Row T='LineTo'><Cell N='X' V='{w_pt}'/><Cell N='Y' V='{h_pt}'/></Row>",
                    f"<Row T='LineTo'><Cell N='X' V='0'/><Cell N='Y' V='{h_pt}'/></Row>",
                    "<Row T='LineTo'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row></Section>",
                    "<ForeignData ForeignType='Bitmap' CompressionType='PNG' CompressionLevel='0'><Rel r:id='rId1'/></ForeignData>",
                    "</Shape>",
                ]
            )
        )

        # Editable frame rectangles.
        for fr in frame_items:
            x = float(fr["x"])
            y = float(fr["y"])
            ww = float(fr["w"])
            hh = float(fr["h"])
            pinx = x + 0.5 * ww
            piny = h_pt - (y + 0.5 * hh)
            sid += 1
            fill_val = fr["fill"]
            if (fill_val is None) or (float(fr["fill_opacity"]) <= 0.0):
                fill_cells = "<Cell N='FillPattern' V='0'/>"
            else:
                fill_cells = (
                    f"<Cell N='FillForegnd' V='{fill_val}'/><Cell N='FillBkgnd' V='{fill_val}'/>"
                    "<Cell N='FillPattern' V='1'/>"
                    f"<Cell N='FillForegndTrans' V='{1.0 - float(fr['fill_opacity'])}'/>"
                    f"<Cell N='FillBkgndTrans' V='{1.0 - float(fr['fill_opacity'])}'/>"
                )
            shape_xml.append(
                "".join(
                    [
                        f"<Shape ID='{sid}' NameU='{sid}' Name='{sid}' Type='Shape' LineStyle='0' FillStyle='0' TextStyle='0'>",
                        f"<Cell N='PinX' V='{pinx}'/><Cell N='PinY' V='{piny}'/><Cell N='Width' V='{ww}'/><Cell N='Height' V='{hh}'/>",
                        f"<Cell N='LocPinX' V='{0.5 * ww}'/><Cell N='LocPinY' V='{0.5 * hh}'/>",
                        f"<Cell N='LineColor' V='{fr['stroke']}'/><Cell N='LineWeight' V='{float(fr['stroke_w'])}'/>",
                        f"<Cell N='LineColorTrans' V='{1.0 - float(fr['stroke_opacity'])}'/>",
                        fill_cells,
                        "<Section N='Geometry' IX='0'><Row T='RelMoveTo' IX='1'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row>",
                        "<Row T='RelLineTo' IX='2'><Cell N='X' V='1'/><Cell N='Y' V='0'/></Row>",
                        "<Row T='RelLineTo' IX='3'><Cell N='X' V='1'/><Cell N='Y' V='1'/></Row>",
                        "<Row T='RelLineTo' IX='4'><Cell N='X' V='0'/><Cell N='Y' V='1'/></Row>",
                        "<Row T='RelLineTo' IX='5'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row></Section>",
                        "</Shape>",
                    ]
                )
            )

        # Editable text labels.
        for tx in text_items:
            txt = str(tx["text"])
            fs = float(tx["font_size"])
            tw = max(10.0, min(w_pt * 0.6, fs * 0.62 * max(1, len(txt)) + 8.0))
            th = max(9.0, min(h_pt * 0.25, fs * 1.28 + 2.0))
            anchor = str(tx["anchor"])
            x = float(tx["x"])
            y = float(tx["y"])
            if anchor == "middle":
                x0 = x - 0.5 * tw
                ha = 1
            elif anchor == "end":
                x0 = x - tw
                ha = 2
            else:
                x0 = x
                ha = 0
            y0 = y - th * 0.82
            pinx = x0 + 0.5 * tw
            piny = h_pt - (y0 + 0.5 * th)
            rot_deg = float(tx.get("rot_deg", 0.0))
            rot_rad = -np.deg2rad(rot_deg)
            sid += 1
            shape_xml.append(
                "".join(
                    [
                        f"<Shape ID='{sid}' Type='Shape'>",
                        f"<Cell N='PinX' V='{pinx}'/><Cell N='PinY' V='{piny}'/><Cell N='Width' V='{tw}'/><Cell N='Height' V='{th}'/>",
                        f"<Cell N='LocPinX' V='{0.5 * tw}'/><Cell N='LocPinY' V='{0.5 * th}'/><Cell N='Angle' V='{rot_rad}'/>",
                        "<Cell N='LinePattern' V='0'/><Cell N='FillPattern' V='0'/><Cell N='FillForegndTrans' V='1'/>",
                        f"<Section N='Character'><Row IX='0'><Cell N='Color' V='{tx['fill']}'/><Cell N='FontScale' V='1'/><Cell N='Size' V='{fs}'/></Row></Section>",
                        f"<Section N='Paragraph'><Row IX='0'><Cell N='HorzAlign' V='{ha}'/></Row></Section>",
                        "<Section N='Geometry'><Row T='MoveTo'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row>",
                        f"<Row T='LineTo'><Cell N='X' V='{tw}'/><Cell N='Y' V='0'/></Row>",
                        f"<Row T='LineTo'><Cell N='X' V='{tw}'/><Cell N='Y' V='{th}'/></Row>",
                        f"<Row T='LineTo'><Cell N='X' V='0'/><Cell N='Y' V='{th}'/></Row>",
                        "<Row T='LineTo'><Cell N='X' V='0'/><Cell N='Y' V='0'/></Row></Section>",
                        f"<Text>{html.escape(txt)}</Text></Shape>",
                    ]
                )
            )

        page_xml = (
            "<?xml version='1.0' encoding='utf-8' ?>"
            "<PageContents xmlns='http://schemas.microsoft.com/office/visio/2012/main' "
            "xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xml:space='preserve'>"
            f"<Shapes>{''.join(shape_xml)}</Shapes></PageContents>"
        )
        pages_xml = (
            "<?xml version='1.0' encoding='utf-8' ?>"
            "<Pages xmlns='http://schemas.microsoft.com/office/visio/2012/main' "
            "xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xml:space='preserve'>"
            "<Page ID='0' Name='Page-0' NameU='Page-0'><PageSheet>"
            f"<Cell N='PageWidth' V='{w_pt}'/><Cell N='PageHeight' V='{h_pt}'/>"
            "<Cell N='PageScale' V='0.03937007874015748'/><Cell N='DrawingScale' V='0.03937007874015748'/>"
            "<Cell N='PrintGrid' V='0'/><Cell N='PrintPageOrientation' V='1'/><Cell N='PaperKind' V='9'/><Cell N='PaperSource' V='7'/>"
            "</PageSheet><Rel r:id='rId1'/></Page></Pages>"
        )
        page_rels_xml = (
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
            "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'>"
            "<Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/image' Target='../media/image1.png'/>"
            "</Relationships>"
        )

        with zipfile.ZipFile(seed_vsdx, "r") as zin, zipfile.ZipFile(out_vsdx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name in zin.namelist():
                if name in (
                    "visio/pages/page1.xml",
                    "visio/pages/pages.xml",
                    "visio/pages/_rels/page1.xml.rels",
                    "visio/media/image1.png",
                ):
                    continue
                zout.writestr(name, zin.read(name))
            zout.writestr("visio/pages/page1.xml", page_xml.encode("utf-8"))
            zout.writestr("visio/pages/pages.xml", pages_xml.encode("utf-8"))
            zout.writestr("visio/pages/_rels/page1.xml.rels", page_rels_xml.encode("utf-8"))
            zout.writestr("visio/media/image1.png", png_path.read_bytes())

        if out_vsdx.exists() and out_vsdx.stat().st_size > 0:
            return out_vsdx, f"hybrid-manual texts={len(text_items)} frames={len(frame_items)} shapes={sid} | seed={mid_msg}"
        return None, "hybrid-manual 生成后文件为空"
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _sanitize_svg_for_editability(svg_path: Path) -> None:
    """
    Improve editor UX (AI/Inkscape/Office):
      1) keep text as text (already via rcParams['svg.fonttype']="none")
      2) disable pointer hit on raster <image> overlays to avoid blocking selection.
    """
    try:
        text = svg_path.read_text(encoding="utf-8")
    except Exception:
        return

    # For all <image ...>, inject pointer-events:none into style.
    def _patch_image_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        if 'pointer-events:none' in tag:
            return tag
        style_m = re.search(r'style="([^"]*)"', tag)
        if style_m:
            style_val = style_m.group(1)
            new_style = style_val + ";pointer-events:none"
            return tag.replace(style_m.group(0), f'style="{new_style}"', 1)
        # no style attribute
        if tag.endswith("/>"):
            return tag[:-2] + ' style="pointer-events:none"/>'
        return tag[:-1] + ' style="pointer-events:none">'

    new_text = re.sub(r"<image\b[^>]*>", _patch_image_tag, text)
    if new_text != text:
        svg_path.write_text(new_text, encoding="utf-8")


def _draw_segmented_state_bar(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    segments: Iterable[Tuple[str, float, str]],
    vertical: bool = False,
    fontsize: int = 8,
    show_labels: bool = True,
    edgecolor: str = PALETTE["stroke"],
    linewidth: float = 1.1,
) -> Dict[str, Iterable[Tuple[float, float]]]:
    parts = list(segments)
    total = float(sum(max(0.0, float(p[1])) for p in parts))
    total = max(total, 1e-6)
    cur = y if vertical else x
    centers = []

    for name, dim, color in parts:
        frac = float(max(0.0, dim)) / total
        if vertical:
            seg_h = h * frac
            rect = Rectangle((x, cur), w, seg_h, fc=color, ec=edgecolor, lw=linewidth)
            ax.add_patch(rect)
            cx, cy = (x + 0.5 * w, cur + 0.5 * seg_h)
            cur += seg_h
        else:
            seg_w = w * frac
            rect = Rectangle((cur, y), seg_w, h, fc=color, ec=edgecolor, lw=linewidth)
            ax.add_patch(rect)
            cx, cy = (cur + 0.5 * seg_w, y + 0.5 * h)
            cur += seg_w
        if show_labels:
            ax.text(cx, cy, name, ha="center", va="center", fontsize=fontsize, color=PALETTE["text_main"])
        centers.append((cx, cy))

    return {"centers": centers}


def _overlay_outside_mask(
    ax,
    poly_xy: np.ndarray,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    alpha: float = 0.48,
    gray: float = 0.45,
    grid_n: int = 420,
) -> None:
    xs = np.linspace(xlim[0], xlim[1], grid_n, dtype=np.float32)
    ys = np.linspace(ylim[0], ylim[1], grid_n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    inside = MplPath(poly_xy).contains_points(pts, radius=1e-6).reshape(grid_n, grid_n)
    rgba = np.zeros((grid_n, grid_n, 4), dtype=np.float32)
    rgba[..., 0] = gray
    rgba[..., 1] = gray
    rgba[..., 2] = gray
    rgba[..., 3] = np.where(inside, 0.0, alpha)
    ax.imshow(
        rgba,
        origin="lower",
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        interpolation="nearest",
        zorder=5,
    )


def _overlay_mask_between_polygons(
    ax,
    outer_poly_xy: np.ndarray,
    inner_poly_xy: np.ndarray,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    alpha: float = 0.56,
    gray: float = 0.52,
    grid_n: int = 360,
) -> None:
    xs = np.linspace(xlim[0], xlim[1], grid_n, dtype=np.float32)
    ys = np.linspace(ylim[0], ylim[1], grid_n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    p_outer = MplPath(outer_poly_xy).contains_points(pts, radius=1e-6).reshape(grid_n, grid_n)
    p_inner = MplPath(inner_poly_xy).contains_points(pts, radius=1e-6).reshape(grid_n, grid_n)
    shade = p_outer & (~p_inner)
    rgba = np.zeros((grid_n, grid_n, 4), dtype=np.float32)
    rgba[..., 0] = gray
    rgba[..., 1] = gray
    rgba[..., 2] = gray
    rgba[..., 3] = np.where(shade, alpha, 0.0)
    ax.imshow(
        rgba,
        origin="lower",
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        interpolation="nearest",
        zorder=5,
    )


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float32)
    if len(p) < 3:
        return p
    area2 = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    return p if area2 > 0.0 else p[::-1]


def _clip_inside(p: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> bool:
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= -eps


def _segment_line_intersection(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r = p2 - p1
    s = b - a
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-9:
        return p2.astype(np.float32)
    t = float(((a[0] - p1[0]) * s[1] - (a[1] - p1[1]) * s[0]) / denom)
    return (p1 + t * r).astype(np.float32)


def _convex_polygon_intersection(poly_a: np.ndarray, poly_b: np.ndarray) -> np.ndarray:
    subj = _ensure_ccw(np.asarray(poly_a, dtype=np.float32))
    clip = _ensure_ccw(np.asarray(poly_b, dtype=np.float32))
    if len(subj) < 3 or len(clip) < 3:
        return np.zeros((0, 2), dtype=np.float32)
    out = subj.copy()
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        inp = out.copy()
        out_pts = []
        if len(inp) == 0:
            break
        s = inp[-1]
        for e in inp:
            e_in = _clip_inside(e, a, b)
            s_in = _clip_inside(s, a, b)
            if e_in:
                if not s_in:
                    out_pts.append(_segment_line_intersection(s, e, a, b))
                out_pts.append(e.astype(np.float32))
            elif s_in:
                out_pts.append(_segment_line_intersection(s, e, a, b))
            s = e
        out = np.asarray(out_pts, dtype=np.float32) if len(out_pts) > 0 else np.zeros((0, 2), dtype=np.float32)
    if len(out) < 3:
        return np.zeros((0, 2), dtype=np.float32)
    return _ensure_ccw(out)


def _square_vertices(center_xy: np.ndarray, half: float) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    h = float(half)
    return np.asarray(
        [
            [cx - h, cy - h],
            [cx + h, cy - h],
            [cx + h, cy + h],
            [cx - h, cy + h],
        ],
        dtype=np.float32,
    )


def _world_to_display_img(map_xy: np.ndarray) -> np.ndarray:
    # map_xy 轴定义与训练链路一致：map[x, y]
    # 显示时转成 (row=y, col=x)
    m = map_xy.T
    # 障碍物深色，自由空间浅色
    img = np.where(m > 0, 0.18, 0.95).astype(np.float32)
    return img


def _to_local(points_xy: np.ndarray, robot_xy: np.ndarray, yaw: float) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32)
    rel = pts - robot_xy[None, :]
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros_like(rel)
    out[:, 0] = rel[:, 0] * c + rel[:, 1] * s
    out[:, 1] = -rel[:, 0] * s + rel[:, 1] * c
    return out


def _local_to_world(points_local: np.ndarray, robot_xy: np.ndarray, yaw: float) -> np.ndarray:
    pts = np.asarray(points_local, dtype=np.float32)
    cxy = np.asarray(robot_xy, dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    rel = np.zeros_like(pts, dtype=np.float32)
    rel[:, 0] = pts[:, 0] * c - pts[:, 1] * s
    rel[:, 1] = pts[:, 0] * s + pts[:, 1] * c
    return rel + cxy[None, :]


def _rotate_points(points_xy: np.ndarray, center_xy: np.ndarray, angle_rad: float) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32)
    cxy = np.asarray(center_xy, dtype=np.float32)
    rel = pts - cxy[None, :]
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out = np.zeros_like(rel)
    out[:, 0] = rel[:, 0] * c - rel[:, 1] * s
    out[:, 1] = rel[:, 0] * s + rel[:, 1] * c
    return out + cxy[None, :]


def _yaw_deg_360(yaw_rad: float) -> float:
    return float(np.degrees(float(yaw_rad)) % 360.0)


def _yaw_in_preferred_bins(yaw_deg_360: float) -> bool:
    a = float(yaw_deg_360) % 360.0
    for lo, hi in PREFERRED_YAW_BINS_DEG:
        if lo <= a <= hi:
            return True
    return False


def _rotate_display_map_about_robot(
    map_disp: np.ndarray,
    robot_xy: np.ndarray,
    yaw: float,
    map_size: float,
    res: float,
) -> np.ndarray:
    grid_size = int(map_disp.shape[0])
    center_idx = np.rint((robot_xy + (map_size / 2.0)) / res).astype(np.int32)
    center_xy = (float(center_idx[0]), float(center_idx[1]))  # cv2 uses (x=col, y=row)
    # Note: cv2 image coordinates use +y downward; our displayed world map uses +y upward.
    # To represent world rotation R(-yaw) on this raster, cv2 needs +yaw.
    M = cv2.getRotationMatrix2D(center_xy, np.degrees(yaw), 1.0)
    return cv2.warpAffine(
        map_disp,
        M,
        (grid_size, grid_size),
        flags=cv2.INTER_NEAREST,
        borderValue=0.95,
    )


def _extract_local_patch_from_display_map(
    map_disp: np.ndarray,
    robot_xy: np.ndarray,
    map_size: float,
    res: float,
    local_size: float,
) -> np.ndarray:
    grid_size = int(map_disp.shape[0])
    local_grid = int(round(local_size / res))
    half = local_grid // 2
    center_idx = np.rint((robot_xy + (map_size / 2.0)) / res).astype(np.int32)
    col = int(np.clip(center_idx[0], 0, grid_size - 1))
    row = int(np.clip(center_idx[1], 0, grid_size - 1))

    patch = np.full((local_grid, local_grid), 0.95, dtype=np.float32)
    r0, r1 = max(row - half, 0), min(row + half, grid_size)
    c0, c1 = max(col - half, 0), min(col + half, grid_size)
    pr0 = max(0, half - (row - r0))
    pc0 = max(0, half - (col - c0))
    pr1 = min(local_grid, pr0 + (r1 - r0))
    pc1 = min(local_grid, pc0 + (c1 - c0))
    if (r1 > r0) and (c1 > c0) and (pr1 > pr0) and (pc1 > pc0):
        patch[pr0:pr1, pc0:pc1] = map_disp[r0:r1, c0:c1][: pr1 - pr0, : pc1 - pc0]
    return patch


def _rotate_world_map_exact(
    map_xy: np.ndarray,
    robot_xy: np.ndarray,
    yaw: float,
    map_size: float,
    res: float,
) -> np.ndarray:
    # Keep this helper aligned with SharedEnv._get_state visual convention:
    # rotate in display space first, then map back to map[x,y] indexing.
    map_disp = _world_to_display_img(np.asarray(map_xy, dtype=np.uint8))
    map_disp_rot = _rotate_display_map_about_robot(
        map_disp=map_disp,
        robot_xy=np.asarray(robot_xy, dtype=np.float32),
        yaw=float(yaw),
        map_size=float(map_size),
        res=float(res),
    )
    return (map_disp_rot.T < 0.5).astype(np.uint8)


def _extract_local_rotated_map(
    map_xy: np.ndarray,
    robot_xy: np.ndarray,
    yaw: float,
    map_size: float,
    res: float,
    local_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    # 对齐 shared_env.py _get_state() 中的局部地图构造与旋转方式
    grid_size = int(round(map_size / res))
    local_grid = int(round(local_size / res))
    half_map_size = map_size / 2.0
    half = local_grid // 2

    cx = int(np.rint((robot_xy[0] + half_map_size) / res))
    cy = int(np.rint((robot_xy[1] + half_map_size) / res))
    cx = int(np.clip(cx, 0, grid_size - 1))
    cy = int(np.clip(cy, 0, grid_size - 1))

    local_map = np.ones((local_grid, local_grid), dtype=np.float32)
    xmin, xmax = max(cx - half, 0), min(cx + half, grid_size)
    ymin, ymax = max(cy - half, 0), min(cy + half, grid_size)
    src = map_xy[xmin:xmax, ymin:ymax]
    if src.size > 0:
        lx_min = max(0, half - (cx - xmin))
        ly_min = max(0, half - (cy - ymin))
        lx_max = min(local_grid, lx_min + src.shape[0])
        ly_max = min(local_grid, ly_min + src.shape[1])
        sx_max = max(0, lx_max - lx_min)
        sy_max = max(0, ly_max - ly_min)
        if sx_max > 0 and sy_max > 0:
            local_map[lx_min:lx_max, ly_min:ly_max] = src[:sx_max, :sy_max]

    center = (half, half)
    M = cv2.getRotationMatrix2D(center, -np.degrees(yaw), 1.0)
    rotated = cv2.warpAffine(
        local_map,
        M,
        (local_grid, local_grid),
        flags=cv2.INTER_NEAREST,
        borderValue=1.0,
    )
    rotated = (rotated > 0.5).astype(np.uint8)
    return local_map.astype(np.uint8), rotated


def _load_real_scene() -> Dict[str, np.ndarray]:
    root = _project_root()
    sub_root = root / "subtrain3"

    # 直接调用主训练链路 SharedEnv + checkpoint 策略，按 rollout 脚本同款 step 级推进
    sys.path.insert(0, str(sub_root))
    from env.shared_env import SharedEnv  # pylint: disable=import-error
    from planner.intention_domain import get_intention_domain  # pylint: disable=import-error
    try:
        from scripts.model_policy_rollout_batch import _policy_action as rollout_policy_action  # pylint: disable=import-error
    except Exception:
        rollout_policy_action = None

    cfg_path = sub_root / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到配置文件: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get("train", {})
    seed = int(train_cfg.get("seed", 42))
    _set_seed(seed)

    ckpt_path = _find_latest_checkpoint(
        sub_root=sub_root,
        checkpoint_dir=str(train_cfg.get("checkpoint_dir", "checkpoints")),
        max_step=train_cfg.get("resume_max_step", None),
    )
    net, device, ckpt_step = _load_policy_for_rollout(cfg, ckpt_path)

    env = SharedEnv(cfg)
    env_cfg = dict(cfg.get("env", {}))
    env_cfg["follow_human_traj_motion"] = True
    env_cfg["enforce_intention_constraint_on_first_segment"] = True
    decision_interval = max(
        1,
        int(
            round(
                float(env_cfg.get("T_decision", 0.5))
                / max(1e-6, float(env_cfg.get("delta_t", 0.1)))
            )
        ),
    )

    def _sample_action(state_map_in: np.ndarray, state_vec_in: np.ndarray) -> Tuple[int, float, float]:
        if rollout_policy_action is not None:
            a_d_out, a_c_out = rollout_policy_action(
                net,
                state_map_in,
                state_vec_in,
                device,
                deterministic=True,
            )
            return int(a_d_out), float(a_c_out[0]), float(a_c_out[1])
        return _policy_action_from_state(
            net=net,
            state_map=state_map_in,
            state_vec=state_vec_in,
            device=device,
            deterministic=True,
        )

    rollout_min_frame = 100
    rollout_target_frame = 150
    rollout_max_frame = 200
    max_episodes = 96

    best_scene = None
    best_score = -1e9
    best_scene_pref = None
    best_score_pref = -1e9

    for ep in range(max_episodes):
        state_map, state_vec = env.reset()
        robot_exec = [np.asarray(env.robot_pos, dtype=np.float32).copy()]
        if len(env.human_history) > 0:
            human_exec = [np.asarray(env.human_history[-1], dtype=np.float32).copy()]
        else:
            human_exec = [np.asarray(env.robot_pos, dtype=np.float32).copy()]

        frame = 0
        done = False
        while (not done) and (frame < rollout_max_frame):
            pre_map = np.asarray(state_map, dtype=np.uint8).copy()
            pre_vec = np.asarray(state_vec, dtype=np.float32).copy()
            pre_robot = np.asarray(env.robot_pos, dtype=np.float32).copy()
            pre_goal_template = np.asarray(env.goal_pos, dtype=np.float32).copy()
            pre_human = np.asarray(env.human_traj, dtype=np.float32).copy()
            pre_robot_path_full = (
                np.asarray(env.robot_path, dtype=np.float32).copy()
                if env.robot_path is not None
                else np.zeros((0, 2), dtype=np.float32)
            )
            pre_hist_world = np.asarray(env.robot_history, dtype=np.float32).copy()
            robot_exec_anchor = len(robot_exec)
            human_exec_anchor = len(human_exec)
            decision_start_frame = int(frame)

            a_d, h, r = _sample_action(pre_map, pre_vec)
            intention_pre = get_intention_domain(env.intervention_buffer, float(h), float(r))

            first_info: Dict[str, float] = {}
            for inner_t in range(decision_interval):
                if frame >= rollout_max_frame:
                    break
                step_action_d = int(a_d) if inner_t == 0 else 0
                next_map, next_vec, _, done, info = env.step(
                    step_action_d,
                    float(h),
                    float(r),
                    return_state=True,
                    compute_full_info=True,
                )
                if inner_t == 0:
                    first_info = dict(info)
                rp = np.asarray(env.robot_pos, dtype=np.float32).copy()
                hp = np.asarray(env.human_history[-1], dtype=np.float32).copy() if len(env.human_history) > 0 else rp.copy()
                robot_exec.append(rp)
                human_exec.append(hp)
                state_map, state_vec = next_map, next_vec
                frame += 1
                if done:
                    break

            if decision_start_frame < rollout_min_frame:
                continue

            if len(pre_hist_world) > 1:
                d = pre_robot - pre_hist_world[-2]
                yaw = float(np.arctan2(d[1], d[0]))
            else:
                yaw = 0.0

            vec = np.asarray(pre_vec, dtype=np.float32).reshape(-1)
            H_h = int(env.H_h)
            H_r = int(env.H_r)
            i0 = 2
            i1 = i0 + 2 * H_h
            i2 = i1 + 2 * H_r
            if vec.size < i2:
                continue

            hist_local = vec[i0:i1].reshape(H_h, 2).astype(np.float32)
            path_local = vec[i1:i2].reshape(H_r, 2).astype(np.float32)
            goal_local = vec[:2].reshape(1, 2).astype(np.float32)

            hist = _local_to_world(hist_local, pre_robot, yaw).astype(np.float32)
            path = _local_to_world(path_local, pre_robot, yaw).astype(np.float32)
            goal_state_world = _local_to_world(goal_local, pre_robot, yaw)[0].astype(np.float32)
            if intention_pre is not None:
                cone_apex_world = np.asarray(intention_pre.get("apex", pre_robot), dtype=np.float32).reshape(2)
                cone_u_world = np.asarray(intention_pre.get("u", np.asarray([1.0, 0.0], dtype=np.float32)), dtype=np.float32).reshape(2)
                cone_v_world = np.asarray(intention_pre.get("v", np.asarray([0.0, 1.0], dtype=np.float32)), dtype=np.float32).reshape(2)
                cone_h = float(intention_pre.get("h", h))
                cone_r = float(intention_pre.get("r", r))
            else:
                cone_apex_world = pre_robot.astype(np.float32)
                cone_u_world = np.asarray([1.0, 0.0], dtype=np.float32)
                cone_v_world = np.asarray([0.0, 1.0], dtype=np.float32)
                cone_h = float(h)
                cone_r = float(r)
            cone_apex_local = _to_local(cone_apex_world.reshape(1, 2), pre_robot, yaw)[0].astype(np.float32)
            cone_u_local = _to_local((cone_apex_world + cone_u_world).reshape(1, 2), pre_robot, yaw)[0] - cone_apex_local
            cone_v_local = _to_local((cone_apex_world + cone_v_world).reshape(1, 2), pre_robot, yaw)[0] - cone_apex_local

            local_size = float(env_cfg.get("local_map_size", 5.0))
            local_half = local_size / 2.0
            square_world = _square_vertices(pre_robot, local_half)
            square_rot_world = _rotate_points(square_world, pre_robot, -yaw)
            overlap_world = _convex_polygon_intersection(square_world, square_rot_world)

            square_local = _square_vertices(np.asarray([0.0, 0.0], dtype=np.float32), local_half)
            square_rot_local = _rotate_points(square_local, np.asarray([0.0, 0.0], dtype=np.float32), -yaw)
            overlap_local = _convex_polygon_intersection(square_local, square_rot_local)

            map_xy = np.asarray(env.map, dtype=np.uint8)
            map_size = float(env.map_size)
            res = float(env.res)
            map_disp = _world_to_display_img(map_xy)
            map_disp_rot = _rotate_display_map_about_robot(
                map_disp=map_disp,
                robot_xy=pre_robot,
                yaw=yaw,
                map_size=map_size,
                res=res,
            )

            hist_rot_world = _rotate_points(hist, pre_robot, -yaw)
            path_rot_world = _rotate_points(path, pre_robot, -yaw)
            goal_rot_world = _rotate_points(goal_state_world[None, :], pre_robot, -yaw)[0]
            path_full_rot_world = (
                _rotate_points(pre_robot_path_full, pre_robot, -yaw)
                if len(pre_robot_path_full) > 0
                else np.zeros((0, 2), dtype=np.float32)
            )

            robot_exec_now = np.asarray(robot_exec[:robot_exec_anchor], dtype=np.float32)
            human_exec_now = np.asarray(human_exec[:human_exec_anchor], dtype=np.float32)
            robot_exec_rot = (
                _rotate_points(robot_exec_now, pre_robot, -yaw)
                if len(robot_exec_now) > 0
                else np.zeros((0, 2), dtype=np.float32)
            )
            human_exec_rot = (
                _rotate_points(human_exec_now, pre_robot, -yaw)
                if len(human_exec_now) > 0
                else np.zeros((0, 2), dtype=np.float32)
            )

            n_follow = min(len(robot_exec_now), len(human_exec_now))
            follow_err_mean = (
                float(np.mean(np.linalg.norm(robot_exec_now[:n_follow] - human_exec_now[:n_follow], axis=1)))
                if n_follow > 0
                else 0.0
            )

            yaw_deg360 = _yaw_deg_360(yaw)
            yaw_pref = _yaw_in_preferred_bins(yaw_deg360)

            local_rot = np.asarray(pre_map[0], dtype=np.uint8)
            candidate = {
                "map_xy": map_xy.astype(np.uint8),
                "map_disp": map_disp.astype(np.float32),
                "map_disp_rot": map_disp_rot.astype(np.float32),
                "human": pre_human.astype(np.float32),
                "human_exec": human_exec_now.astype(np.float32),
                "human_exec_rot_world": human_exec_rot.astype(np.float32),
                "robot": pre_robot.astype(np.float32),
                "robot_exec": robot_exec_now.astype(np.float32),
                "robot_exec_rot_world": robot_exec_rot.astype(np.float32),
                "goal": goal_state_world.astype(np.float32),
                "yaw": np.float32(yaw),
                "hist": hist.astype(np.float32),
                "path": path.astype(np.float32),
                "path_full": pre_robot_path_full.astype(np.float32),
                "path_full_rot_world": path_full_rot_world.astype(np.float32),
                "goal_template": pre_goal_template.astype(np.float32),
                "hist_rot_world": hist_rot_world.astype(np.float32),
                "path_rot_world": path_rot_world.astype(np.float32),
                "goal_rot_world": goal_rot_world.astype(np.float32),
                "intention_valid": int(intention_pre is not None),
                "intention_apex_world": cone_apex_world.astype(np.float32),
                "intention_u_world": cone_u_world.astype(np.float32),
                "intention_v_world": cone_v_world.astype(np.float32),
                "intention_apex_local": cone_apex_local.astype(np.float32),
                "intention_u_local": cone_u_local.astype(np.float32),
                "intention_v_local": cone_v_local.astype(np.float32),
                "intention_h": float(cone_h),
                "intention_r": float(cone_r),
                "hist_local": hist_local.astype(np.float32),
                "path_local": path_local.astype(np.float32),
                "goal_local": goal_local[0].astype(np.float32),
                "state_map": pre_map.astype(np.uint8),
                "state_vec": pre_vec.astype(np.float32),
                "local_raw": local_rot.astype(np.uint8),
                "local_rot": local_rot.astype(np.uint8),
                "local_square_world": square_world.astype(np.float32),
                "local_square_rot_world": square_rot_world.astype(np.float32),
                "local_overlap_world": overlap_world.astype(np.float32),
                "local_overlap_local": overlap_local.astype(np.float32),
                "map_size": np.float32(map_size),
                "res": np.float32(res),
                "local_size": np.float32(local_size),
                "checkpoint_path": str(ckpt_path),
                "checkpoint_step": int(ckpt_step),
                "activation_fn": str(train_cfg.get("activation_fn", "relu")),
                "activation_negative_slope": float(train_cfg.get("activation_negative_slope", 0.01)),
                "policy_action_d": int(a_d),
                "policy_h": float(h),
                "policy_r": float(r),
                "can_replan": int(first_info.get("can_replan", 0)),
                "triggered": int(first_info.get("triggered", 0)),
                "invalid_trigger": int(first_info.get("invalid_trigger", 0)),
                "buffer_len": int(first_info.get("buffer_len", 0)),
                "sample_frame": int(decision_start_frame),
                "episode_index": int(ep),
                "executed_steps": int(max(0, len(robot_exec_now) - 1)),
                "follow_err_mean": float(follow_err_mean),
                "yaw_deg360": float(yaw_deg360),
                "yaw_pref_bin": int(yaw_pref),
            }

            score = (
                4.0 * float(candidate["triggered"])
                + 2.0 * float(candidate["can_replan"])
                - 3.0 * float(candidate["invalid_trigger"])
                - 0.08 * abs(float(candidate["sample_frame"] - rollout_target_frame))
                + 0.015 * abs(float(np.degrees(yaw)))
                - 2.8 * float(candidate["follow_err_mean"])
                + (1.2 if yaw_pref else -1.6)
            )
            if len(overlap_world) < 6:
                score -= 2.5

            if (best_scene is None) or (score > best_score):
                best_scene = candidate
                best_score = score
            if yaw_pref and ((best_scene_pref is None) or (score > best_score_pref)):
                best_scene_pref = candidate
                best_score_pref = score

            if (
                abs(int(candidate["sample_frame"]) - rollout_target_frame) <= 12
                and len(overlap_world) >= 6
                and float(candidate["follow_err_mean"]) <= 0.08
                and yaw_pref
            ):
                return candidate

    if best_scene_pref is not None:
        return best_scene_pref
    if best_scene is not None:
        return best_scene
    raise RuntimeError("未找到可用于示意图的 SharedEnv+checkpoint 场景（100-200步窗口）")


def _draw_network_architecture(out_dir: Path, scene: Dict[str, np.ndarray]) -> Tuple[Path, Path]:
    local_grid = int(np.asarray(scene["state_map"]).shape[-1])
    vec_dim = int(np.asarray(scene["state_vec"]).reshape(-1).size)
    cnn_out_dim = 32 * 13 * 13
    fused_dim = int(cnn_out_dim + vec_dim)
    conv1_hw = _conv_out_hw(local_grid, kernel=5, stride=2, padding=2)
    conv2_hw = _conv_out_hw(conv1_hw, kernel=5, stride=2, padding=2)
    act_key = str(scene.get("activation_fn", "relu")).strip().lower()
    act_slope = float(scene.get("activation_negative_slope", 0.01))
    if act_key in ("leaky_relu", "leakyrelu", "lrelu"):
        act_label = f"LeakyReLU(slope={act_slope:.3f})"
    elif act_key in ("silu", "swish"):
        act_label = "SiLU"
    else:
        act_label = "ReLU"

    fig, ax = plt.subplots(figsize=(23.5, 12.8))
    ax.set_xlim(0, 192)
    ax.set_ylim(0, 110)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 192, 110, fc=PALETTE["bg_bottom"], ec="none", zorder=0))

    ax.text(
        102.5,
        104.5,
        "H-PPO 网络结构（训练一致）",
        ha="center",
        va="center",
        fontsize=FS_MAIN_TITLE,
        fontweight="bold",
        color=PALETTE["text_main"],
    )
    ax.text(102.5, 99.5, f"激活: {act_label}", ha="center", va="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_muted"])

    # 输入层（按要求：CNN 与 vec 上下位置对调）
    _draw_box(
        ax,
        3,
        70,
        20,
        24,
        f"vec_state\n{vec_dim}维",
        fc=PALETTE["panel_bg"],
        fontsize=FS_MAIN_TITLE,
    )
    _draw_box(
        ax,
        3,
        30,
        20,
        24,
        f"state_map\n1*{local_grid}*{local_grid}",
        fc=PALETTE["panel_bg"],
        fontsize=FS_MAIN_TITLE,
    )

    # CNN分支（下方），Flatten 置于最右并与 concat 对齐、位于其正下方
    _draw_cnn_block(
        ax, 28, 32, 11, 16, 2.0, 1.7, f"1*{local_grid}*{local_grid}", face=PALETTE["cnn_face"], edge=PALETTE["cnn_edge"], fontsize=FS_MAIN_TITLE
    )
    _draw_cnn_block(
        ax, 42, 33, 9.4, 14.4, 1.8, 1.5, f"16*{conv1_hw}*{conv1_hw}", face=PALETTE["cnn_face"], edge=PALETTE["cnn_edge"], fontsize=FS_MAIN_TITLE
    )
    _draw_cnn_block(
        ax, 54, 34, 8.0, 12.6, 1.6, 1.3, f"32*{conv2_hw}*{conv2_hw}", face=PALETTE["cnn_face"], edge=PALETTE["cnn_edge"], fontsize=FS_MAIN_TITLE
    )
    _draw_cnn_block(ax, 64, 35, 6.8, 11.2, 1.2, 1.0, "32*13*13", face=PALETTE["cnn_face"], edge=PALETTE["cnn_edge"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, 82.0, 46.0, 10.0, 8.0, f"Flatten\n{cnn_out_dim}", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)

    _arrow(ax, (23, 42), (28, 40))
    _arrow(ax, (40.5, 40), (42, 40))
    _arrow(ax, (52.3, 40), (54, 40))
    _arrow(ax, (61.5, 40), (64, 40))
    _arrow(ax, (71.0, 40), (82.0, 50.0))

    # 向量分支（上方）
    _draw_box(ax, 30, 75, 22, 11, f"vec\n{vec_dim}", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)
    _arrow(ax, (23, 82), (30, 82))

    # 拼接层：更窄更高；CNN输出由 Flatten 垂直向上接入
    concat_segments = _concat_segments_for_display(scene)
    concat_bar = _draw_segmented_state_bar(
        ax,
        x=82.0,
        y=58.0,
        w=10.0,
        h=40.0,
        segments=concat_segments,
        vertical=True,
        fontsize=FS_MAIN_TITLE,
        show_labels=True,
        edgecolor=PALETTE["stroke"],
        linewidth=1.0,
    )
    ax.text(87.0, 99.0, f"concat\n{fused_dim}", ha="center", va="bottom", fontsize=FS_MAIN_TITLE, color=PALETTE["highlight_edge"])
    cnn_center = concat_bar["centers"][0]
    vec_center = concat_bar["centers"][2] if len(concat_bar["centers"]) > 2 else concat_bar["centers"][-1]
    _arrow(ax, (87.0, 54.0), (87.0, float(cnn_center[1])))
    _arrow(ax, (52.0, 80.5), (82.0, float(vec_center[1])))

    # 连线辅助：全连接层示意不用箭头
    def _fc_mesh(x0: float, y0: float, w0: float, h0: float, x1: float, y1: float, w1: float, h1: float, n0: int = 4, n1: int = 4) -> None:
        ys0 = np.linspace(y0 + 1.0, y0 + h0 - 1.0, n0)
        ys1 = np.linspace(y1 + 1.0, y1 + h1 - 1.0, n1)
        for yy0 in ys0:
            for yy1 in ys1:
                ax.plot([x0 + w0, x1], [yy0, yy1], color="#94A3B8", lw=0.62, alpha=0.72, zorder=1)

    def _fc_fan(x0: float, y0: float, w0: float, h0: float, x1: float, y1: float, w1: float, h1: float, k0: int = 4, k1: int = 4) -> None:
        ys0 = np.linspace(y0 + 1.0, y0 + h0 - 1.0, k0)
        ys1 = np.linspace(y1 + 1.0, y1 + h1 - 1.0, k1)
        for a in ys0:
            for b in ys1:
                ax.plot([x0 + w0, x1], [a, b], color="#94A3B8", lw=0.72, alpha=0.8, zorder=1)

    # Policy / Value 主干（512 > 256 > 128）
    p1 = (104.0, 70.0, 16.0, 12.0)
    p2 = (122.0, 71.0, 13.0, 10.0)
    p3 = (137.0, 72.0, 10.0, 8.0)
    v1 = (104.0, 50.0, 16.0, 12.0)
    v2 = (122.0, 51.0, 13.0, 10.0)
    v3 = (137.0, 52.0, 10.0, 8.0)

    ax.text(112.0, 85.0, "Policy MLP", ha="center", va="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax.text(112.0, 65.0, "Value MLP", ha="center", va="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    _draw_box(ax, *p1, "512", fc=PALETTE["mlp_policy"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *p2, "256", fc=PALETTE["mlp_policy"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *p3, "128", fc=PALETTE["mlp_policy"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *v1, "512", fc=PALETTE["mlp_value"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *v2, "256", fc=PALETTE["mlp_value"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *v3, "128", fc=PALETTE["mlp_value"], fontsize=FS_MAIN_TITLE)

    # concat -> policy/value 两条平行水平箭头
    _arrow(ax, (92.0, 79.0), (104.0, 76.0))
    _arrow(ax, (92.0, 60.0), (104.0, 56.0))

    _fc_mesh(*p1, *p2)
    _fc_mesh(*p2, *p3)
    _fc_mesh(*v1, *v2)
    _fc_mesh(*v2, *v3)
    # Actor heads：从 policy 128 对称连接到离散/连续两条 64->2
    d_box = (156.0, 78.0, 30.0, 14.0)
    c_box = (156.0, 60.0, 30.0, 14.0)
    d64 = (160.0, 81.0, 10.0, 8.0)
    d2 = (173.0, 81.0, 9.0, 8.0)
    c64 = (160.0, 63.0, 10.0, 8.0)
    c2 = (173.0, 63.0, 9.0, 8.0)

    ax.add_patch(Rectangle((d_box[0], d_box[1]), d_box[2], d_box[3], fc=PALETTE["head"], ec=PALETTE["stroke"], lw=1.2))
    ax.add_patch(Rectangle((c_box[0], c_box[1]), c_box[2], c_box[3], fc=PALETTE["head"], ec=PALETTE["stroke"], lw=1.2))
    ax.text(171.0, 91.0, "离散头", ha="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax.text(171.0, 73.0, "连续头", ha="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    _draw_box(ax, *d64, "64", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *d2, "2", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *c64, "64", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)
    _draw_box(ax, *c2, "2", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)

    _fc_fan(*p3, *d64, k0=4, k1=4)
    _fc_fan(*p3, *c64, k0=4, k1=4)
    _fc_fan(*d64, *d2, k0=4, k1=2)
    _fc_fan(*c64, *c2, k0=4, k1=2)

    # Critic head：代码为 128 -> 1（无 64）
    c1 = (169.0, 44.0, 9.0, 8.0)
    ax.add_patch(Rectangle((156.0, 40.0), 28.0, 16.0, fc=PALETTE["head"], ec=PALETTE["stroke"], lw=1.2))
    ax.text(170.0, 54.0, "Critic头", ha="center", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    _draw_box(ax, *c1, "1", fc=PALETTE["panel_bg"], fontsize=FS_MAIN_TITLE)
    _fc_fan(*v3, *c1, k0=4, k1=1)

    out = out_dir / "network_architecture.png"
    outs = _save_fig_png_svg(fig, out, dpi=300)
    plt.close(fig)
    return outs


def _draw_flatten_state_space(out_dir: Path, scene: Dict[str, np.ndarray]) -> Tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(24, 15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96, "状态空间展开（训练一致）", ha="center", va="center", fontsize=FS_MAIN_TITLE, fontweight="bold", color=PALETTE["text_main"])

    # 三层背景：改为不同色系高对比
    ax.add_patch(Rectangle((0, 64), 100, 36, fc="#EAF4FF", ec="none", zorder=0))  # cool blue
    ax.add_patch(Rectangle((0, 30), 100, 34, fc="#FFF1E6", ec="none", zorder=0))  # warm orange
    ax.add_patch(Rectangle((0, 0), 100, 30, fc="#EAF9F0", ec="none", zorder=0))   # green
    # 层级标题按要求移除，保留结构本身表达三层关系

    local_half = float(scene["local_size"] / 2.0)
    state_map0 = np.asarray(scene["state_map"][0], dtype=np.uint8)
    local_rot_disp = state_map0.T
    hist_l = np.asarray(scene["hist_local"], dtype=np.float32)
    path_l = np.asarray(scene["path_local"], dtype=np.float32)
    goal_l = np.asarray(scene["goal_local"], dtype=np.float32).reshape(2)
    vec = np.asarray(scene["state_vec"], dtype=np.float32).reshape(-1)
    vec_dim = int(vec.size)
    fused_dim = int((32 * 13 * 13) + vec_dim)
    # 第一层：四个子图
    panels = [
        (0.03, 0.675, 0.215, 0.230),
        (0.275, 0.675, 0.215, 0.230),
        (0.520, 0.675, 0.215, 0.230),
        (0.765, 0.675, 0.215, 0.230),
    ]
    p_axes = []
    for left, bottom, width, height in panels:
        pax = ax.inset_axes([left, bottom, width, height], transform=ax.transAxes)
        pax.set_facecolor(PALETTE["panel_bg"])
        for sp in pax.spines.values():
            sp.set_color(PALETTE["stroke"])
            sp.set_linewidth(1.0)
        p_axes.append(pax)

    ax1, ax2, ax3, ax4 = p_axes
    img_rgb = np.zeros((local_rot_disp.shape[0], local_rot_disp.shape[1], 3), dtype=np.float32)
    img_rgb[local_rot_disp > 0] = np.asarray(to_rgb(PALETTE["map_occ"]), dtype=np.float32)
    img_rgb[local_rot_disp == 0] = np.asarray(to_rgb(PALETTE["map_free"]), dtype=np.float32)
    ax1.imshow(img_rgb, origin="lower", extent=(-local_half, local_half, -local_half, local_half), zorder=1)
    ax1.set_title("A  state_map[0]", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax1.tick_params(labelsize=FS_MAIN_TITLE)
    ax1.set_aspect("equal")

    hist_plot = hist_l if hist_l.size > 0 else np.zeros((0, 2), dtype=np.float32)
    xlim2, ylim2 = _adaptive_limits_2d(
        np.vstack((hist_plot, np.asarray([[0.0, 0.0]], dtype=np.float32))) if len(hist_plot) > 0 else np.asarray([[0.0, 0.0]], dtype=np.float32),
        pad_frac=0.22,
        min_span=0.8,
    )
    s_hist = _adaptive_point_size(
        len(hist_plot),
        span_x=float(xlim2[1] - xlim2[0]),
        span_y=float(ylim2[1] - ylim2[0]),
        s_min=4.0,
        s_max=11.0,
    )
    if len(hist_plot) > 0:
        ax2.scatter(hist_plot[:, 0], hist_plot[:, 1], s=s_hist, c=PALETTE["hist"], edgecolors="none", alpha=0.95)
    ax2.scatter([0.0], [0.0], c=PALETTE["robot"], s=24, marker="s")
    ax2.set_xlim(*xlim2)
    ax2.set_ylim(*ylim2)
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.20)
    ax2.set_title("B  hist_local", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax2.tick_params(labelsize=FS_MAIN_TITLE)

    path_plot = path_l if path_l.size > 0 else np.zeros((0, 2), dtype=np.float32)
    xlim3, ylim3 = _adaptive_limits_2d(
        np.vstack((path_plot, np.asarray([[0.0, 0.0]], dtype=np.float32))) if len(path_plot) > 0 else np.asarray([[0.0, 0.0]], dtype=np.float32),
        pad_frac=0.22,
        min_span=0.8,
    )
    s_path = _adaptive_point_size(
        len(path_plot),
        span_x=float(xlim3[1] - xlim3[0]),
        span_y=float(ylim3[1] - ylim3[0]),
        s_min=1.0,
        s_max=3.4,
    )
    if len(path_plot) > 0:
        ax3.scatter(path_plot[:, 0], path_plot[:, 1], s=s_path, c=PALETTE["path"], edgecolors="none", alpha=0.92)
    ax3.scatter([0.0], [0.0], c=PALETTE["robot"], s=24, marker="s")
    ax3.set_xlim(*xlim3)
    ax3.set_ylim(*ylim3)
    ax3.set_aspect("equal")
    ax3.grid(alpha=0.20)
    ax3.set_title("C  path_local", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax3.tick_params(labelsize=FS_MAIN_TITLE)

    cone_apex = np.asarray(scene.get("intention_apex_local", np.asarray([0.0, 0.0], dtype=np.float32)), dtype=np.float32).reshape(2)
    cone_u = np.asarray(scene.get("intention_u_local", np.asarray([1.0, 0.0], dtype=np.float32)), dtype=np.float32).reshape(2)
    cone_v = np.asarray(scene.get("intention_v_local", np.asarray([0.0, 1.0], dtype=np.float32)), dtype=np.float32).reshape(2)
    cone_h = float(scene.get("intention_h", scene.get("policy_h", 0.0)))
    cone_r = float(scene.get("intention_r", scene.get("policy_r", 0.0)))
    nu = float(np.linalg.norm(cone_u))
    nv = float(np.linalg.norm(cone_v))
    cone_u = cone_u / max(1e-6, nu)
    cone_v = cone_v / max(1e-6, nv)
    p_left = cone_apex + cone_h * cone_u + cone_r * cone_v
    p_right = cone_apex + cone_h * cone_u - cone_r * cone_v
    tri = np.asarray([cone_apex, p_left, p_right], dtype=np.float32)
    ax4.add_patch(Polygon(tri, closed=True, fc=PALETTE["highlight_fill"], ec=PALETTE["highlight_edge"], lw=1.4, alpha=0.86, zorder=2))
    ax4.plot([cone_apex[0], (p_left[0] + p_right[0]) * 0.5], [cone_apex[1], (p_left[1] + p_right[1]) * 0.5], color=PALETTE["highlight_edge"], lw=1.2)
    ax4.scatter([goal_l[0]], [goal_l[1]], c=PALETTE["goal"], marker="*", s=90, zorder=3)
    ax4.scatter([0.0], [0.0], c=PALETTE["robot"], s=24, marker="s")
    ax4.set_xlim(-5.0, 5.0)
    ax4.set_ylim(-5.0, 5.0)
    ax4.set_aspect("equal")
    ax4.grid(alpha=0.20)
    ax4.set_title("D  goal + action", fontsize=FS_MAIN_TITLE, color=PALETTE["text_main"])
    ax4.tick_params(labelsize=FS_MAIN_TITLE)

    # 第二层：真实数据（统一比例，减少字量）
    map_txt = (
        f"state_map[0] {state_map0.shape}\n"
        f"[[{int(state_map0[0,0])},{int(state_map0[0,1])},...,{int(state_map0[0,-2])},{int(state_map0[0,-1])}],\n"
        f" ...,\n [{int(state_map0[-1,0])},{int(state_map0[-1,1])},...,{int(state_map0[-1,-2])},{int(state_map0[-1,-1])}]]"
    )
    hist_txt = (
        f"hist_local {hist_l.shape}\n"
        f"[[{hist_l[0,0]:.2f},{hist_l[0,1]:.2f}], ...,\n [{hist_l[-1,0]:.2f},{hist_l[-1,1]:.2f}]]"
    ) if hist_l.shape[0] > 0 else "hist_local (0,2)\n[]"
    path_txt = (
        f"path_local {path_l.shape}\n"
        f"[[{path_l[0,0]:.2f},{path_l[0,1]:.2f}], ...,\n [{path_l[-1,0]:.2f},{path_l[-1,1]:.2f}]]"
    ) if path_l.shape[0] > 0 else "path_local (0,2)\n[]"
    cone_txt = (
        "intention_domain\n"
        f"h={cone_h:.2f}, r={cone_r:.2f}\n"
        f"goal=[{goal_l[0]:.2f},{goal_l[1]:.2f}]"
    )
    panel_center_x = [100.0 * (p[0] + 0.5 * p[2]) for p in panels]
    data_w = 21.6
    data_h = 16.0
    data_boxes = [
        (panel_center_x[0] - 0.5 * data_w, 44.0, data_w, data_h, map_txt),
        (panel_center_x[1] - 0.5 * data_w, 44.0, data_w, data_h, hist_txt),
        (panel_center_x[2] - 0.5 * data_w, 44.0, data_w, data_h, path_txt),
        (panel_center_x[3] - 0.5 * data_w, 44.0, data_w, data_h, cone_txt),
    ]
    desc_texts = [
        "映射到 CNN输出",
        "映射到 γ_h 分段",
        "映射到 τ_r 分段",
        "映射到 goal/prev",
    ]
    desc_boxes = [
        (panel_center_x[0] - 0.5 * data_w, 34.0, data_w, 7.2, desc_texts[0]),
        (panel_center_x[1] - 0.5 * data_w, 34.0, data_w, 7.2, desc_texts[1]),
        (panel_center_x[2] - 0.5 * data_w, 34.0, data_w, 7.2, desc_texts[2]),
        (panel_center_x[3] - 0.5 * data_w, 34.0, data_w, 7.2, desc_texts[3]),
    ]
    data_colors = ["#E8F3FF", "#FFF6DB", "#ECE8FF", "#E9FAEC"]
    for (x, y, w, h, txt), fc in zip(data_boxes, data_colors):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=PALETTE["stroke"], lw=1.0, zorder=0.2))
        ax.text(
            x + 0.6,
            y + h - 0.6,
            txt,
            ha="left",
            va="top",
            fontsize=FS_MAIN_TITLE,
            family="monospace",
            color=PALETTE["text_main"],
            clip_on=True,
        )
    for x, y, w, h, txt in desc_boxes:
        _draw_box(ax, x, y, w, h, txt, fc="#DFF4EA", fontsize=FS_MAIN_TITLE)

    # 第三层：CNN输出 + vec_state 合并拼接为一个矩形
    cnn_out_dim = 32 * 13 * 13
    combined_segs = _concat_segments_for_display(scene)
    bar = _draw_segmented_state_bar(
        ax,
        x=4.0,
        y=9.0,
        w=92.0,
        h=14.0,
        segments=combined_segs,
        vertical=False,
        fontsize=FS_MAIN_TITLE,
        show_labels=True,
        edgecolor=PALETTE["stroke"],
        linewidth=1.0,
    )
    centers = list(bar["centers"])
    ax.text(
        2.2,
        2.1,
        f"concat=({fused_dim},)  [5408 + 2 + {hist_l.shape[0]*2} + {path_l.shape[0]*2} + 1]",
        fontsize=FS_MAIN_TITLE,
        color=PALETTE["text_muted"],
    )

    # 链路箭头：第一层图 -> 第二层数据 -> 描述 -> 第三层片段
    panel_bottom_y = [100.0 * p[1] for p in panels]
    data_top_y = [d[1] + d[3] for d in data_boxes]
    data_center_x = [d[0] + 0.5 * d[2] for d in data_boxes]
    desc_top_y = [d[1] + d[3] for d in desc_boxes]
    desc_bottom_y = [d[1] for d in desc_boxes]
    desc_center_x = [d[0] + 0.5 * d[2] for d in desc_boxes]
    third_edge_y = 23.0  # 第三层拼接条上边缘（y=9+h=23）
    target_pts = [
        (float(centers[0][0]), third_edge_y),  # CNN输出边缘
        (float(centers[2][0]), third_edge_y),  # γ_h边缘
        (float(centers[3][0]), third_edge_y),  # τ_r边缘
        (float(centers[1][0]), third_edge_y),  # goal边缘
    ]
    for i in range(4):
        _arrow(ax, (panel_center_x[i], panel_bottom_y[i]), (data_center_x[i], data_top_y[i]), lw=1.0)
        _arrow(ax, (data_center_x[i], data_boxes[i][1]), (desc_center_x[i], desc_top_y[i]), lw=1.0)
        _arrow(ax, (desc_center_x[i], desc_bottom_y[i]), target_pts[i], lw=1.0)
    # D 额外指向 prev_action 片段
    _arrow(ax, (desc_center_x[3], desc_bottom_y[3]), (float(centers[4][0]), third_edge_y), lw=0.9)

    out = out_dir / "flatten_state_space.png"
    outs = _save_fig_png_svg(fig, out, dpi=300)
    plt.close(fig)
    return outs


def _draw_map_coordinate_rotation(out_dir: Path, scene: Dict[str, np.ndarray]) -> Tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(24, 12))
    ax_w, ax_r = axes
    fig.suptitle("地图旋转示意（训练一致）", fontsize=FS_MAIN_TITLE, fontweight="bold", color=PALETTE["text_main"])
    fig.subplots_adjust(bottom=0.22, wspace=0.18)

    map_size = float(scene["map_size"])
    half_map = map_size / 2.0
    extent = (-half_map, half_map, -half_map, half_map)
    robot = scene["robot"]
    goal = scene["goal"]
    yaw = float(scene["yaw"])
    hist = scene["hist"]
    path = scene["path"]
    robot_exec = np.asarray(scene.get("robot_exec", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    human_exec = np.asarray(scene.get("human_exec", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    local_half = float(scene["local_size"] / 2.0)
    square = scene["local_square_world"]
    square_rot = scene["local_square_rot_world"]
    overlap_world = scene["local_overlap_world"]

    # ------- 左图：旋转前（世界坐标） -------
    ax_w.set_title("旋转前", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    ax_w.imshow(scene["map_disp"], cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1, zorder=1)
    ax_w.set_xlim(-half_map, half_map)
    ax_w.set_ylim(-half_map, half_map)
    ax_w.set_aspect("equal")
    ax_w.grid(alpha=0.2)
    ax_w.set_xlabel("x / m", fontsize=FS_MAIN_TITLE)
    ax_w.set_ylabel("y / m", fontsize=FS_MAIN_TITLE)
    ax_w.tick_params(labelsize=FS_MAIN_TITLE)

    # 局部窗口（高亮）+ 外部半透明灰色蒙版
    _overlay_outside_mask(
        ax_w,
        square,
        (-half_map, half_map),
        (-half_map, half_map),
        alpha=0.45,
        gray=float(np.mean(to_rgb(PALETTE["mask_gray"]))),
        grid_n=460,
    )
    ax_w.add_patch(Polygon(square, closed=True, fc=PALETTE["highlight_fill"], ec="none", alpha=0.15, zorder=4))
    ax_w.add_patch(Polygon(square, closed=True, fill=False, ec=PALETTE["highlight_edge"], lw=1.8, zorder=6))

    if len(human_exec) > 1:
        ax_w.plot(human_exec[:, 0], human_exec[:, 1], color=PALETTE["human"], lw=2.0, label="human", zorder=7)
    if len(robot_exec) > 1:
        ax_w.plot(robot_exec[:, 0], robot_exec[:, 1], color=PALETTE["robot"], lw=2.0, label="robot", zorder=7)
    ax_w.plot(hist[:, 0], hist[:, 1], color=PALETTE["hist"], lw=1.6, alpha=0.7, label="γ_h", zorder=7)
    ax_w.plot(path[:, 0], path[:, 1], color=PALETTE["path"], lw=1.8, alpha=0.8, label="τ_r", zorder=7)
    ax_w.scatter([robot[0]], [robot[1]], c=PALETTE["robot"], s=70, zorder=8, label="r")
    ax_w.scatter([goal[0]], [goal[1]], c=PALETTE["goal"], marker="*", s=130, zorder=8, label="g")
    ax_w.arrow(robot[0], robot[1], 0.9 * np.cos(yaw), 0.9 * np.sin(yaw), width=0.03, color=PALETTE["text_main"], zorder=8)
    # 图内不再放大段文字图例，统一放到底部图注/图例框

    # ------- 右图：旋转后（同图同位姿） -------
    ax_r.set_title("旋转后", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    ax_r.imshow(scene["map_disp_rot"], cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1, zorder=1)
    ax_r.set_xlim(-half_map, half_map)
    ax_r.set_ylim(-half_map, half_map)
    ax_r.set_aspect("equal")
    ax_r.grid(alpha=0.2)
    ax_r.set_xlabel("x / m", fontsize=FS_MAIN_TITLE)
    ax_r.set_ylabel("y / m", fontsize=FS_MAIN_TITLE)
    ax_r.tick_params(labelsize=FS_MAIN_TITLE)

    # 先遮罩局部框外，再遮罩“方框-真实重叠区”得到四角灰色蒙版
    _overlay_outside_mask(
        ax_r,
        square,
        (-half_map, half_map),
        (-half_map, half_map),
        alpha=0.45,
        gray=float(np.mean(to_rgb(PALETTE["mask_gray"]))),
        grid_n=460,
    )
    _overlay_mask_between_polygons(
        ax_r,
        outer_poly_xy=square,
        inner_poly_xy=overlap_world,
        xlim=(float(robot[0] - local_half), float(robot[0] + local_half)),
        ylim=(float(robot[1] - local_half), float(robot[1] + local_half)),
        alpha=0.58,
        gray=float(np.mean(to_rgb(PALETTE["mask_gray"]))),
        grid_n=360,
    )
    rot_fill = "#E0F7FA"
    rot_edge = "#0284C7"   # 旋转后（蓝）
    pre_edge = PALETTE["highlight_edge"]  # 旋转前（与左图框同色）
    ax_r.add_patch(Polygon(overlap_world, closed=True, fc=rot_fill, ec="none", alpha=0.24, zorder=4))
    ax_r.add_patch(Polygon(overlap_world, closed=True, fill=False, ec=rot_edge, lw=1.8, zorder=7))
    # 右图方框内斜线（旋转前局部地图框）用与左图同色的黄色实线
    ax_r.add_patch(Polygon(square_rot, closed=True, fill=False, ec=pre_edge, lw=2.2, ls="-", zorder=8))
    # 旋转后局部地图框（蓝色实线）
    ax_r.add_patch(Polygon(square, closed=True, fill=False, ec=rot_edge, lw=1.2, ls="-", zorder=6))

    hist_rot = scene["hist_rot_world"]
    path_rot = scene["path_rot_world"]
    goal_rot = scene["goal_rot_world"]
    robot_exec_rot = np.asarray(scene.get("robot_exec_rot_world", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    human_exec_rot = np.asarray(scene.get("human_exec_rot_world", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)

    if len(human_exec_rot) > 1:
        ax_r.plot(human_exec_rot[:, 0], human_exec_rot[:, 1], color=PALETTE["human"], lw=2.0, label="human", zorder=7)
    if len(robot_exec_rot) > 1:
        ax_r.plot(robot_exec_rot[:, 0], robot_exec_rot[:, 1], color=PALETTE["robot"], lw=2.0, label="robot", zorder=7)
    ax_r.plot(hist_rot[:, 0], hist_rot[:, 1], color=PALETTE["hist"], lw=1.6, alpha=0.7, label="γ_h", zorder=7)
    ax_r.plot(path_rot[:, 0], path_rot[:, 1], color=PALETTE["path"], lw=1.8, alpha=0.8, label="τ_r", zorder=7)
    ax_r.scatter([robot[0]], [robot[1]], c=PALETTE["robot"], s=70, zorder=8, label="r")
    ax_r.scatter([goal_rot[0]], [goal_rot[1]], c=PALETTE["goal"], marker="*", s=130, zorder=8, label="g")
    # 旋转后口径：整幅场景做 R(-yaw) 后，机器人朝向应对齐 +x 方向（而非保持原 yaw）。
    yaw_r = 0.0
    ax_r.arrow(robot[0], robot[1], 0.9 * np.cos(yaw_r), 0.9 * np.sin(yaw_r), width=0.03, color=PALETTE["text_main"], zorder=8)
    # 底部图注/图例：放在你指定的图注位置
    legend_handles = [
        Line2D([0], [0], color=PALETTE["human"], lw=3.0, label="human_ref executed"),
        Line2D([0], [0], color=PALETTE["robot"], lw=3.0, label="robot executed"),
        Line2D([0], [0], color=PALETTE["hist"], lw=3.0, label="γ_h from state_vec"),
        Line2D([0], [0], color=PALETTE["path"], lw=3.0, label="τ_r from state_vec"),
        Line2D([0], [0], marker="o", markersize=10, linestyle="None", color=PALETTE["robot"], label="robot"),
        Line2D([0], [0], marker="*", markersize=14, linestyle="None", color=PALETTE["goal"], label="goal from state_vec"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        frameon=True,
        fontsize=FS_MAIN_TITLE,
        borderpad=0.6,
        labelspacing=0.6,
        columnspacing=1.4,
    )

    out = out_dir / "map_coordinate_rotation.png"
    outs = _save_fig_png_svg(fig, out, dpi=300)
    plt.close(fig)
    return outs


def _draw_training_input_state(out_dir: Path, scene: Dict[str, np.ndarray]) -> Tuple[Path, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(24, 14))
    ax_ctx, ax_map = axes[0]
    ax_local, ax_meta = axes[1]
    fig.suptitle("真实训练输入状态（SharedEnv + 当前Checkpoint策略）", fontsize=FS_MAIN_TITLE, fontweight="bold", color=PALETTE["text_main"])

    map_size = float(scene["map_size"])
    half_map = map_size / 2.0
    extent = (-half_map, half_map, -half_map, half_map)
    robot = np.asarray(scene["robot"], dtype=np.float32)
    goal_t = np.asarray(scene["goal_template"], dtype=np.float32)
    goal_s = np.asarray(scene["goal"], dtype=np.float32)
    yaw = float(scene["yaw"])
    human = np.asarray(scene["human"], dtype=np.float32)
    human_exec = np.asarray(scene.get("human_exec", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    robot_exec = np.asarray(scene.get("robot_exec", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    hist_w = np.asarray(scene["hist"], dtype=np.float32)
    path_in = np.asarray(scene["path"], dtype=np.float32)
    path_full = np.asarray(scene["path_full"], dtype=np.float32)
    square = np.asarray(scene["local_square_world"], dtype=np.float32)
    # For world-display comparison with subplot B (which is shown after display-space
    # transform), use +yaw-rotated local square support in world coordinates.
    local_half = float(scene["local_size"]) * 0.5
    square_rot_world_display = _rotate_points(square, robot, +yaw)
    overlap = _convex_polygon_intersection(square, square_rot_world_display)

    # A. 世界上下文（不旋转，用于真实场景展示）
    ax_ctx.set_title("A) 世界上下文（训练场景）", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    ax_ctx.imshow(scene["map_disp"], cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1, zorder=1)
    ax_ctx.set_xlim(-half_map, half_map)
    ax_ctx.set_ylim(-half_map, half_map)
    ax_ctx.set_aspect("equal")
    ax_ctx.grid(alpha=0.2)
    _overlay_outside_mask(
        ax_ctx,
        square,
        (-half_map, half_map),
        (-half_map, half_map),
        alpha=0.35,
        gray=float(np.mean(to_rgb(PALETTE["mask_gray"]))),
        grid_n=360,
    )
    _overlay_mask_between_polygons(
        ax_ctx,
        outer_poly_xy=square,
        inner_poly_xy=overlap,
        xlim=(float(robot[0] - float(scene["local_size"]) * 0.5), float(robot[0] + float(scene["local_size"]) * 0.5)),
        ylim=(float(robot[1] - float(scene["local_size"]) * 0.5), float(robot[1] + float(scene["local_size"]) * 0.5)),
        alpha=0.48,
        gray=float(np.mean(to_rgb(PALETTE["mask_gray"]))),
        grid_n=300,
    )
    ax_ctx.add_patch(Polygon(overlap, closed=True, fc=PALETTE["highlight_fill"], ec="none", alpha=0.18, zorder=4))
    ax_ctx.add_patch(Polygon(overlap, closed=True, fill=False, ec=PALETTE["highlight_edge"], lw=1.5, zorder=6))

    if len(human) > 1:
        ax_ctx.plot(human[:, 0], human[:, 1], color=PALETTE["human"], lw=1.2, alpha=0.35, label="human_traj template")
    if len(human_exec) > 1:
        ax_ctx.plot(human_exec[:, 0], human_exec[:, 1], color=PALETTE["human"], lw=2.0, alpha=0.9, label="human_ref executed")
    if len(robot_exec) > 1:
        ax_ctx.plot(robot_exec[:, 0], robot_exec[:, 1], color=PALETTE["robot"], lw=2.0, alpha=0.9, label="robot executed")
    if len(path_full) > 1:
        ax_ctx.plot(path_full[:, 0], path_full[:, 1], color=PALETTE["path"], lw=1.1, alpha=0.35, ls="--", label="robot_path current")
    if len(path_in) > 1:
        ax_ctx.plot(path_in[:, 0], path_in[:, 1], color=PALETTE["path"], lw=2.0, label="τ_r from state_vec")
    if len(hist_w) > 1:
        ax_ctx.plot(hist_w[:, 0], hist_w[:, 1], color=PALETTE["hist"], lw=2.0, label="γ_h from state_vec")
    ax_ctx.scatter([robot[0]], [robot[1]], c=PALETTE["robot"], s=60, zorder=8, label="robot")
    ax_ctx.scatter([goal_t[0]], [goal_t[1]], c=PALETTE["goal"], marker="*", s=120, zorder=8, label="goal template")
    ax_ctx.scatter([goal_s[0]], [goal_s[1]], c=PALETTE["highlight_edge"], marker="x", s=55, zorder=8, label="goal from state_vec")
    ax_ctx.arrow(robot[0], robot[1], 0.85 * np.cos(yaw), 0.85 * np.sin(yaw), width=0.03, color=PALETTE["text_main"], zorder=8)
    ax_ctx.text(robot[0] + 0.7 * np.cos(yaw) + 0.05, robot[1] + 0.7 * np.sin(yaw) + 0.05, "yaw", fontsize=FS_MAIN_TITLE)
    ax_ctx.set_xlabel("x / m", fontsize=FS_MAIN_TITLE)
    ax_ctx.set_ylabel("y / m", fontsize=FS_MAIN_TITLE)
    ax_ctx.tick_params(labelsize=FS_MAIN_TITLE)
    ax_ctx.legend(loc="lower right", fontsize=FS_MAIN_TITLE, frameon=True)

    # B. CNN输入（真实 state_map[0]）
    local_rot = np.asarray(scene["state_map"][0], dtype=np.uint8)
    local_img = np.zeros((local_rot.shape[1], local_rot.shape[0], 3), dtype=np.float32)
    local_img[local_rot.T > 0] = np.asarray(to_rgb(PALETTE["map_occ"]), dtype=np.float32)
    local_img[local_rot.T == 0] = np.asarray(to_rgb(PALETTE["map_free"]), dtype=np.float32)
    ax_map.set_title(f"B) CNN输入 state_map[0] | shape={tuple(scene['state_map'].shape)}", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    ax_map.imshow(local_img, origin="lower")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.text(
        0.02,
        0.02,
        f"dtype={scene['state_map'].dtype}\nlocal_grid={local_rot.shape[0]}",
        transform=ax_map.transAxes,
        fontsize=FS_MAIN_TITLE,
        color=PALETTE["text_main"],
        bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["panel_bg"], ec="#d1d5db", alpha=0.9),
    )

    # C. 向量状态中的局部几何（goal/hist/path）
    hist_l = np.asarray(scene["hist_local"], dtype=np.float32)
    path_l = np.asarray(scene["path_local"], dtype=np.float32)
    goal_l = np.asarray(scene["goal_local"], dtype=np.float32)
    ax_local.set_title("C) state_vec局部几何分量", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    max_abs = float(
        max(
            2.8,
            np.max(np.abs(hist_l)) if hist_l.size > 0 else 0.0,
            np.max(np.abs(path_l)) if path_l.size > 0 else 0.0,
            np.max(np.abs(goal_l)) if goal_l.size > 0 else 0.0,
        )
    )
    lim = min(max_abs * 1.12, 6.0)
    span_local = 2.0 * float(lim)
    s_hist_l = _adaptive_point_size(len(hist_l), span_local, span_local, s_min=4.0, s_max=10.0)
    s_path_l = _adaptive_point_size(len(path_l), span_local, span_local, s_min=1.0, s_max=3.2)
    if len(hist_l) > 0:
        ax_local.scatter(hist_l[:, 0], hist_l[:, 1], c=PALETTE["hist"], s=s_hist_l, edgecolors="none", alpha=0.95, label=f"γ_h ({len(hist_l)}x2)")
    if len(path_l) > 0:
        ax_local.scatter(path_l[:, 0], path_l[:, 1], c=PALETTE["path"], s=s_path_l, edgecolors="none", alpha=0.92, label=f"τ_r ({len(path_l)}x2)")
    ax_local.scatter([0.0], [0.0], c=PALETTE["robot"], s=45, label="robot origin")
    ax_local.scatter([goal_l[0]], [goal_l[1]], c=PALETTE["goal"], marker="*", s=100, label="goal_local")
    ax_local.axhline(0.0, color="#9ca3af", lw=0.8)
    ax_local.axvline(0.0, color="#9ca3af", lw=0.8)
    ax_local.set_xlim(-lim, lim)
    ax_local.set_ylim(-lim, lim)
    ax_local.set_aspect("equal")
    ax_local.grid(alpha=0.25)
    ax_local.set_xlabel("x_local / m", fontsize=FS_MAIN_TITLE)
    ax_local.set_ylabel("y_local / m", fontsize=FS_MAIN_TITLE)
    ax_local.tick_params(labelsize=FS_MAIN_TITLE)
    ax_local.legend(loc="lower right", fontsize=FS_MAIN_TITLE, frameon=True)

    # D. 向量拼接与元信息（checkpoint / policy / replan）
    ax_meta.set_title("D) state_vec拼接结构与运行元信息", color=PALETTE["text_main"], fontsize=FS_MAIN_TITLE)
    ax_meta.set_xlim(0, 100)
    ax_meta.set_ylim(0, 100)
    ax_meta.axis("off")
    H_h = int(len(hist_l))
    H_r = int(len(path_l))
    segs = [
        ("goal\n2", 2, PALETTE["seg_goal"]),
        (f"γ_h\n{H_h*2}", max(1, H_h * 2), PALETTE["seg_hist"]),
        (f"τ_r\n{H_r*2}", max(1, H_r * 2), PALETTE["seg_path"]),
        ("prev\n1", 1, PALETTE["seg_prev"]),
    ]
    _draw_segmented_state_bar(
        ax_meta,
        x=6,
        y=62,
        w=88,
        h=14,
        segments=segs,
        vertical=False,
        fontsize=FS_MAIN_TITLE,
        show_labels=True,
    )
    vec = np.asarray(scene["state_vec"], dtype=np.float32).reshape(-1)
    prev_action = float(vec[-1]) if vec.size > 0 else 0.0
    meta_lines = [
        f"step={int(scene.get('checkpoint_step', -1))}, frame={int(scene.get('sample_frame', -1))}",
        f"yaw={float(scene.get('yaw_deg360', 0.0)):.1f}, err={float(scene.get('follow_err_mean', 0.0)):.3f}m",
        f"action d={int(scene.get('policy_action_d', 0))}, h={float(scene.get('policy_h', 0.0)):.2f}, r={float(scene.get('policy_r', 0.0)):.2f}",
        f"can={int(scene.get('can_replan', 0))}, trig={int(scene.get('triggered', 0))}, prev={prev_action:.2f}",
    ]
    ax_meta.text(
        6,
        52,
        "\n".join(meta_lines),
        fontsize=FS_MAIN_TITLE,
        va="top",
        color=PALETTE["text_main"],
        bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["panel_bg"], ec="#d1d5db", alpha=0.95),
    )
    ax_meta.text(6, 8, "说明：输入来自真实决策时刻 state_map/state_vec。", fontsize=FS_MAIN_TITLE, color=PALETTE["text_muted"])

    out = out_dir / "training_input_state.png"
    outs = _save_fig_png_svg(fig, out, dpi=300)
    plt.close(fig)
    return outs


def _write_palette_markdown(out_dir: Path) -> Path:
    md = out_dir / "PLOT_COLOR_STYLE.md"
    text = f"""# 科研绘图配色规范（subtrain3/thesis）

本项目四张示意图统一采用高对比、打印友好的科学配色，避免弱对比与语义漂移。

## 基础色

| 语义 | 色值 |
|---|---|
| 顶层背景 `bg_top` | `{PALETTE["bg_top"]}` |
| 中层背景 `bg_mid` | `{PALETTE["bg_mid"]}` |
| 底层背景 `bg_bottom` | `{PALETTE["bg_bottom"]}` |
| 主文本 `text_main` | `{PALETTE["text_main"]}` |
| 次文本 `text_muted` | `{PALETTE["text_muted"]}` |
| 描边 `stroke` | `{PALETTE["stroke"]}` |

## 地图与掩膜

| 语义 | 色值 |
|---|---|
| 障碍 `map_occ` | `{PALETTE["map_occ"]}` |
| 自由空间 `map_free` | `{PALETTE["map_free"]}` |
| 灰色蒙版 `mask_gray` | `{PALETTE["mask_gray"]}` |
| 高亮填充 `highlight_fill` | `{PALETTE["highlight_fill"]}` |
| 高亮边界 `highlight_edge` | `{PALETTE["highlight_edge"]}` |

## 轨迹语义

| 语义 | 色值 |
|---|---|
| `hist` (γ_h) | `{PALETTE["hist"]}` |
| `path` (τ_r) | `{PALETTE["path"]}` |
| `human` | `{PALETTE["human"]}` |
| `robot` | `{PALETTE["robot"]}` |
| `goal` | `{PALETTE["goal"]}` |

## 向量状态段颜色（图1第三层与图3拼接块统一）

| 分段 | 色值 |
|---|---|
| `goal_local` | `{PALETTE["seg_goal"]}` |
| `γ_h` | `{PALETTE["seg_hist"]}` |
| `τ_r` | `{PALETTE["seg_path"]}` |
| `prev_action` | `{PALETTE["seg_prev"]}` |

## 使用规则

1. 同一语义在所有图中颜色保持一致，不跨图换色。
2. 轨迹图优先使用点采样可视化（非曲线拟合）保证数据真实性。
3. 旋转图中局部高亮统一使用 `highlight_fill/highlight_edge`，四角统一灰色蒙版。
"""
    md.write_text(text, encoding="utf-8")
    return md


def main() -> None:
    global _EXPORT_VSDX, _EXPORT_VSDX_HYBRID_EDITABLE, _VSDX_WARN_PRINTED, _VSDX_HYBRID_WARN_PRINTED, _EXPORT_WIN_VSDX_RAW
    parser = argparse.ArgumentParser(description="Generate thesis figures (PNG/SVG by default).")
    parser.add_argument(
        "--export-vsdx",
        action="store_true",
        help="尝试额外导出 VSDX（由 SVG 转换，可能与 PNG/SVG 不完全一致）",
    )
    parser.add_argument(
        "--export-vsdx-hybrid-editable",
        action="store_true",
        help="导出可编辑混合 VSDX：PNG 背景 + 可编辑文本/框覆盖层（优先级高于 --export-vsdx）",
    )
    parser.add_argument(
        "--no-export-win-raw",
        action="store_true",
        help="关闭 Windows 可编辑 VSDX 原始数据导出（默认开启，会输出 win_raw_data/*.raw.json + *.raw.npz）",
    )
    args = parser.parse_args()
    _EXPORT_VSDX_HYBRID_EDITABLE = bool(args.export_vsdx_hybrid_editable)
    _EXPORT_VSDX = bool(args.export_vsdx and (not _EXPORT_VSDX_HYBRID_EDITABLE))
    _EXPORT_WIN_VSDX_RAW = not bool(args.no_export_win_raw)

    _setup_zh_font()
    out_dir = _output_dir()
    style_md = _write_palette_markdown(out_dir)
    if _EXPORT_VSDX_HYBRID_EDITABLE:
        print("[vsdx] 已启用可编辑混合模式：PNG 背景 + 可编辑文本/框覆盖层。")
        print("Hybrid VSDX: embedded PNG + editable text/frames overlay; visual fine-tuning in Visio may still be needed.")
        _VSDX_HYBRID_WARN_PRINTED = True
    elif _EXPORT_VSDX:
        print("[vsdx] 已启用：将在每张图保存 SVG 后尝试转换 VSDX。")
        print("VSDX is converted from SVG and may not be visually identical to PNG/SVG.")
        _VSDX_WARN_PRINTED = True
    else:
        print("[vsdx] 默认关闭（PNG/SVG 为权威输出）；如需尝试转换请加 --export-vsdx。")
    if _EXPORT_WIN_VSDX_RAW:
        print("[win-raw] 已启用：输出原始绘图数据（非 SVG 转换），用于 Windows/pywin32 生成可编辑 VSDX。")
    else:
        print("[win-raw] 已关闭。")
    scene = _load_real_scene()
    print(
        f"scene yaw_deg360={float(scene.get('yaw_deg360', 0.0)):.2f}, "
        f"in_pref_bin={int(scene.get('yaw_pref_bin', 0))}, "
        f"sample_frame={int(scene.get('sample_frame', -1))}"
    )
    outs: List[Path] = []
    outs.extend(list(_draw_network_architecture(out_dir, scene)))
    outs.extend(list(_draw_flatten_state_space(out_dir, scene)))
    outs.extend(list(_draw_map_coordinate_rotation(out_dir, scene)))
    outs.extend(list(_draw_training_input_state(out_dir, scene)))
    outs.append(style_md)
    print("已生成图像：")
    for p in outs:
        print(p)


if __name__ == "__main__":
    main()
