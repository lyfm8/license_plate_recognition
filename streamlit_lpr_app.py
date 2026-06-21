# -*- coding: utf-8 -*-
"""
Streamlit demo nhận diện biển số xe Việt Nam:
Ảnh xe -> XLAS detect -> EfficientDet-D0 -> crop -> XLAS crop -> ABINet/MMOCR -> text biển số.

Cách chạy:
1) Đặt 3 file cùng thư mục:
   - streamlit_lpr_app.py
   - model_best.pth.tar
   - abinet_ocr_best_clean.pth
2) Cài thư viện:
   pip install streamlit opencv-python pillow numpy torch torchvision effdet timm mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 mmocr==1.0.1
3) Chạy:
   streamlit run streamlit_lpr_app.py

Ghi chú:
- App sẽ tự dùng CUDA nếu máy có GPU, không có thì chạy CPU.
- XLAS được áp dụng 2 lần theo yêu cầu:
  (1) trước khi đưa ảnh vào detector,
  (2) sau khi crop biển số, trước khi đưa vào OCR.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image


# ============================================================
# CẤU HÌNH MẶC ĐỊNH
# ============================================================
APP_DIR = Path(__file__).resolve().parent
DEFAULT_DETECT_CKPT = APP_DIR / "van" / "best_model_EfficientDet.pth.tar"
DEFAULT_OCR_CKPT = APP_DIR / "van" / "abinet_ocr_best_clean.pth"

DETECT_MODEL_NAME = "tf_efficientdet_d0"
NUM_CLASSES = 1
DEFAULT_DETECT_SCORE_THR = 0.30
DEFAULT_NMS_IOU_THR = 0.45
DEFAULT_CROP_PAD_RATIO = 0.06

# ABINet/MMOCR theo checkpoint clean của bạn.
DEFAULT_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ABINET_MAX_SEQ_LEN = 26
OCR_IMG_W = 128
OCR_IMG_H = 32
PAD_COLOR = 127

IMAGE_EXTS = ["png", "jpg", "jpeg", "bmp", "webp"]


# ============================================================
# TIỆN ÍCH CƠ BẢN
# ============================================================
def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    """Load checkpoint tạo từ notebook cũ/new PyTorch.

    PyTorch 2.6+ đổi mặc định weights_only=True nên checkpoint có argparse.Namespace
    có thể bị chặn. Ở đây dùng weights_only=False vì đây là checkpoint bạn tự train.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def normalize_plate_text(text: str) -> str:
    text = str(text).strip().upper()
    text = re.sub(r"[^0-9A-Z]", "", text)
    return text


def format_plate_vn(text: str) -> str:
    """Format nhẹ để nhìn đẹp hơn; vẫn giữ bản raw làm kết quả chính."""
    s = normalize_plate_text(text)
    if len(s) <= 4:
        return s

    # Ví dụ: 51F12345 -> 51F-12345 ; 51F123456 -> 51F-123.456
    if len(s) >= 7 and s[:2].isdigit():
        prefix = s[:3]
        rest = s[3:]
        if len(rest) > 5:
            return f"{prefix}-{rest[:3]}.{rest[3:]}"
        return f"{prefix}-{rest}"

    return s


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def clamp_box_xyxy(box: Sequence[float], w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(0.0, min(float(w - 1), x2))
    y2 = max(0.0, min(float(h - 1), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def expand_box_xyxy(box: Sequence[float], w: int, h: int, pad_ratio: float) -> List[float]:
    x1, y1, x2, y2 = clamp_box_xyxy(box, w, h)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(pad_ratio)
    py = bh * float(pad_ratio)
    return clamp_box_xyxy([x1 - px, y1 - py, x2 + px, y2 + py], w, h)


def crop_xyxy(img_bgr: np.ndarray, box: Sequence[float], pad_ratio: float = 0.0) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = expand_box_xyxy(box, w, h, pad_ratio)
    x1i, y1i, x2i, y2i = [int(round(v)) for v in [x1, y1, x2, y2]]
    x2i = max(x1i + 1, x2i)
    y2i = max(y1i + 1, y2i)
    return img_bgr[y1i:y2i, x1i:x2i].copy()


# ============================================================
# XLAS TIỀN XỬ LÝ
# ============================================================
def _percentile_normalize_bgr(img_bgr: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    out = img_bgr.astype(np.float32)
    for c in range(3):
        lo = np.percentile(out[:, :, c], low)
        hi = np.percentile(out[:, :, c], high)
        if hi <= lo + 1e-6:
            continue
        out[:, :, c] = (out[:, :, c] - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def _clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def _unsharp_mask(img_bgr: np.ndarray, amount: float = 0.35, sigma: float = 1.0) -> np.ndarray:
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)


def xlas_preprocess_for_detect(img_bgr: np.ndarray) -> np.ndarray:
    """XLAS trước detect: tăng tương phản nhẹ, giảm nhiễu nhẹ, không đổi kích thước ảnh."""
    x = img_bgr.copy()
    x = _clahe_lab(x, clip_limit=1.8, tile_grid_size=(8, 8))
    x = cv2.bilateralFilter(x, d=5, sigmaColor=35, sigmaSpace=35)
    x = _percentile_normalize_bgr(x, low=0.5, high=99.5)
    return x


def xlas_preprocess_for_ocr(crop_bgr: np.ndarray) -> np.ndarray:
    """XLAS sau crop: làm rõ vùng biển số trước khi resize 128x32 cho ABINet."""
    x = crop_bgr.copy()
    x = _clahe_lab(x, clip_limit=2.2, tile_grid_size=(4, 4))
    x = cv2.bilateralFilter(x, d=3, sigmaColor=25, sigmaSpace=25)
    x = _unsharp_mask(x, amount=0.30, sigma=1.0)
    x = _percentile_normalize_bgr(x, low=1.0, high=99.0)
    return x


def resize_ocr_direct(crop_bgr: np.ndarray, w: int = OCR_IMG_W, h: int = OCR_IMG_H) -> np.ndarray:
    return cv2.resize(crop_bgr, (int(w), int(h)), interpolation=cv2.INTER_LINEAR)


def resize_ocr_letterbox(crop_bgr: np.ndarray, w: int = OCR_IMG_W, h: int = OCR_IMG_H, pad: int = PAD_COLOR) -> np.ndarray:
    """Tùy chọn giữ tỉ lệ; mặc định app dùng direct resize để giống pipeline MMOCR Resize(128,32)."""
    ih, iw = crop_bgr.shape[:2]
    if ih <= 0 or iw <= 0:
        return np.full((h, w, 3), pad, dtype=np.uint8)
    scale = min(w / float(iw), h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), pad, dtype=np.uint8)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


# ============================================================
# DETECTOR: EFFICIENTDET-D0
# ============================================================
def _state_dict_variants(sd: Dict[str, torch.Tensor]) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    variants = []
    variants.append(("raw", sd))

    def strip_prefix(prefix: str) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in sd.items():
            out[k[len(prefix):] if k.startswith(prefix) else k] = v
        return out

    variants.append(("strip_module", strip_prefix("module.")))
    variants.append(("strip_model", strip_prefix("model.")))
    variants.append(("strip_module_model", {k.replace("module.model.", "", 1) if k.startswith("module.model.") else k: v for k, v in sd.items()}))
    return variants


def _load_effdet_checkpoint_flexible(model: torch.nn.Module, ckpt_path: Path) -> Dict[str, Any]:
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(sd, dict):
        raise RuntimeError("Checkpoint detect không có state_dict hợp lệ.")

    targets = [("bench", model)]
    if hasattr(model, "model"):
        targets.append(("inner_model", model.model))

    best = None
    for target_name, target in targets:
        for variant_name, variant in _state_dict_variants(sd):
            try:
                result = target.load_state_dict(variant, strict=False)
                missing = list(getattr(result, "missing_keys", []))
                unexpected = list(getattr(result, "unexpected_keys", []))
                score = len(missing) + len(unexpected)
                item = (score, target_name, variant_name, missing, unexpected, target, variant)
                if best is None or score < best[0]:
                    best = item
            except Exception:
                continue

    if best is None:
        raise RuntimeError("Không load được checkpoint detect vào EfficientDet.")

    score, target_name, variant_name, missing, unexpected, target, variant = best
    target.load_state_dict(variant, strict=False)
    meta = {
        "target": target_name,
        "variant": variant_name,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }
    if isinstance(ckpt, dict):
        meta.update({
            "epoch": ckpt.get("epoch"),
            "arch": ckpt.get("arch"),
            "metric": float(ckpt.get("metric")) if torch.is_tensor(ckpt.get("metric")) else ckpt.get("metric"),
        })
    return meta


def _get_effdet_input_size(model: torch.nn.Module, default_size: int = 512) -> Tuple[int, int]:
    cfg = getattr(model, "config", None)
    if cfg is None and hasattr(model, "model"):
        cfg = getattr(model.model, "config", None)
    image_size = getattr(cfg, "image_size", None) if cfg is not None else None
    if isinstance(image_size, int):
        return int(image_size), int(image_size)
    if isinstance(image_size, (tuple, list)) and len(image_size) >= 2:
        return int(image_size[0]), int(image_size[1])
    return default_size, default_size


def _convert_effdet_output_to_list(output: Any) -> List[List[float]]:
    if isinstance(output, (list, tuple)):
        if len(output) == 0:
            return []
        output = output[0]
    if isinstance(output, dict):
        for key in ["detections", "predictions", "output"]:
            if key in output:
                output = output[key]
                break
    if isinstance(output, torch.Tensor):
        arr = output.detach().cpu()
        if arr.ndim == 3:
            arr = arr[0]
        return arr.tolist()
    return []


def _iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_xyxy(dets: List[Dict[str, Any]], iou_thr: float) -> List[Dict[str, Any]]:
    dets = sorted(dets, key=lambda d: float(d["score"]), reverse=True)
    keep: List[Dict[str, Any]] = []
    for d in dets:
        if all(_iou_xyxy(d["box"], k["box"]) < iou_thr for k in keep):
            keep.append(d)
    return keep


@st.cache_resource(show_spinner=False)
def load_detector(ckpt_path_str: str, device_str: str, model_choice: str = "EfficientDet-D0") -> Tuple[Any, Tuple[int, int], Dict[str, Any]]:
    ckpt_path = Path(ckpt_path_str)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint detect: {ckpt_path}")
    device = torch.device(device_str)

    if model_choice == "YOLOv8":
        from ultralytics import YOLO
        model = YOLO(str(ckpt_path))
        model.to(device)
        return model, (640, 640), {"type": "yolo", "model_choice": "YOLOv8"}
    
    elif model_choice == "Faster R-CNN":
        from models_extra import build_faster_rcnn_model
        model = build_faster_rcnn_model(num_classes=2)
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, (640, 640), {"type": "faster_rcnn", "model_choice": "Faster R-CNN"}

    elif model_choice == "RetinaNet":
        from models_extra import build_retinanet_model
        # Checkpoint lưu state_dict trực tiếp (không có key 'model' bao ngoài)
        # cls_logits.weight [27,256,3,3] → 9 anchors × 3 classes → num_classes=3
        model = build_retinanet_model(num_classes=3)
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, (640, 640), {"type": "retinanet", "model_choice": "RetinaNet"}

    else:
        from effdet import create_model
        model = create_model(
            DETECT_MODEL_NAME,
            bench_task="predict",
            num_classes=NUM_CLASSES,
            pretrained=False,
            checkpoint_path="",
        )
        meta = _load_effdet_checkpoint_flexible(model, ckpt_path)
        model.to(device)
        model.eval()
        input_size = _get_effdet_input_size(model, default_size=512)
        meta["input_size"] = input_size
        meta["type"] = "effdet"
        meta["model_choice"] = "EfficientDet-D0"
        return model, input_size, meta


def detect_plates(
    model: Any,
    input_size: Tuple[int, int],
    img_bgr_xlas: np.ndarray,
    device: torch.device,
    score_thr: float,
    nms_iou_thr: float,
    model_type: str = "effdet"
) -> List[Dict[str, Any]]:
    orig_h, orig_w = img_bgr_xlas.shape[:2]
    
    if model_type == "yolo":
        results = model(img_bgr_xlas, conf=score_thr, iou=nms_iou_thr, verbose=False)
        dets = []
        if len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                score = float(box.conf[0])
                cls = int(box.cls[0])
                dets.append({"box": [x1, y1, x2, y2], "score": score, "class": cls})
        dets = sorted(dets, key=lambda d: (d["box"][1], d["box"][0]))
        return dets

    elif model_type == "faster_rcnn":
        import torchvision.transforms.functional as TF
        image_rgb = cv2.cvtColor(img_bgr_xlas, cv2.COLOR_BGR2RGB)
        image_tensor = TF.to_tensor(image_rgb)
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        image_tensor = TF.normalize(image_tensor, mean, std)
        image_tensor = image_tensor.to(device)
        with torch.no_grad():
            outputs = model([image_tensor])
        output = outputs[0]
        boxes_out = output["boxes"].cpu().numpy()
        scores_out = output["scores"].cpu().numpy()
        labels_out = output["labels"].cpu().numpy()
        keep = (scores_out >= score_thr) & (labels_out == 1)
        boxes_out = boxes_out[keep]
        scores_out = scores_out[keep]
        dets = []
        for b, s in zip(boxes_out, scores_out):
            x1, y1, x2, y2 = map(float, b)
            dets.append({"box": [x1, y1, x2, y2], "score": float(s), "class": 1})
        dets = nms_xyxy(dets, iou_thr=float(nms_iou_thr))
        dets = sorted(dets, key=lambda d: (d["box"][1], d["box"][0]))
        return dets

    elif model_type == "retinanet":
        import torchvision.transforms.functional as TF
        # Notebook train: img.resize((640, 640)) → stretch, không giữ tỷ lệ
        # torchvision tự normalize bên trong → chỉ cần to_tensor [0,1]
        orig_h, orig_w = img_bgr_xlas.shape[:2]
        image_rgb = cv2.cvtColor(img_bgr_xlas, cv2.COLOR_BGR2RGB)
        image_rgb_640 = cv2.resize(image_rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
        image_tensor = TF.to_tensor(image_rgb_640).to(device)
        with torch.no_grad():
            output = model([image_tensor])[0]
        boxes_out = output["boxes"].cpu().numpy()
        scores_out = output["scores"].cpu().numpy()
        labels_out = output["labels"].cpu().numpy()
        # Class 1 là biển số (category_id đầu tiên trong COCO dataset)
        keep = (scores_out >= score_thr) & (labels_out == 2)
        boxes_out = boxes_out[keep]
        scores_out = scores_out[keep]
        # Scale box trở về đúng kích thước ảnh gốc
        scale_x = orig_w / 640.0
        scale_y = orig_h / 640.0
        dets = []
        for b, s in zip(boxes_out, scores_out):
            x1, y1, x2, y2 = float(b[0]) * scale_x, float(b[1]) * scale_y, float(b[2]) * scale_x, float(b[3]) * scale_y
            dets.append({"box": [x1, y1, x2, y2], "score": float(s), "class": 1})
        dets = nms_xyxy(dets, iou_thr=float(nms_iou_thr))
        dets = sorted(dets, key=lambda d: (d["box"][1], d["box"][0]))
        return dets

    else:
        in_h, in_w = int(input_size[0]), int(input_size[1])
        rgb = cv2.cvtColor(img_bgr_xlas, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
        tensor = tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor)

        dets_raw = _convert_effdet_output_to_list(output)
        sx = orig_w / float(in_w)
        sy = orig_h / float(in_h)

        dets: List[Dict[str, Any]] = []
        for det in dets_raw:
            if len(det) < 5:
                continue
            x1, y1, x2, y2 = [float(v) for v in det[:4]]
            score = float(det[4])
            cls = int(det[5]) if len(det) >= 6 and math.isfinite(float(det[5])) else 0
            if not math.isfinite(score) or score < float(score_thr):
                continue
            box = clamp_box_xyxy([x1 * sx, y1 * sy, x2 * sx, y2 * sy], orig_w, orig_h)
            if (box[2] - box[0]) < 2 or (box[3] - box[1]) < 2:
                continue
            dets.append({"box": box, "score": score, "class": cls})

        dets = nms_xyxy(dets, iou_thr=float(nms_iou_thr))
        dets = sorted(dets, key=lambda d: (d["box"][1], d["box"][0]))
        return dets


# ============================================================
# OCR: ABINET/MMOCR
# ============================================================
def _write_plate_dict_file(charset: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_path = out_dir / "plate_dict.txt"
    chars = list(str(charset))
    dict_path.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return dict_path


def _abinet_model_cfg(dict_path: Path) -> Dict[str, Any]:
    dictionary = dict(
        type="Dictionary",
        dict_file=str(dict_path),
        with_start=True,
        with_end=True,
        same_start_end=True,
        with_padding=False,
        with_unknown=False,
    )
    return dict(
        type="ABINet",
        backbone=dict(type="ResNetABI"),
        encoder=dict(
            type="ABIEncoder",
            d_model=512,
            n_head=8,
            d_inner=2048,
            n_layers=3,
            dropout=0.1,
            max_len=256,
        ),
        decoder=dict(
            type="ABIFuser",
            d_model=512,
            num_iters=3,
            dictionary=dictionary,
            max_seq_len=ABINET_MAX_SEQ_LEN,
            module_loss=dict(
                type="ABIModuleLoss",
                dictionary=dictionary,
                max_seq_len=ABINET_MAX_SEQ_LEN,
                letter_case="upper",
            ),
            postprocessor=dict(type="AttentionPostprocessor", dictionary=dictionary),
            vision_decoder=dict(
                type="ABIVisionDecoder",
                in_channels=512,
                num_channels=64,
                attn_height=8,
                attn_width=32,
                attn_mode="nearest",
                init_cfg=dict(type="Xavier", layer="Conv2d"),
            ),
            language_decoder=dict(
                type="ABILanguageDecoder",
                d_model=512,
                n_head=8,
                d_inner=2048,
                n_layers=4,
                dropout=0.1,
                detach_tokens=True,
                use_self_attn=False,
            ),
        ),
        data_preprocessor=dict(
            type="TextRecogDataPreprocessor",
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
        ),
    )


def _clean_state_dict_keys(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("model."):
            k = k[len("model."):]
        out[k] = v
    return out


@st.cache_resource(show_spinner=False)
def load_ocr(ckpt_path_str: str, device_str: str, model_choice: str = "ABINet") -> Tuple[Any, Dict[str, Any]]:
    ckpt_path = Path(ckpt_path_str)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint OCR: {ckpt_path}")
    device = torch.device(device_str)

    if model_choice == "SAR":
        from models_extra import SARModel
        model = SARModel(pretrained=False)
        state = torch.load(str(ckpt_path), map_location='cpu')
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model, {"type": "sar", "model_choice": "SAR", "img_w": 160, "img_h": 48}

    elif model_choice == "PARSeq":
        from strhub.models.utils import load_from_checkpoint
        model = load_from_checkpoint(str(ckpt_path)).eval().to(device)
        return model, {"type": "parseq", "model_choice": "PARSeq", "img_w": 128, "img_h": 32}

    elif model_choice == "TrOCR":
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        # Model được lưu bằng model.save_pretrained() → folder chứa safetensors + config + tokenizer
        # TrOCRProcessor tự resize/normalize (ViTImageProcessor bên trong), chỉ cần PIL.Image
        processor = TrOCRProcessor.from_pretrained(str(ckpt_path))
        trocr_model = VisionEncoderDecoderModel.from_pretrained(str(ckpt_path))
        trocr_model.to(device)
        trocr_model.eval()
        # Đóng gói processor + model vào dict để truyền cho ocr_predict
        combined = {"model": trocr_model, "processor": processor}
        # img_w/img_h đặt bạo để không resize thru resize_ocr, TrOCR tự xử lý
        return combined, {"type": "trocr", "model_choice": "TrOCR", "img_w": -1, "img_h": -1}

    else:
        from mmocr.registry import MODELS
        from mmocr.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        ckpt = safe_torch_load(ckpt_path, map_location="cpu")
        charset = ckpt.get("charset", DEFAULT_CHARSET)
        img_w = int(ckpt.get("img_w", OCR_IMG_W))
        img_h = int(ckpt.get("img_h", OCR_IMG_H))
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict"))
        
        cache_dir = APP_DIR / ".streamlit_lpr_cache"
        dict_path = _write_plate_dict_file(charset, cache_dir)
        model_cfg = _abinet_model_cfg(dict_path)
        model = MODELS.build(model_cfg)
        model.load_state_dict(_clean_state_dict_keys(sd), strict=False)
        model.to(device)
        model.eval()
        meta = {
            "type": "abinet",
            "model_choice": "ABINet",
            "charset": charset,
            "img_w": img_w,
            "img_h": img_h,
        }
        return model, meta


def _text_from_label_data(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except Exception:
            return str(x)
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return ""
        if all(isinstance(v, str) for v in x):
            return "".join(x)
        return _text_from_label_data(x[0])
    if isinstance(x, dict):
        for k in ["item", "text", "label", "value", "rec_text"]:
            if k in x:
                return _text_from_label_data(x[k])
    for k in ["item", "text", "label", "value", "rec_text"]:
        if hasattr(x, k):
            return _text_from_label_data(getattr(x, k))
    return str(x)


def _score_from_label_data(x: Any) -> Optional[float]:
    if x is None:
        return None
    for k in ["score", "scores", "confidence", "conf"]:
        if hasattr(x, k):
            val = getattr(x, k)
            try:
                if torch.is_tensor(val):
                    val = val.detach().cpu().float().mean().item()
                elif isinstance(val, (list, tuple, np.ndarray)) and len(val) > 0:
                    val = float(np.mean([float(v) for v in val]))
                else:
                    val = float(val)
                return val
            except Exception:
                pass
    return None


def ocr_predict(model: Any, crop_ocr_bgr: np.ndarray, device: torch.device, model_type: str = "abinet") -> Tuple[str, Optional[float]]:
    if model_type == "sar":
        from models_extra import decode_sar_predictions
        img = cv2.cvtColor(crop_ocr_bgr, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        for c in range(3):
            img[:, :, c] = (img[:, :, c] - mean[c]) / std[c]
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(img_t, targets=None)
        texts = decode_sar_predictions(logits)
        return normalize_plate_text(texts[0]), None

    elif model_type == "parseq":
        from strhub.data.module import SceneTextDataModule
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(crop_ocr_bgr, cv2.COLOR_BGR2RGB))
        img_transform = SceneTextDataModule.get_transform(model.hparams.img_size)
        x = img_transform(img).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(x)
            probs = logits.softmax(-1)
            preds, confs = model.tokenizer.decode(probs)
        return normalize_plate_text(preds[0]), float(confs[0].mean().item())

    elif model_type == "trocr":
        from PIL import Image
        # TrOCR cần ảnh RGB gốc (không resize trước); processor tự xử lý 384×384
        # crop_ocr_bgr đã bị resize 128×32 cho các model khác → TrOCR dùng raw_crop_bgr qua context
        # Tại đây crop_ocr_bgr được truyền vào nhưng thực chất đã được gửi đúng từ caller
        processor = model["processor"]
        trocr_model = model["model"]
        img_rgb = cv2.cvtColor(crop_ocr_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = trocr_model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return normalize_plate_text(text), None

    else:
        from mmocr.structures import TextRecogDataSample
        img = crop_ocr_bgr.astype(np.uint8)
        h, w = img.shape[:2]
        tensor_chw = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        data_sample = TextRecogDataSample()
        data_sample.set_metainfo({"img_path": "streamlit_crop", "ori_shape": (h, w), "img_shape": (h, w), "valid_ratio": 1.0})
        data_candidates = [
            {"inputs": tensor_chw.unsqueeze(0).to(device), "data_samples": [data_sample]},
            {"inputs": [tensor_chw.to(device)], "data_samples": [data_sample]},
        ]
        for data in data_candidates:
            try:
                with torch.no_grad():
                    outputs = model.test_step(data)
                if not outputs:
                    return "", None
                sample = outputs[0]
                pred_obj = getattr(sample, "pred_text", None)
                text = normalize_plate_text(_text_from_label_data(pred_obj))
                score = _score_from_label_data(pred_obj)
                return text, score
            except Exception:
                continue
        return "", None


# ============================================================
# HIỂN THỊ ẢNH KẾT QUẢ
# ============================================================
def draw_detections(img_bgr: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
    out = img_bgr.copy()
    for idx, r in enumerate(results, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in r["box"]]
        score = float(r.get("score", 0.0))
        text = str(r.get("text", ""))
        label = f"#{idx} {text if text else 'plate'} {score:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
        y_text = max(20, y1 - 8)
        cv2.rectangle(out, (x1, y_text - 18), (min(out.shape[1] - 1, x1 + 12 * len(label)), y_text + 4), (0, 220, 0), -1)
        cv2.putText(out, label, (x1 + 3, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    return out


# ============================================================
# STREAMLIT APP
# ============================================================
def main() -> None:
    st.set_page_config(page_title="Demo nhận diện biển số xe - XLAS + Detect + OCR", layout="wide")
    st.title("Demo nhận diện biển số xe Việt Nam")
    st.caption("Pipeline: ảnh gốc → XLAS → Detect → Crop → XLAS → OCR")

    # CSS giới hạn chiều cao ảnh để tránh tràn màn hình
    st.markdown("""
    <style>
    [data-testid="stImage"] img {
        max-height: 480px;
        object-fit: contain;
        border-radius: 8px;
    }
    .plate-card {
        background: #1e1e2e;
        border: 1px solid #3a3a5c;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .plate-text {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f1fa8c;
        letter-spacing: 3px;
        font-family: 'Courier New', monospace;
    }
    .score-badge {
        font-size: 0.85rem;
        color: #8be9fd;
    }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Cấu hình")
        force_cpu = st.checkbox("Ép chạy CPU", value=False)
        device = get_device(force_cpu)
        st.write("Thiết bị:", f"`{device}`")

        detect_model_choice = st.selectbox("Chọn mô hình Detect", ["EfficientDet-D0", "YOLOv8", "Faster R-CNN", "RetinaNet"])
        if detect_model_choice == "EfficientDet-D0":
            default_det = str(DEFAULT_DETECT_CKPT)
        elif detect_model_choice == "YOLOv8":
            default_det = str(APP_DIR / "duy" / "YOLOv8m-Detection.pt")
        elif detect_model_choice == "RetinaNet":
            default_det = str(APP_DIR / "pkhoa" / "retinanet_fpn_v2_none_best.pt")
        else:
            default_det = str(APP_DIR / "dkhoa" / "best_model_faster_rcnn.pth")
        detect_ckpt = st.text_input("Checkpoint detect", value=default_det)
        run_detect = st.button("▶ Start Detection", use_container_width=True, type="primary")

        st.divider()

        ocr_model_choice = st.selectbox("Chọn mô hình OCR", ["ABINet", "SAR", "PARSeq", "TrOCR"])
        if ocr_model_choice == "ABINet":
            default_ocr = str(DEFAULT_OCR_CKPT)
        elif ocr_model_choice == "SAR":
            default_ocr = str(APP_DIR / "dkhoa" / "best_sar.pth")
        elif ocr_model_choice == "TrOCR":
            default_ocr = str(APP_DIR / "pkhoa" / "trocr_small_none_best_model" / "best_model")
        else:
            default_ocr = str(APP_DIR / "duy" / "parseq_best_original.ckpt")
        ocr_ckpt = st.text_input("Checkpoint OCR", value=default_ocr)
        run_ocr = st.button("▶ Start Recognition", use_container_width=True, type="primary")

        st.divider()
        score_thr = st.slider("Ngưỡng confidence detect", 0.05, 0.95, DEFAULT_DETECT_SCORE_THR, 0.05)
        nms_iou_thr = st.slider("Ngưỡng NMS IoU", 0.10, 0.90, DEFAULT_NMS_IOU_THR, 0.05)
        crop_pad = st.slider("Nới bbox trước khi crop", 0.00, 0.25, DEFAULT_CROP_PAD_RATIO, 0.01)
        ocr_resize_mode = st.selectbox("Resize crop cho OCR", ["direct_resize_128x32", "letterbox_pad_128x32"], index=0)

        st.divider()
        st.write("Cấu hình XLAS:")
        enable_xlas_detect = st.checkbox("1. Bật XLAS trước detect", value=True)
        enable_xlas_ocr = st.checkbox("2. Bật XLAS sau crop trước OCR", value=True)

    # ── Upload ảnh ──────────────────────────────────────────────
    uploaded = st.file_uploader("Upload ảnh xe", type=IMAGE_EXTS)
    if uploaded is None:
        st.info("Hãy upload một ảnh xe để nhận diện biển số.")
        st.stop()

    try:
        pil_img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    except Exception as e:
        st.error(f"Không đọc được ảnh: {e}")
        st.stop()

    img_bgr = pil_to_bgr(pil_img)

    # Khởi tạo session_state keys
    for key in ("dets", "annotated_bgr", "results"):
        if key not in st.session_state:
            st.session_state[key] = None

    # Reset state khi ảnh thay đổi
    img_key = uploaded.file_id
    if st.session_state.get("_last_img_key") != img_key:
        st.session_state["_last_img_key"] = img_key
        st.session_state["dets"] = None
        st.session_state["annotated_bgr"] = None
        st.session_state["results"] = None

    # ── Hiển thị ảnh gốc ────────────────────────────────────────
    st.subheader("Ảnh gốc")
    st.image(bgr_to_rgb(img_bgr), use_container_width=True)

    # ── BƯỚC 1: Detection ───────────────────────────────────────
    if run_detect:
        if not Path(detect_ckpt).exists():
            st.error(f"Không tìm thấy checkpoint detect:\n`{detect_ckpt}`")
            st.stop()
        try:
            with st.spinner(f"Đang load model {detect_model_choice} và chạy detection..."):
                detector, det_input_size, det_meta = load_detector(
                    str(Path(detect_ckpt)), str(device), detect_model_choice
                )
                detect_xlas_bgr = xlas_preprocess_for_detect(img_bgr) if enable_xlas_detect else img_bgr.copy()
                dets = detect_plates(
                    model=detector,
                    input_size=det_input_size,
                    img_bgr_xlas=detect_xlas_bgr,
                    device=device,
                    score_thr=float(score_thr),
                    nms_iou_thr=float(nms_iou_thr),
                    model_type=det_meta.get("type", "effdet"),
                )
                dets_with_crop = []
                for det in dets:
                    raw_crop_bgr = crop_xyxy(img_bgr, det["box"], pad_ratio=float(crop_pad))
                    d = dict(det)
                    d["raw_crop_bgr"] = raw_crop_bgr
                    d["text"] = ""
                    d["formatted_text"] = ""
                    d["ocr_score"] = None
                    dets_with_crop.append(d)
                annotated_bgr = draw_detections(img_bgr, dets_with_crop)
                st.session_state["dets"] = dets_with_crop
                st.session_state["annotated_bgr"] = annotated_bgr
                st.session_state["results"] = None
        except Exception as e:
            st.error("Load model detect bị lỗi.")
            st.exception(e)
            st.stop()

    # ── BƯỚC 2: OCR ─────────────────────────────────────────────
    if run_ocr:
        if st.session_state.get("dets") is None:
            st.warning("Hãy bấm **▶ Start Detection** trước để tìm biển số.")
            st.stop()
        if not Path(ocr_ckpt).exists():
            st.error(f"Không tìm thấy checkpoint OCR:\n`{ocr_ckpt}`")
            st.stop()
        try:
            with st.spinner(f"Đang load model {ocr_model_choice} và nhận dạng ký tự..."):
                ocr_model, ocr_meta = load_ocr(str(Path(ocr_ckpt)), str(device), ocr_model_choice)
                results: List[Dict[str, Any]] = []
                for det in st.session_state["dets"]:
                    raw_crop_bgr = det["raw_crop_bgr"]
                    crop_xlas_bgr = xlas_preprocess_for_ocr(raw_crop_bgr) if enable_xlas_ocr else raw_crop_bgr.copy()
                    tgt_w = ocr_meta.get("img_w", 128)
                    tgt_h = ocr_meta.get("img_h", 32)
                    ocr_type = ocr_meta.get("type", "abinet")
                    if ocr_type == "trocr":
                        crop_ocr_bgr = crop_xlas_bgr
                    elif ocr_resize_mode == "letterbox_pad_128x32":
                        crop_ocr_bgr = resize_ocr_letterbox(crop_xlas_bgr, tgt_w, tgt_h, PAD_COLOR)
                    else:
                        crop_ocr_bgr = resize_ocr_direct(crop_xlas_bgr, tgt_w, tgt_h)
                    pred_text, ocr_score = ocr_predict(ocr_model, crop_ocr_bgr, device, ocr_type)
                    det2 = dict(det)
                    det2.update({
                        "text": pred_text,
                        "formatted_text": format_plate_vn(pred_text),
                        "ocr_score": ocr_score,
                    })
                    results.append(det2)
                annotated_bgr = draw_detections(img_bgr, results)
                st.session_state["results"] = results
                st.session_state["annotated_bgr"] = annotated_bgr
        except Exception as e:
            st.error("Load model OCR bị lỗi.")
            st.exception(e)
            st.stop()

    # ── Hiển thị kết quả detection ──────────────────────────────
    if st.session_state.get("annotated_bgr") is not None:
        st.divider()
        st.subheader("Kết quả Detection")
        st.image(bgr_to_rgb(st.session_state["annotated_bgr"]), use_container_width=True)

        if not st.session_state.get("dets"):
            st.warning("Không phát hiện được biển số. Thử giảm ngưỡng confidence detect.")

    # ── Hiển thị kết quả OCR ────────────────────────────────────
    if st.session_state.get("results") is not None:
        results = st.session_state["results"]
        if not results:
            st.warning("Không có biển số nào được nhận dạng.")
            st.stop()

        st.divider()
        st.subheader(f"Chi tiết biển số ({len(results)} biển tìm được)")

        for i, r in enumerate(results, start=1):
            plate_text = r.get("formatted_text") or r.get("text") or "???"
            det_score = round(float(r.get("score", 0.0)), 3)
            ocr_score_val = r.get("ocr_score")
            score_str = f"  •  OCR score: {ocr_score_val:.3f}" if ocr_score_val is not None else ""

            col_img, col_info = st.columns([1, 2])
            with col_img:
                st.image(bgr_to_rgb(r["raw_crop_bgr"]), use_container_width=True)
            with col_info:
                st.markdown(
                    f"<div class='plate-card'>"
                    f"<div style='color:#aaa;font-size:0.8rem;margin-bottom:4px'>Biển số #{i}</div>"
                    f"<div class='plate-text'>{plate_text}</div>"
                    f"<div class='score-badge' style='margin-top:10px'>Detect score: {det_score}{score_str}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if i < len(results):
                st.divider()

        st.caption("Lưu ý: kết quả phụ thuộc chất lượng ảnh đầu vào và cấu hình model.")


if __name__ == "__main__":
    # Cho phép torch.load checkpoint cũ trong một số môi trường PyTorch mới.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    try:
        torch.serialization.add_safe_globals([argparse.Namespace])
    except Exception:
        pass
    main()
