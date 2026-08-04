import os
import random
import argparse
from pathlib import Path
import cv2
import numpy as np


def yolo_bbox_to_label(class_id, bbox, img_w, img_h):
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    return f"{class_id} {cx / img_w:.6f} {cy / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def extract_foregrounds_with_sam(image, model_type, model_path, device, min_area, conf_thr):
    from app.core.sam_model import SAMProcessor
    sam = SAMProcessor(model_path=model_path, model_type=model_type, device=device, min_mask_area=min_area)
    result = sam.segment_automatically(image, grid_size=100)
    masks = []
    for m in result.get("masks", []):
        if float(m.get("confidence", 0)) >= conf_thr and int(m.get("area", 0)) >= min_area:
            bx = m["bbox"]
            x1, y1, x2, y2 = bx
            roi_img = image[y1:y2, x1:x2].copy()
            roi_mask = m["mask"][y1:y2, x1:x2].copy()
            masks.append({"roi_img": roi_img, "roi_mask": roi_mask, "bbox": bx})
    return masks


def random_transform(roi_img, roi_mask, max_scale=1.5, min_scale=0.5, max_rot=20):
    h, w = roi_img.shape[:2]
    scale = random.uniform(min_scale, max_scale)
    angle = random.uniform(-max_rot, max_rot)
    nh, nw = int(h * scale), int(w * scale)
    roi_img = cv2.resize(roi_img, (nw, nh), interpolation=cv2.INTER_AREA)
    roi_mask = cv2.resize(roi_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    center = (nw // 2, nh // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_img = cv2.warpAffine(roi_img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rotated_mask = cv2.warpAffine(roi_mask, M, (nw, nh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated_img, rotated_mask


def composite_on_background(bg, fg_img, fg_mask, pos_x, pos_y):
    h, w = fg_img.shape[:2]
    bh, bw = bg.shape[:2]
    x1 = max(0, min(pos_x, bw - w))
    y1 = max(0, min(pos_y, bh - h))
    x2 = x1 + w
    y2 = y1 + h
    patch = bg[y1:y2, x1:x2]
    m = (fg_mask > 0).astype(np.uint8)
    m3 = np.stack([m, m, m], axis=2)
    alpha = 0.9
    comp = (fg_img.astype(np.float32) * m3 * alpha + patch.astype(np.float32) * (1 - m3 * alpha)).astype(np.uint8)
    bg[y1:y2, x1:x2] = np.where(m3 == 1, comp, patch)
    contours, _ = cv2.findContours((m * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return bg, None
    c = max(contours, key=cv2.contourArea)
    rx, ry, rw, rh = cv2.boundingRect(c)
    bbox = [x1 + rx, y1 + ry, x1 + rx + rw, y1 + ry + rh]
    return bg, bbox


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def list_images(d):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return [str(p) for p in Path(d).rglob("*") if p.suffix.lower() in exts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=str, required=True)
    parser.add_argument("--background_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--per_image", type=int, default=3)
    parser.add_argument("--model_type", type=str, default="vit_h")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--min_mask_area", type=int, default=200)
    parser.add_argument("--conf_thr", type=float, default=0.5)
    parser.add_argument("--target_w", type=int, default=None)
    parser.add_argument("--target_h", type=int, default=None)
    parser.add_argument("--class_id", type=int, default=0)
    args = parser.parse_args()
    src_images = list_images(args.source_dir)
    bg_images = list_images(args.background_dir)
    out_images = Path(args.output_dir) / "images"
    out_labels = Path(args.output_dir) / "labels"
    ensure_dir(out_images)
    ensure_dir(out_labels)
    random.seed(42)
    for si in src_images:
        img = cv2.imread(si)
        if img is None:
            continue
        fgs = extract_foregrounds_with_sam(
            img,
            model_type=args.model_type,
            model_path=args.model_path,
            device=args.device,
            min_area=args.min_mask_area,
            conf_thr=args.conf_thr,
        )
        if len(fgs) == 0:
            continue
        chosen_bgs = random.sample(bg_images, k=min(len(bg_images), args.per_image))
        for bi_idx, bi in enumerate(chosen_bgs):
            bg = cv2.imread(bi)
            if bg is None:
                continue
            if args.target_w and args.target_h:
                bg = cv2.resize(bg, (args.target_w, args.target_h), interpolation=cv2.INTER_AREA)
            bh, bw = bg.shape[:2]
            labels = []
            num_place = min(len(fgs), 3)
            for k in range(num_place):
                fg = random.choice(fgs)
                t_img, t_mask = random_transform(fg["roi_img"], fg["roi_mask"])
                th, tw = t_img.shape[:2]
                if th >= bh or tw >= bw:
                    scale = min(bw / max(1, tw) * 0.8, bh / max(1, th) * 0.8)
                    t_img = cv2.resize(t_img, (int(tw * scale), int(th * scale)), interpolation=cv2.INTER_AREA)
                    t_mask = cv2.resize(t_mask, (t_img.shape[1], t_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                px = random.randint(0, max(0, bw - t_img.shape[1]))
                py = random.randint(0, max(0, bh - t_img.shape[0]))
                bg, bbox = composite_on_background(bg, t_img, t_mask, px, py)
                if bbox is not None:
                    labels.append(yolo_bbox_to_label(args.class_id, bbox, bw, bh))
            base = Path(si).stem + f"_bg{bi_idx}"
            out_img_path = out_images / f"{base}.jpg"
            out_lbl_path = out_labels / f"{base}.txt"
            cv2.imwrite(str(out_img_path), bg)
            with open(out_lbl_path, "w", encoding="utf-8") as f:
                for ln in labels:
                    f.write(ln + "\n")


if __name__ == "__main__":
    main()
