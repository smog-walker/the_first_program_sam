import numpy as np
import cv2
from typing import List, Dict, Any, Tuple


class SegmentationEvaluator:
    def _safe_div(self, a: float, b: float) -> float:
        return float(a) / float(b) if b != 0 else 0.0

    def compute_iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred_b = (pred > 0).astype(np.uint8)
        gt_b = (gt > 0).astype(np.uint8)
        intersection = int(np.sum((pred_b & gt_b) > 0))
        union = int(np.sum((pred_b | gt_b) > 0))
        return self._safe_div(intersection, union)

    def compute_precision(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred_b = (pred > 0).astype(np.uint8)
        gt_b = (gt > 0).astype(np.uint8)
        tp = int(np.sum((pred_b & gt_b) > 0))
        fp = int(np.sum((pred_b > 0) & (gt_b == 0)))
        return self._safe_div(tp, tp + fp)

    def compute_recall(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred_b = (pred > 0).astype(np.uint8)
        gt_b = (gt > 0).astype(np.uint8)
        tp = int(np.sum((pred_b & gt_b) > 0))
        fn = int(np.sum((pred_b == 0) & (gt_b > 0)))
        return self._safe_div(tp, tp + fn)

    def compute_f1(self, precision: float, recall: float) -> float:
        return self._safe_div(2 * precision * recall, precision + recall)

    def evaluate_single_mask(self, pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        if pred.shape != gt.shape:
            pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            pred = (pred > 0.5).astype(np.uint8)
        iou = self.compute_iou(pred, gt)
        precision = self.compute_precision(pred, gt)
        recall = self.compute_recall(pred, gt)
        f1 = self.compute_f1(precision, recall)
        return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}

    def evaluate_batch(
        self, pred_masks: List[np.ndarray], gt_masks: List[np.ndarray]
    ) -> Dict[str, Any]:
        metrics = []
        for p, g in zip(pred_masks, gt_masks):
            metrics.append(self.evaluate_single_mask(p, g))
        mean_iou = float(np.mean([m["iou"] for m in metrics])) if metrics else 0.0
        mean_f1 = float(np.mean([m["f1"] for m in metrics])) if metrics else 0.0
        mean_precision = float(np.mean([m["precision"] for m in metrics])) if metrics else 0.0
        mean_recall = float(np.mean([m["recall"] for m in metrics])) if metrics else 0.0
        return {
            "mean_iou": mean_iou,
            "mean_f1": mean_f1,
            "mean_precision": mean_precision,
            "mean_recall": mean_recall,
            "detailed_metrics": metrics,
        }

    def evaluate_mineral_segmentation(
        self,
        pred_masks: List[np.ndarray],
        gt_masks: List[np.ndarray],
        mineral_types: List[str],
    ) -> Dict[str, Any]:
        overall = self.evaluate_batch(pred_masks, gt_masks)
        by_mineral: Dict[str, Dict[str, float]] = {}
        for m_type in set(mineral_types):
            indices = [i for i, t in enumerate(mineral_types) if t == m_type]
            pm = [pred_masks[i] for i in indices]
            gm = [gt_masks[i] for i in indices]
            by_mineral[m_type] = self.evaluate_batch(pm, gm)
        return {"overall": overall, "by_mineral": by_mineral}

    def generate_mineral_report(self, results: Dict[str, Any]) -> str:
        lines = []
        ov = results.get("overall", {})
        lines.append(
            f"总体: IoU={ov.get('mean_iou', 0):.3f}, "
            f"F1={ov.get('mean_f1', 0):.3f}, "
            f"P={ov.get('mean_precision', 0):.3f}, "
            f"R={ov.get('mean_recall', 0):.3f}"
        )
        for mineral, stats in results.get("by_mineral", {}).items():
            lines.append(
                f"{mineral}: IoU={stats.get('mean_iou', 0):.3f}, "
                f"F1={stats.get('mean_f1', 0):.3f}"
            )
        return "\n".join(lines)


class PostProcessingOptimizer:
    def __init__(self, confidence_threshold: float = 0.5, min_area: int = 50, smooth_kernel: int = 3):
        self.confidence_threshold = confidence_threshold
        self.min_area = min_area
        self.smooth_kernel = max(1, int(smooth_kernel))

    def enhance_segmentation_accuracy(
        self, prob_masks: List[np.ndarray], scores: List[float]
    ) -> List[np.ndarray]:
        enhanced = []
        for pm, sc in zip(prob_masks, scores):
            thr = self.confidence_threshold
            if sc is not None:
                thr = min(max(self.confidence_threshold, 0.0), 1.0)
            mask = (pm >= thr).astype(np.float32)
            enhanced.append(mask)
        return enhanced

    def remove_small_objects(self, masks: List[np.ndarray]) -> List[np.ndarray]:
        cleaned = []
        for m in masks:
            m_bin = (m > 0).astype(np.uint8)
            contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            canvas = np.zeros_like(m_bin)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area >= self.min_area:
                    cv2.drawContours(canvas, [cnt], -1, color=1, thickness=-1)
            cleaned.append(canvas.astype(np.float32))
        return cleaned

    def smooth_boundaries(self, masks: List[np.ndarray]) -> List[np.ndarray]:
        kernel = np.ones((self.smooth_kernel, self.smooth_kernel), np.uint8)
        smoothed = []
        for m in masks:
            m_bin = (m > 0).astype(np.uint8)
            m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, kernel)
            m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_CLOSE, kernel)
            smoothed.append(m_bin.astype(np.float32))
        return smoothed

    def apply_full_optimization_pipeline(
        self, prob_masks: List[np.ndarray], scores: List[float]
    ) -> List[np.ndarray]:
        masks = self.enhance_segmentation_accuracy(prob_masks, scores)
        masks = self.remove_small_objects(masks)
        masks = self.smooth_boundaries(masks)
        return masks


def create_sample_mineral_dataset() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    images: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    img1 = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img1, (100, 100), 40, (150, 150, 150), -1)
    images.append(img1)
    mask1 = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask1, (100, 100), 40, 1, -1)
    masks.append(mask1)
    img2 = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img2, (50, 50), 20, (180, 120, 80), -1)
    cv2.circle(img2, (150, 80), 25, (120, 180, 120), -1)
    cv2.circle(img2, (100, 150), 30, (80, 120, 180), -1)
    images.append(img2)
    mask2 = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask2, (50, 50), 20, 1, -1)
    cv2.circle(mask2, (150, 80), 25, 1, -1)
    cv2.circle(mask2, (100, 150), 30, 1, -1)
    masks.append(mask2)
    return images, masks


class MineralSegmentationEvaluator(SegmentationEvaluator):
    def evaluate_mineral_segmentation(
        self,
        pred_masks: List[np.ndarray],
        gt_masks: List[np.ndarray],
        mineral_types: List[str],
    ) -> Dict[str, Any]:
        return super().evaluate_mineral_segmentation(pred_masks, gt_masks, mineral_types)

    def generate_mineral_report(self, results: Dict[str, Any]) -> str:
        return super().generate_mineral_report(results)
