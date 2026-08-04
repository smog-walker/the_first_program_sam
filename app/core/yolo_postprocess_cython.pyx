"""
YOLO后处理Cython优化版本
加速边界框处理、NMS和非极大值抑制
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport exp, sqrt, fabs
from cython.parallel import prange

# 定义数据类型
ctypedef np.float32_t float32_t

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def non_max_suppression_cython(np.ndarray[float32_t, ndim=2] boxes, 
                              np.ndarray[float32_t, ndim=1] scores, 
                              float iou_threshold):
    """
    Cython优化的非极大值抑制(NMS)
    
    Args:
        boxes: 边界框数组 [N, 4] (x1, y1, x2, y2)
        scores: 置信度数组 [N]
        iou_threshold: IoU阈值
        
    Returns:
        保留的边界框索引
    """
    cdef int num_boxes = boxes.shape[0]
    
    # 按置信度排序
    cdef np.ndarray[int, ndim=1] indices = np.argsort(scores)[::-1].astype(np.int32)
    cdef np.ndarray[int, ndim=1] keep = np.zeros(num_boxes, dtype=np.int32)
    cdef int keep_count = 0
    
    cdef int i, j
    cdef float iou
    cdef float x1_i, y1_i, x2_i, y2_i
    cdef float x1_j, y1_j, x2_j, y2_j
    cdef float inter_x1, inter_y1, inter_x2, inter_y2
    cdef float inter_area, area_i, area_j
    
    # 标记已处理的边界框
    cdef np.ndarray[int, ndim=1] suppressed = np.zeros(num_boxes, dtype=np.int32)
    
    for i in range(num_boxes):
        if suppressed[i]:
            continue
            
        # 添加当前边界框到保留列表
        keep[keep_count] = indices[i]
        keep_count += 1
        
        # 获取当前边界框坐标
        x1_i = boxes[indices[i], 0]
        y1_i = boxes[indices[i], 1]
        x2_i = boxes[indices[i], 2]
        y2_i = boxes[indices[i], 3]
        
        area_i = (x2_i - x1_i) * (y2_i - y1_i)
        
        for j in range(i + 1, num_boxes):
            if suppressed[j]:
                continue
                
            # 获取比较边界框坐标
            x1_j = boxes[indices[j], 0]
            y1_j = boxes[indices[j], 1]
            x2_j = boxes[indices[j], 2]
            y2_j = boxes[indices[j], 3]
            
            # 计算交集区域
            inter_x1 = max(x1_i, x1_j)
            inter_y1 = max(y1_i, y1_j)
            inter_x2 = min(x2_i, x2_j)
            inter_y2 = min(y2_i, y2_j)
            
            # 检查是否有交集
            if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                continue
                
            inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            area_j = (x2_j - x1_j) * (y2_j - y1_j)
            
            # 计算IoU
            iou = inter_area / (area_i + area_j - inter_area)
            
            # 如果IoU超过阈值，抑制该边界框
            if iou >= iou_threshold:
                suppressed[j] = 1
    
    return keep[:keep_count]

@cython.boundscheck(False)
@cython.wraparound(False)
def calculate_iou_matrix_cython(np.ndarray[float32_t, ndim=2] boxes1, 
                               np.ndarray[float32_t, ndim=2] boxes2):
    """
    Cython优化的IoU矩阵计算
    
    Args:
        boxes1: 边界框数组 [M, 4]
        boxes2: 边界框数组 [N, 4]
        
    Returns:
        IoU矩阵 [M, N]
    """
    cdef int M = boxes1.shape[0]
    cdef int N = boxes2.shape[0]
    
    cdef np.ndarray[float32_t, ndim=2] iou_matrix = np.zeros((M, N), dtype=np.float32)
    
    cdef int i, j
    cdef float x1_i, y1_i, x2_i, y2_i
    cdef float x1_j, y1_j, x2_j, y2_j
    cdef float inter_x1, inter_y1, inter_x2, inter_y2
    cdef float inter_area, area_i, area_j, union_area
    
    for i in range(M):
        x1_i = boxes1[i, 0]
        y1_i = boxes1[i, 1]
        x2_i = boxes1[i, 2]
        y2_i = boxes1[i, 3]
        area_i = (x2_i - x1_i) * (y2_i - y1_i)
        
        for j in range(N):
            x1_j = boxes2[j, 0]
            y1_j = boxes2[j, 1]
            x2_j = boxes2[j, 2]
            y2_j = boxes2[j, 3]
            area_j = (x2_j - x1_j) * (y2_j - y1_j)
            
            # 计算交集
            inter_x1 = max(x1_i, x1_j)
            inter_y1 = max(y1_i, y1_j)
            inter_x2 = min(x2_i, x2_j)
            inter_y2 = min(y2_i, y2_j)
            
            # 检查交集
            if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                iou_matrix[i, j] = 0.0
                continue
                
            inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            union_area = area_i + area_j - inter_area
            
            # 计算IoU
            if union_area > 0:
                iou_matrix[i, j] = inter_area / union_area
            else:
                iou_matrix[i, j] = 0.0
    
    return iou_matrix

@cython.boundscheck(False)
@cython.wraparound(False)
def filter_boxes_by_score_cython(np.ndarray[float32_t, ndim=2] boxes, 
                                np.ndarray[float32_t, ndim=1] scores, 
                                float score_threshold):
    """
    Cython优化的边界框分数过滤
    
    Args:
        boxes: 边界框数组 [N, 4]
        scores: 置信度数组 [N]
        score_threshold: 分数阈值
        
    Returns:
        过滤后的边界框和分数
    """
    cdef int num_boxes = boxes.shape[0]
    cdef int count = 0
    cdef int i, j
    cdef np.ndarray[float32_t, ndim=2] filtered_boxes
    cdef np.ndarray[float32_t, ndim=1] filtered_scores
    
    # 先统计满足条件的数量
    for i in range(num_boxes):
        if scores[i] >= score_threshold:
            count += 1
    
    # 创建结果数组
    filtered_boxes = np.empty((count, 4), dtype=np.float32)
    filtered_scores = np.empty(count, dtype=np.float32)
    
    j = 0
    for i in range(num_boxes):
        if scores[i] >= score_threshold:
            filtered_boxes[j, 0] = boxes[i, 0]
            filtered_boxes[j, 1] = boxes[i, 1]
            filtered_boxes[j, 2] = boxes[i, 2]
            filtered_boxes[j, 3] = boxes[i, 3]
            filtered_scores[j] = scores[i]
            j += 1
    
    return filtered_boxes, filtered_scores

@cython.boundscheck(False)
@cython.wraparound(False)
def rescale_boxes_cython(np.ndarray[float32_t, ndim=2] boxes, 
                        float scale_x, float scale_y, 
                        int pad_x, int pad_y):
    """
    Cython优化的边界框缩放
    
    Args:
        boxes: 边界框数组 [N, 4]
        scale_x: X轴缩放比例
        scale_y: Y轴缩放比例
        pad_x: X轴填充
        pad_y: Y轴填充
        
    Returns:
        缩放后的边界框
    """
    cdef int num_boxes = boxes.shape[0]
    cdef np.ndarray[float32_t, ndim=2] rescaled_boxes = np.empty((num_boxes, 4), dtype=np.float32)
    
    cdef int i
    for i in range(num_boxes):
        rescaled_boxes[i, 0] = (boxes[i, 0] - pad_x) / scale_x
        rescaled_boxes[i, 1] = (boxes[i, 1] - pad_y) / scale_y
        rescaled_boxes[i, 2] = (boxes[i, 2] - pad_x) / scale_x
        rescaled_boxes[i, 3] = (boxes[i, 3] - pad_y) / scale_y
    
    return rescaled_boxes

@cython.boundscheck(False)
@cython.wraparound(False)
def calculate_box_areas_cython(np.ndarray[float32_t, ndim=2] boxes):
    """
    Cython优化的边界框面积计算
    
    Args:
        boxes: 边界框数组 [N, 4]
        
    Returns:
        面积数组 [N]
    """
    cdef int num_boxes = boxes.shape[0]
    cdef np.ndarray[float32_t, ndim=1] areas = np.empty(num_boxes, dtype=np.float32)
    
    cdef int i
    for i in range(num_boxes):
        areas[i] = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
    
    return areas

@cython.boundscheck(False)
@cython.wraparound(False)
def merge_overlapping_boxes_cython(np.ndarray[float32_t, ndim=2] boxes, 
                                  np.ndarray[float32_t, ndim=1] scores, 
                                  float merge_threshold):
    """
    Cython优化的重叠边界框合并
    
    Args:
        boxes: 边界框数组 [N, 4]
        scores: 置信度数组 [N]
        merge_threshold: 合并阈值
        
    Returns:
        合并后的边界框和分数
    """
    cdef int num_boxes = boxes.shape[0]
    
    # 使用并查集合并重叠框
    cdef np.ndarray[int, ndim=1] parent = np.arange(num_boxes, dtype=np.int32)
    cdef np.ndarray[int, ndim=1] rank = np.zeros(num_boxes, dtype=np.int32)
    
    cdef int i, j
    cdef float iou
    cdef dict clusters = {}
    cdef int root
    cdef int cluster_count
    cdef np.ndarray[float32_t, ndim=2] merged_boxes
    cdef np.ndarray[float32_t, ndim=1] merged_scores
    cdef int cluster_idx
    cdef list indices
    cdef float x1, y1, x2, y2, max_score
    cdef int idx
    
    # 查找重叠的边界框并合并
    for i in range(num_boxes):
        for j in range(i + 1, num_boxes):
            # 计算IoU
            iou = calculate_iou(boxes[i, :], boxes[j, :])
            
            if iou >= merge_threshold:
                # 合并两个边界框
                union_boxes(i, j, parent, rank)
    
    # 收集合并后的边界框
    for i in range(num_boxes):
        root = find(i, parent)
        if root not in clusters:
            clusters[root] = []
        clusters[root].append(i)
    
    # 计算合并后的边界框和分数
    cluster_count = len(clusters)
    merged_boxes = np.empty((cluster_count, 4), dtype=np.float32)
    merged_scores = np.empty(cluster_count, dtype=np.float32)
    
    cluster_idx = 0
    for root in clusters:
        indices = clusters[root]
        # 计算合并边界框
        x1 = 1e9
        y1 = 1e9
        x2 = -1e9
        y2 = -1e9
        max_score = -1.0
        
        for idx in indices:
            x1 = min(x1, boxes[idx, 0])
            y1 = min(y1, boxes[idx, 1])
            x2 = max(x2, boxes[idx, 2])
            y2 = max(y2, boxes[idx, 3])
            max_score = max(max_score, scores[idx])
        
        merged_boxes[cluster_idx, 0] = x1
        merged_boxes[cluster_idx, 1] = y1
        merged_boxes[cluster_idx, 2] = x2
        merged_boxes[cluster_idx, 3] = y2
        merged_scores[cluster_idx] = max_score
        cluster_idx += 1
    
    return merged_boxes, merged_scores

# 辅助函数
cdef float calculate_iou(float32_t[:] box1, float32_t[:] box2):
    """计算两个边界框的IoU"""
    cdef float inter_x1 = max(box1[0], box2[0])
    cdef float inter_y1 = max(box1[1], box2[1])
    cdef float inter_x2 = min(box1[2], box2[2])
    cdef float inter_y2 = min(box1[3], box2[3])
    cdef float inter_area, area1, area2, union_area
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
        
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    if union_area > 0:
        return inter_area / union_area
    else:
        return 0.0

cdef int find(int x, np.ndarray[int, ndim=1] parent):
    """并查集查找"""
    if parent[x] != x:
        parent[x] = find(parent[x], parent)
    return parent[x]

cdef void union_boxes(int x, int y, np.ndarray[int, ndim=1] parent, np.ndarray[int, ndim=1] rank):
    """并查集合并"""
    cdef int root_x = find(x, parent)
    cdef int root_y = find(y, parent)
    
    if root_x != root_y:
        if rank[root_x] < rank[root_y]:
            parent[root_x] = root_y
        elif rank[root_x] > rank[root_y]:
            parent[root_y] = root_x
        else:
            parent[root_y] = root_x
            rank[root_x] += 1
