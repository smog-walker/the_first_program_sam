"""
特征提取Cython优化版本
加速矿物特征提取和计算
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport exp, sqrt, fabs, atan2, M_PI, log, log10

# 定义数据类型
ctypedef np.float32_t float32_t
ctypedef np.uint8_t uint8_t

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_mineral_features_cython(np.ndarray[uint8_t, ndim=3] image_region, 
                                   np.ndarray[float32_t, ndim=2] contour):
    """
    Cython优化的矿物特征提取
    
    Args:
        image_region: 图像区域 [H, W, 3]
        contour: 轮廓点数组 [N, 2]
        
    Returns:
        特征向量 [32]
    """
    cdef np.ndarray[float32_t, ndim=1] features = np.zeros(32, dtype=np.float32)
    cdef np.ndarray[float32_t, ndim=1] color_features
    cdef np.ndarray[uint8_t, ndim=2] gray_image
    cdef np.ndarray[float32_t, ndim=1] texture_features
    cdef np.ndarray[float32_t, ndim=1] shape_features
    cdef np.ndarray[float32_t, ndim=1] spatial_features
    cdef int h = image_region.shape[0]
    cdef int w = image_region.shape[1]
    
    # 提取颜色特征
    color_features = extract_color_statistics_cython(image_region)
    features[0:9] = color_features
    
    # 提取纹理特征
    gray_image = rgb_to_gray_cython(image_region)
    texture_features = extract_texture_features_cython(gray_image)
    features[9:15] = texture_features
    
    # 提取形状特征
    shape_features = extract_shape_features_cython(contour)
    features[15:25] = shape_features
    
    # 提取空间特征
    spatial_features = extract_spatial_features_cython(contour, h, w)
    features[25:32] = spatial_features
    
    return features

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_color_statistics_cython(np.ndarray[uint8_t, ndim=3] image):
    """Cython优化的颜色统计特征提取"""
    cdef int height = image.shape[0]
    cdef int width = image.shape[1]
    cdef int pixel_count = height * width
    
    cdef np.ndarray[float32_t, ndim=1] features = np.zeros(9, dtype=np.float32)
    
    cdef double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0
    cdef double r_sq_sum = 0.0, g_sq_sum = 0.0, b_sq_sum = 0.0
    cdef double r_min = 255.0, g_min = 255.0, b_min = 255.0
    cdef double r_max = 0.0, g_max = 0.0, b_max = 0.0
    
    cdef int i, j
    cdef uint8_t r, g, b
    
    # 第一遍：计算基本统计量
    for i in range(height):
        for j in range(width):
            r = image[i, j, 0]
            g = image[i, j, 1]
            b = image[i, j, 2]
            
            r_sum += r
            g_sum += g
            b_sum += b
            
            r_sq_sum += r * r
            g_sq_sum += g * g
            b_sq_sum += b * b
            
            if r < r_min: r_min = r
            if g < g_min: g_min = g
            if b < b_min: b_min = b
            if r > r_max: r_max = r
            if g > g_max: g_max = g
            if b > b_max: b_max = b
    
    # 均值
    features[0] = <float32_t>(r_sum / pixel_count)
    features[1] = <float32_t>(g_sum / pixel_count)
    features[2] = <float32_t>(b_sum / pixel_count)
    
    # 标准差
    features[3] = <float32_t>sqrt((r_sq_sum / pixel_count) - (features[0] * features[0]))
    features[4] = <float32_t>sqrt((g_sq_sum / pixel_count) - (features[1] * features[1]))
    features[5] = <float32_t>sqrt((b_sq_sum / pixel_count) - (features[2] * features[2]))
    
    # 范围
    features[6] = <float32_t>(r_max - r_min)
    features[7] = <float32_t>(g_max - g_min)
    features[8] = <float32_t>(b_max - b_min)
    
    return features

@cython.boundscheck(False)
@cython.wraparound(False)
def rgb_to_gray_cython(np.ndarray[uint8_t, ndim=3] image):
    """Cython优化的RGB转灰度"""
    cdef int height = image.shape[0]
    cdef int width = image.shape[1]
    cdef np.ndarray[uint8_t, ndim=2] gray = np.empty((height, width), dtype=np.uint8)
    
    cdef int i, j
    cdef uint8_t r, g, b
    
    for i in range(height):
        for j in range(width):
            r = image[i, j, 0]
            g = image[i, j, 1]
            b = image[i, j, 2]
            gray[i, j] = <uint8_t>(0.299 * r + 0.587 * g + 0.114 * b)
    
    return gray

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_texture_features_cython(np.ndarray[uint8_t, ndim=2] gray_image):
    """Cython优化的纹理特征提取"""
    cdef int height = gray_image.shape[0]
    cdef int width = gray_image.shape[1]
    
    cdef np.ndarray[float32_t, ndim=1] features = np.zeros(6, dtype=np.float32)
    
    cdef double gradient_sum = 0.0
    cdef double gradient_max = 0.0
    cdef double entropy_sum = 0.0
    cdef int gradient_count = 0
    
    # 梯度直方图
    cdef int grad_hist[8]  # 8个方向的梯度直方图
    cdef int k
    for k in range(8):
        grad_hist[k] = 0
    
    cdef int i, j
    cdef int dx, dy
    cdef double gradient, angle
    cdef int hist_bin
    cdef double total_grad = 0.0
    cdef double p
    
    # 计算梯度特征
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            # Sobel梯度
            dx = (gray_image[i-1, j+1] + 2*gray_image[i, j+1] + gray_image[i+1, j+1]) - \
                 (gray_image[i-1, j-1] + 2*gray_image[i, j-1] + gray_image[i+1, j-1])
            
            dy = (gray_image[i+1, j-1] + 2*gray_image[i+1, j] + gray_image[i+1, j+1]) - \
                 (gray_image[i-1, j-1] + 2*gray_image[i-1, j] + gray_image[i-1, j+1])
            
            gradient = sqrt(dx*dx + dy*dy)
            gradient_sum += gradient
            
            if gradient > gradient_max:
                gradient_max = gradient
            
            # 计算梯度方向
            if dx != 0:
                angle = atan2(dy, dx) * 180 / M_PI
                if angle < 0:
                    angle += 360
                hist_bin = <int>(angle / 45) % 8
                grad_hist[hist_bin] += 1
            
            gradient_count += 1
    
    # 平均梯度
    if gradient_count > 0:
        features[0] = <float32_t>(gradient_sum / gradient_count)
    
    # 最大梯度
    features[1] = <float32_t>gradient_max
    
    # 梯度方向熵
    for k in range(8):
        total_grad += grad_hist[k]
    
    if total_grad > 0:
        for k in range(8):
            p = grad_hist[k] / total_grad
            if p > 0:
                entropy_sum -= p * log(p)
    
    features[2] = <float32_t>entropy_sum
    
    # 简单的局部二值模式特征
    features[3] = <float32_t>calculate_lbp_feature_cython(gray_image)
    
    # 对比度和均匀性
    features[4] = <float32_t>(gradient_max / (features[0] + 1e-6))
    features[5] = <float32_t>(1.0 / (features[2] + 1e-6))
    
    return features

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_shape_features_cython(np.ndarray[float32_t, ndim=2] contour):
    """Cython优化的形状特征提取"""
    cdef int num_points = contour.shape[0]
    cdef np.ndarray[float32_t, ndim=1] features = np.zeros(10, dtype=np.float32)
    cdef double area, perimeter
    cdef double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9
    cdef int i
    cdef float x, y
    cdef double bbox_area
    cdef double m00, m10 = 0.0, m01 = 0.0, m20 = 0.0, m02 = 0.0, m11 = 0.0
    cdef double cx, cy, mu20, mu02, mu11

    if num_points < 3:
        return features
    
    # 计算面积和周长
    area = calculate_contour_area_cython(contour)
    perimeter = calculate_contour_perimeter_cython(contour)
    
    features[0] = <float32_t>area                    # 面积
    features[1] = <float32_t>perimeter               # 周长
    features[2] = <float32_t>(4 * M_PI * area / (perimeter * perimeter)) if perimeter > 0 else 0  # 圆形度
    
    # 计算紧密度
    for i in range(num_points):
        x = contour[i, 0]
        y = contour[i, 1]
        if x < min_x: min_x = x
        if x > max_x: max_x = x
        if y < min_y: min_y = y
        if y > max_y: max_y = y
    
    bbox_area = (max_x - min_x) * (max_y - min_y)
    features[3] = <float32_t>(area / bbox_area) if bbox_area > 0 else 0  # 紧密度
    
    # 计算长宽比
    features[4] = <float32_t>((max_x - min_x) / (max_y - min_y)) if (max_y - min_y) > 0 else 0
    
    # 计算矩特征
    m00 = area
    for i in range(num_points):
        x = contour[i, 0]
        y = contour[i, 1]
        m10 += x
        m01 += y
        m20 += x * x
        m02 += y * y
        m11 += x * y
    
    # 中心矩
    cx = m10 / m00
    cy = m01 / m00
    mu20 = m20 / m00 - cx * cx
    mu02 = m02 / m00 - cy * cy
    mu11 = m11 / m00 - cx * cy
    
    # Hu矩特征（简化版本）
    features[5] = <float32_t>(mu20 + mu02)                                      # Hu1
    features[6] = <float32_t>((mu20 - mu02) * (mu20 - mu02) + 4 * mu11 * mu11)  # Hu2
    features[7] = <float32_t>sqrt(fabs(mu20 - mu02))                           # 简化Hu3
    features[8] = <float32_t>(mu11)                                            # 相关性
    features[9] = <float32_t>(sqrt(mu20 * mu20 + mu02 * mu02))                 # 幅度
    
    return features

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_spatial_features_cython(np.ndarray[float32_t, ndim=2] contour, int height, int width):
    """Cython优化的空间特征提取"""
    cdef int num_points = contour.shape[0]
    cdef np.ndarray[float32_t, ndim=1] features = np.zeros(7, dtype=np.float32)
    cdef double cx = 0.0, cy = 0.0
    cdef int i
    cdef float x, y
    cdef double std_x = 0.0, std_y = 0.0

    if num_points == 0:
        return features
    
    # 计算质心
    for i in range(num_points):
        x = contour[i, 0]
        y = contour[i, 1]
        cx += x
        cy += y
    
    cx /= num_points
    cy /= num_points
    
    # 相对位置特征
    features[0] = <float32_t>(cx / width)    # 水平位置
    features[1] = <float32_t>(cy / height)   # 垂直位置
    
    # 距离图像边界的距离
    features[2] = <float32_t>(min(cx, width - cx) / width)     # 水平边界距离
    features[3] = <float32_t>(min(cy, height - cy) / height)   # 垂直边界距离
    
    # 形状复杂度（基于轮廓点分布）
    for i in range(num_points):
        x = contour[i, 0]
        y = contour[i, 1]
        std_x += (x - cx) * (x - cx)
        std_y += (y - cy) * (y - cy)
    
    std_x = sqrt(std_x / num_points)
    std_y = sqrt(std_y / num_points)
    
    features[4] = <float32_t>(std_x / width)   # 水平分布
    features[5] = <float32_t>(std_y / height)  # 垂直分布
    features[6] = <float32_t>(std_x / std_y) if std_y > 0 else 0  # 分布比
    
    return features

# 辅助函数
cdef double calculate_contour_area_cython(np.ndarray[float32_t, ndim=2] contour):
    """计算轮廓面积（鞋带公式）"""
    cdef int num_points = contour.shape[0]
    cdef double area = 0.0
    cdef int i, j
    
    for i in range(num_points):
        j = (i + 1) % num_points
        area += contour[i, 0] * contour[j, 1] - contour[j, 0] * contour[i, 1]
    
    return fabs(area) / 2.0

cdef double calculate_contour_perimeter_cython(np.ndarray[float32_t, ndim=2] contour):
    """计算轮廓周长"""
    cdef int num_points = contour.shape[0]
    cdef double perimeter = 0.0
    cdef int i, j
    cdef double dx, dy
    
    for i in range(num_points):
        j = (i + 1) % num_points
        dx = contour[j, 0] - contour[i, 0]
        dy = contour[j, 1] - contour[i, 1]
        perimeter += sqrt(dx * dx + dy * dy)
    
    return perimeter

cdef double calculate_lbp_feature_cython(np.ndarray[uint8_t, ndim=2] gray_image):
    """计算简化的LBP特征"""
    cdef int height = gray_image.shape[0]
    cdef int width = gray_image.shape[1]
    cdef double lbp_sum = 0.0
    cdef int count = 0
    cdef int i, j
    cdef uint8_t center
    cdef int pattern
    
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            center = gray_image[i, j]
            pattern = 0
            
            # 3x3邻域简化LBP
            if gray_image[i-1, j-1] >= center: pattern |= 1
            if gray_image[i-1, j] >= center: pattern |= 2
            if gray_image[i-1, j+1] >= center: pattern |= 4
            if gray_image[i, j+1] >= center: pattern |= 8
            if gray_image[i+1, j+1] >= center: pattern |= 16
            if gray_image[i+1, j] >= center: pattern |= 32
            if gray_image[i+1, j-1] >= center: pattern |= 64
            if gray_image[i, j-1] >= center: pattern |= 128
            
            lbp_sum += pattern
            count += 1
    
    return lbp_sum / count if count > 0 else 0.0
