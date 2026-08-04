"""
图像处理器Cython优化版本
加速图像预处理和后处理操作
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport exp, sqrt, fabs
from cython.parallel import prange

# 定义数据类型
DTYPE = np.uint8
ctypedef np.uint8_t DTYPE_t

ctypedef fused numeric_t:
    np.uint8_t
    np.float32_t

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def enhance_contrast_cython(np.ndarray[np.uint8_t, ndim=3] image):
    """Cython优化的对比度增强"""
    cdef int height = image.shape[0]
    cdef int width = image.shape[1]
    cdef int channels = image.shape[2]
    
    # 转换为LAB色彩空间
    cdef np.ndarray[np.uint8_t, ndim=3] lab_image = np.empty((height, width, 3), dtype=np.uint8)
    cdef np.ndarray[np.uint8_t, ndim=2] l_channel = np.empty((height, width), dtype=np.uint8)
    
    # 简单的BGR到LAB转换（简化版本）
    cdef int i, j, k
    cdef np.uint8_t r, g, b
    cdef double l_val
    cdef np.ndarray[np.uint8_t, ndim=2] enhanced_l
    cdef np.ndarray[np.uint8_t, ndim=3] result = np.empty((height, width, 3), dtype=np.uint8)
    
    for i in range(height):
        for j in range(width):
            # 获取BGR值
            b = image[i, j, 0]
            g = image[i, j, 1]
            r = image[i, j, 2]
            
            # 简化RGB到LAB转换
            l_val = 0.299 * r + 0.587 * g + 0.114 * b
            
            # CLAHE算法（简化版本）
            l_channel[i, j] = <np.uint8_t>min(255, max(0, l_val))
    
    # 应用直方图均衡化
    enhanced_l = apply_histogram_equalization(l_channel)
    
    # 合并回BGR图像
    for i in range(height):
        for j in range(width):
            result[i, j, 0] = enhanced_l[i, j]  # B
            result[i, j, 1] = enhanced_l[i, j]  # G
            result[i, j, 2] = enhanced_l[i, j]  # R
    
    return result

@cython.boundscheck(False)
@cython.wraparound(False)
def apply_histogram_equalization(np.ndarray[np.uint8_t, ndim=2] image):
    """Cython优化的直方图均衡化"""
    cdef int height = image.shape[0]
    cdef int width = image.shape[1]
    
    # 计算直方图
    cdef int[256] hist
    cdef int i, j, pixel_value
    cdef double[256] cdf
    cdef int total_pixels = height * width
    cdef double sum_val = 0.0
    cdef int new_value
    cdef np.ndarray[np.uint8_t, ndim=2] result = np.empty((height, width), dtype=np.uint8)
    
    # 初始化直方图
    for i in range(256):
        hist[i] = 0
    
    # 统计直方图
    for i in range(height):
        for j in range(width):
            pixel_value = image[i, j]
            hist[pixel_value] += 1
    
    # 计算累积分布函数
    for i in range(256):
        sum_val += hist[i]
        cdf[i] = sum_val / total_pixels
    
    # 应用直方图均衡化
    for i in range(height):
        for j in range(width):
            pixel_value = image[i, j]
            new_value = <int>(cdf[pixel_value] * 255)
            result[i, j] = <np.uint8_t>min(255, max(0, new_value))
    
    return result

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fast_resize_cython(np.ndarray[numeric_t, ndim=3] image, int new_width, int new_height):
    """Cython优化的图像缩放"""
    cdef int orig_height = image.shape[0]
    cdef int orig_width = image.shape[1]
    cdef int channels = image.shape[2]
    
    # 创建结果数组
    cdef np.ndarray[numeric_t, ndim=3] result
    
    if numeric_t is np.uint8_t:
        result = np.empty((new_height, new_width, channels), dtype=np.uint8)
    else:
        result = np.empty((new_height, new_width, channels), dtype=np.float32)
    
    # 计算缩放比例
    cdef double scale_x = <double>orig_width / new_width
    cdef double scale_y = <double>orig_height / new_height
    
    cdef int x, y, c
    cdef int src_x, src_y
    cdef double fx, fy
    cdef double dx, dy
    cdef numeric_t p1, p2, p3, p4
    cdef double interpolated
    
    # 双线性插值缩放
    for y in prange(new_height, nogil=True):
        for x in range(new_width):
            fx = (x + 0.5) * scale_x - 0.5
            fy = (y + 0.5) * scale_y - 0.5
            
            src_x = <int>fx
            src_y = <int>fy
            
            # 边界检查
            if src_x < 0:
                src_x = 0
            if src_y < 0:
                src_y = 0
            if src_x >= orig_width - 1:
                src_x = orig_width - 2
            if src_y >= orig_height - 1:
                src_y = orig_height - 2
            
            # 双线性插值权重
            dx = fx - src_x
            dy = fy - src_y
            
            for c in range(channels):
                # 四个相邻像素
                p1 = image[src_y, src_x, c]
                p2 = image[src_y, src_x + 1, c]
                p3 = image[src_y + 1, src_x, c]
                p4 = image[src_y + 1, src_x + 1, c]
                
                # 双线性插值
                interpolated = (1 - dx) * (1 - dy) * p1 + \
                                         dx * (1 - dy) * p2 + \
                                         (1 - dx) * dy * p3 + \
                                         dx * dy * p4
                
                if numeric_t is np.uint8_t:
                    result[y, x, c] = <np.uint8_t>min(255, max(0, interpolated))
                else:
                    result[y, x, c] = <np.float32_t>interpolated
    
    return result

@cython.boundscheck(False)
@cython.wraparound(False)
def extract_color_features_cython(np.ndarray[np.uint8_t, ndim=3] image_region):
    """Cython优化的颜色特征提取"""
    cdef int height = image_region.shape[0]
    cdef int width = image_region.shape[1]
    
    # 特征数组：均值、标准差、直方图
    cdef np.ndarray[np.float32_t, ndim=1] features = np.zeros(9, dtype=np.float32)
    
    cdef double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0
    cdef double r_sq_sum = 0.0, g_sq_sum = 0.0, b_sq_sum = 0.0
    cdef int pixel_count = height * width
    
    cdef int i, j
    cdef np.uint8_t r, g, b
    cdef int[3] r_hist
    cdef int[3] g_hist
    cdef int[3] b_hist

    r_hist[0] = 0; r_hist[1] = 0; r_hist[2] = 0
    g_hist[0] = 0; g_hist[1] = 0; g_hist[2] = 0
    b_hist[0] = 0; b_hist[1] = 0; b_hist[2] = 0
    
    # 计算均值和平方和
    for i in range(height):
        for j in range(width):
            r = image_region[i, j, 2]  # R通道
            g = image_region[i, j, 1]  # G通道
            b = image_region[i, j, 0]  # B通道
            
            r_sum += r
            g_sum += g
            b_sum += b
            
            r_sq_sum += r * r
            g_sq_sum += g * g
            b_sq_sum += b * b
            
            # 简单的三分位直方图
            r_hist[r // 86] += 1
            g_hist[g // 86] += 1
            b_hist[b // 86] += 1
    
    # 计算均值
    features[0] = <np.float32_t>(r_sum / pixel_count)
    features[1] = <np.float32_t>(g_sum / pixel_count)
    features[2] = <np.float32_t>(b_sum / pixel_count)
    
    # 计算标准差
    features[3] = <np.float32_t>sqrt((r_sq_sum / pixel_count) - (features[0] * features[0]))
    features[4] = <np.float32_t>sqrt((g_sq_sum / pixel_count) - (features[1] * features[1]))
    features[5] = <np.float32_t>sqrt((b_sq_sum / pixel_count) - (features[2] * features[2]))
    
    # 归一化直方图特征
    features[6] = <np.float32_t>(r_hist[0] / pixel_count)
    features[7] = <np.float32_t>(g_hist[1] / pixel_count)
    features[8] = <np.float32_t>(b_hist[2] / pixel_count)
    
    return features

@cython.boundscheck(False)
@cython.wraparound(False)
def calculate_texture_features_cython(np.ndarray[np.uint8_t, ndim=2] gray_image):
    """Cython优化的纹理特征提取"""
    cdef int height = gray_image.shape[0]
    cdef int width = gray_image.shape[1]
    
    # 简单的纹理特征：梯度幅值
    cdef np.ndarray[np.float32_t, ndim=1] features = np.zeros(3, dtype=np.float32)
    
    cdef double gradient_sum = 0.0
    cdef double gradient_max = 0.0
    cdef int gradient_count = 0
    
    cdef int i, j
    cdef int dx, dy
    cdef double gradient
    
    # 计算梯度特征
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            # Sobel算子近似
            dx = (gray_image[i-1, j+1] + 2*gray_image[i, j+1] + gray_image[i+1, j+1]) - \
                 (gray_image[i-1, j-1] + 2*gray_image[i, j-1] + gray_image[i+1, j-1])
            
            dy = (gray_image[i+1, j-1] + 2*gray_image[i+1, j] + gray_image[i+1, j+1]) - \
                 (gray_image[i-1, j-1] + 2*gray_image[i-1, j] + gray_image[i-1, j+1])
            
            gradient = sqrt(dx*dx + dy*dy)
            gradient_sum += gradient
            
            if gradient > gradient_max:
                gradient_max = gradient
            
            gradient_count += 1
    
    if gradient_count > 0:
        features[0] = <np.float32_t>(gradient_sum / gradient_count)  # 平均梯度
        features[1] = <np.float32_t>gradient_max                     # 最大梯度
        features[2] = <np.float32_t>(gradient_sum / (height * width)) # 梯度密度
    
    return features
