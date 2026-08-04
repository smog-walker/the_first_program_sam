"""
工具函数单元测试 - 基于实际utils.py文件
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import logging
import time

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.utils import (
    setup_logging, load_image, save_image, 
    preprocess_image, enhance_contrast, remove_noise, extract_contours,
    calculate_bbox, calculate_area, overlay_mask, create_color_palette,
    format_file_size, get_image_info, validate_image_file, Timer
)


class TestImageLoadingSaving:
    """图像加载和保存测试类"""
    
    def test_load_image_success(self, temp_image_file):
        """测试成功加载图像"""
        image_array = load_image(temp_image_file)
        
        # 验证加载结果
        assert image_array is not None
        assert isinstance(image_array, np.ndarray)
        assert len(image_array.shape) == 3  # 应该是3维彩色图
        assert image_array.shape[2] == 3    # 应该是RGB三通道
        
    def test_load_image_nonexistent(self):
        """测试加载不存在的图像"""
        result = load_image("nonexistent_image.jpg")
        assert result is None
        
    def test_load_image_invalid_format(self):
        """测试加载无效格式"""
        # 创建无效图像文件
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp_file:
            tmp_file.write(b"This is not an image")
            tmp_file.flush()
            
            result = load_image(tmp_file.name)
            assert result is None
            
            os.unlink(tmp_file.name)
            
    def test_save_image_success(self, sample_image_array, tmp_path):
        """测试成功保存图像"""
        save_path = tmp_path / "test_save.png"
        
        # 注意：实际的save_image函数没有返回值，我们需要检查文件是否创建
        save_image(sample_image_array, str(save_path))
        
        # 验证保存结果
        assert save_path.exists()
        
        # 验证保存的图像可以重新加载
        loaded = load_image(str(save_path))
        assert loaded is not None
        assert loaded.shape == sample_image_array.shape


class TestImageProcessing:
    """图像处理测试类"""
    
    def test_preprocess_image(self, sample_image_array):
        """测试图像预处理"""
        # 测试无目标尺寸的预处理
        processed = preprocess_image(sample_image_array)
        
        # 验证预处理结果
        assert processed.dtype == np.float32
        assert np.min(processed) >= 0.0
        assert np.max(processed) <= 1.0
        assert processed.shape == sample_image_array.shape
        
        # 测试带目标尺寸的预处理
        target_size = (100, 100)
        processed_resized = preprocess_image(sample_image_array, target_size)
        
        # 验证尺寸调整
        assert processed_resized.shape[:2] == (100, 100)
        
    def test_enhance_contrast(self, sample_image_array):
        """测试对比度增强"""
        enhanced = enhance_contrast(sample_image_array, factor=1.5)
        
        # 验证增强结果
        assert enhanced.shape == sample_image_array.shape
        assert enhanced.dtype == sample_image_array.dtype
        
    def test_remove_noise(self, sample_image_array):
        """测试噪声去除"""
        # 添加一些噪声
        noisy_image = sample_image_array.copy()
        noisy_image[::10, ::10] = 255  # 添加一些白点噪声
        
        denoised = remove_noise(noisy_image, kernel_size=3)
        
        # 验证去噪结果
        assert denoised.shape == noisy_image.shape
        assert denoised.dtype == noisy_image.dtype


class TestContourProcessing:
    """轮廓处理测试类"""
    
    def test_extract_contours(self):
        """测试轮廓提取"""
        # 创建测试掩模
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:40, 20:40] = 1  # 创建一个矩形区域
        
        contours = extract_contours(mask)
        
        # 验证轮廓提取结果
        assert isinstance(contours, list)
        assert len(contours) > 0
        
        # 验证每个轮廓都是numpy数组
        for contour in contours:
            assert isinstance(contour, np.ndarray)
            assert len(contour.shape) == 3  # 应该是3维数组
            
    def test_calculate_bbox(self):
        """测试边界框计算"""
        # 创建测试轮廓（矩形）
        contour = np.array([[[10, 10]], [[10, 30]], [[30, 30]], [[30, 10]]])
        
        bbox = calculate_bbox(contour)
        
        # 验证边界框结果
        assert len(bbox) == 4
        assert bbox == (10, 10, 30, 30)  # (x1, y1, x2, y2)
        
    def test_calculate_area(self):
        """测试面积计算"""
        # 创建测试轮廓（矩形）
        contour = np.array([[[10, 10]], [[10, 30]], [[30, 30]], [[30, 10]]])
        
        area = calculate_area(contour)
        
        # 验证面积结果
        assert area == 400.0  # 20x20的矩形面积


class TestImageVisualization:
    """图像可视化测试类"""
    
    def test_overlay_mask(self, sample_image_array, sample_mask_array):
        """测试掩膜叠加"""
        # 创建彩色掩膜
        result = overlay_mask(sample_image_array, sample_mask_array, color=(255, 0, 0))
        
        # 验证叠加结果
        assert result.shape == sample_image_array.shape
        assert result.dtype == sample_image_array.dtype
        
    def test_create_color_palette(self):
        """测试颜色调色板创建"""
        colors = create_color_palette(5)
        
        # 验证调色板结果
        assert isinstance(colors, list)
        assert len(colors) == 5
        
        # 验证每个颜色都是RGB元组
        for color in colors:
            assert isinstance(color, tuple)
            assert len(color) == 3
            assert all(0 <= c <= 255 for c in color)


class TestUtilityFunctions:
    """工具函数测试类"""
    
    def test_format_file_size(self):
        """测试文件大小格式化"""
        # 测试字节
        assert format_file_size(500) == "500.00 B"
        
        # 测试KB
        assert format_file_size(1500) == "1.46 KB"
        
        # 测试MB
        assert format_file_size(1500000) == "1.43 MB"
        
        # 测试GB
        assert format_file_size(1500000000) == "1.40 GB"
        
    def test_get_image_info(self, temp_image_file):
        """测试获取图片信息"""
        info = get_image_info(temp_image_file)
        
        # 验证信息包含必要的键
        expected_keys = ['format', 'size', 'mode', 'file_size']
        for key in expected_keys:
            assert key in info
            
    def test_validate_image_file(self, temp_image_file):
        """测试图片文件验证"""
        # 测试有效文件
        assert validate_image_file(temp_image_file) is True
        
        # 测试无效文件
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp_file:
            tmp_file.write(b"invalid image")
            tmp_file.flush()
            
            assert validate_image_file(tmp_file.name) is False
            os.unlink(tmp_file.name)


class TestTimer:
    """计时器测试类"""
    
    def test_timer_context_manager(self):
        """测试计时器上下文管理器"""
        with Timer("测试计时器") as timer:
            time.sleep(0.1)  # 模拟耗时操作
            
        # 验证计时器工作正常
        assert timer.elapsed() > 0.1
        
    def test_timer_elapsed(self):
        """测试计时器已用时间"""
        timer = Timer()
        
        # 测试未启动的计时器
        assert timer.elapsed() == 0
        
        # 测试启动后的计时器
        timer.start_time = time.time()
        time.sleep(0.1)
        
        assert timer.elapsed() > 0.1


class TestLoggingUtils:
    """日志工具函数测试类"""
    
    def test_setup_logging(self):
        """测试日志设置"""
        # 备份当前日志配置
        original_handlers = logging.root.handlers.copy()
        
        try:
            # 设置日志
            setup_logging(level=logging.DEBUG)
            
            # 验证日志配置
            assert logging.getLogger().level == logging.DEBUG
            
            # 验证处理器数量
            handlers = logging.getLogger().handlers
            assert len(handlers) >= 1
            
            # 测试日志输出
            test_logger = logging.getLogger("test_logger")
            test_logger.debug("测试调试信息")
            test_logger.info("测试信息")
            test_logger.warning("测试警告")
            test_logger.error("测试错误")
            
        finally:
            # 恢复原始日志配置
            logging.root.handlers = original_handlers


@pytest.mark.integration
def test_utils_integration():
    """工具函数集成测试"""
    # 测试完整的图像处理流程
    
    # 1. 创建测试图像
    test_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    
    # 2. 预处理
    processed = preprocess_image(test_image, (100, 100))
    assert processed.dtype == np.float32
    assert processed.shape[:2] == (100, 100)
    
    # 3. 增强对比度
    enhanced = enhance_contrast((processed * 255).astype(np.uint8), factor=1.2)
    assert enhanced.shape == (100, 100, 3)
    
    # 4. 保存图像
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        tmp_file.close()
        
        save_image(enhanced, tmp_file.name)
        
        # 5. 重新加载
        loaded = load_image(tmp_file.name)
        assert loaded is not None
        
        os.unlink(tmp_file.name)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])