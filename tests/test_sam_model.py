"""
SAM模型处理器单元测试
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.sam_model import SAMProcessor


class TestSAMProcessor:
    """SAM处理器测试类"""
    
    def setup_method(self):
        """测试前准备"""
        self.mock_model_path = "mock_model.pth"
        
    def test_initialization_default(self):
        """测试默认初始化"""
        processor = SAMProcessor()
        
        # 验证默认参数
        assert processor.device in ["cuda", "cpu"]
        assert processor.model_type == "vit_h"
        assert processor.model is None
        assert processor.predictor is None
        
    def test_initialization_custom_params(self):
        """测试自定义参数初始化"""
        # 测试不同模型类型
        for model_type in ["vit_h", "vit_l", "vit_b"]:
            processor = SAMProcessor(
                model_path=self.mock_model_path,
                model_type=model_type,
                device="cpu"
            )
            assert processor.model_type == model_type
            assert processor.device == "cpu"
            assert processor.model_path == self.mock_model_path
            
    def test_device_auto_detection(self):
        """测试设备自动检测"""
        with patch('torch.cuda.is_available', return_value=True):
            processor = SAMProcessor()
            assert processor.device == "cuda"
            
        with patch('torch.cuda.is_available', return_value=False):
            processor = SAMProcessor()
            assert processor.device == "cpu"
    
    @patch('app.core.sam_model.sam_model_registry')
    def test_model_loading_success(self, mock_registry):
        """测试模型成功加载"""
        # 模拟模型和预测器
        mock_model = Mock()
        mock_predictor = Mock()
        
        # 模拟sam_model_registry的字典访问
        mock_registry.__getitem__ = Mock(return_value=Mock(return_value=mock_model))
        
        processor = SAMProcessor(model_path=self.mock_model_path)
        
        # 模拟predictor的创建
        with patch('app.core.sam_model.SamPredictor', return_value=mock_predictor):
            success = processor.load_model()
        
        # 验证模型被正确加载
        assert success is True
        assert processor.model is not None
        assert processor.predictor == mock_predictor
        
    def test_model_loading_failure(self):
        """测试模型加载失败"""
        processor = SAMProcessor(model_path="nonexistent.pth")
        
        # 测试加载不存在的模型文件
        with pytest.raises(Exception):
            processor.load_model()
    
    def test_segmentation_with_mock_predictor(self):
        """使用模拟预测器测试分割功能"""
        processor = SAMProcessor()
        
        # 创建模拟预测器
        mock_predictor = Mock()
        mock_masks = np.random.rand(1, 100, 100).astype(np.float32)
        mock_scores = np.array([0.95])
        
        mock_predictor.predict.return_value = (mock_masks, mock_scores, None)
        mock_predictor.set_image = Mock()
        processor.predictor = mock_predictor
        
        # 测试分割
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        points = [[50, 50]]
        labels = [1]
        
        result = processor.segment(
            image=test_image,
            points=points,
            labels=labels
        )
        
        # 验证分割结果
        assert 'masks' in result
        assert 'scores' in result
        assert 'processing_time' in result
        assert len(result['masks']) > 0
        
        # 验证predictor被正确调用
        mock_predictor.set_image.assert_called_once()
        mock_predictor.predict.assert_called_once()
    
    def test_segmentation_with_boxes(self):
        """测试使用框提示的分割"""
        processor = SAMProcessor()
        
        # 创建模拟预测器
        mock_predictor = Mock()
        mock_predictor.predict.return_value = (
            np.random.rand(1, 100, 100).astype(np.float32),
            np.array([0.95]),
            None
        )
        mock_predictor.set_image = Mock()
        processor.predictor = mock_predictor
        
        # 测试使用框分割
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        boxes = [[10, 10, 90, 90]]
        
        result = processor.segment(
            image=test_image,
            boxes=boxes
        )
        
        # 验证分割结果
        assert 'masks' in result
        assert 'scores' in result
        assert len(result['masks']) > 0
    
    def test_automatic_segmentation(self):
        """测试自动分割功能"""
        processor = SAMProcessor()
        
        # 创建模拟预测器
        mock_predictor = Mock()
        mock_predictor.predict.return_value = (
            np.random.rand(3, 100, 100).astype(np.float32),
            np.array([0.95, 0.85, 0.75]),
            None
        )
        mock_predictor.set_image = Mock()
        processor.predictor = mock_predictor
        
        # 测试自动分割
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # 检查是否存在segment_automatically方法
        if hasattr(processor, 'segment_automatically'):
            result = processor.segment_automatically(test_image)
            assert 'masks' in result
            assert 'scores' in result
        else:
            # 如果没有自动分割方法，使用普通分割
            result = processor.segment(test_image)
            assert 'masks' in result
            assert 'scores' in result
    
    def test_mask_processing(self):
        """测试掩膜处理功能"""
        processor = SAMProcessor()
        
        # 创建测试掩膜
        test_masks = np.random.rand(2, 100, 100).astype(np.float32)
        test_scores = np.array([0.95, 0.85])
        
        # 测试掩膜处理
        result = processor._process_masks(
            np.zeros((100, 100, 3)),
            test_masks,
            test_scores
        )
        
        # 验证处理结果
        assert 'masks' in result
        assert 'scores' in result
        assert 'bounding_boxes' in result
        assert 'areas' in result
        assert len(result['masks']) == 2


@pytest.mark.slow
def test_performance_benchmark():
    """性能基准测试（标记为慢速测试）"""
    processor = SAMProcessor()
    
    # 创建大型测试图像
    large_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    import time
    start_time = time.time()
    
    # 测试分割性能
    with patch('app.core.sam_model.SamPredictor') as mock_predictor_class:
        mock_predictor = Mock()
        mock_predictor.predict.return_value = (
            np.random.rand(1, 512, 512).astype(np.float32),
            np.array([0.95]),
            None
        )
        mock_predictor.set_image = Mock()
        mock_predictor_class.return_value = mock_predictor
        
        processor.predictor = mock_predictor
        result = processor.segment(large_image)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # 验证处理时间在合理范围内
    assert processing_time < 5.0  # 5秒内完成
    assert 'masks' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])