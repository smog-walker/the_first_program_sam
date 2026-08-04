"""
后台工作线程单元测试
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock
from PySide6.QtCore import QThread, Signal
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.background_worker import SegmentationWorker, ModelLoadingWorker


class TestSegmentationWorker:
    """分割工作线程测试类"""
    
    def setup_method(self):
        """测试前准备"""
        self.mock_sam_processor = Mock()
        self.mock_sam_processor.segment_image.return_value = {
            'masks': Mock(),
            'scores': [0.95],
            'logits': Mock()
        }
        
    def test_initialization(self):
        """测试初始化"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 验证信号定义
        assert hasattr(worker, 'progress')
        assert hasattr(worker, 'finished')
        assert hasattr(worker, 'error')
        
        # 验证属性设置
        assert worker.sam_processor == self.mock_sam_processor
        assert worker.is_cancelled is False
        
    def test_segmentation_success(self):
        """测试成功分割"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 模拟图像和参数
        test_image = Mock()
        input_points = [[50, 50]]
        input_labels = [1]
        
        # 执行分割
        worker.perform_segmentation(test_image, input_points, input_labels)
        
        # 验证处理器被正确调用
        self.mock_sam_processor.segment_image.assert_called_once_with(
            image=test_image,
            input_points=input_points,
            input_labels=input_labels
        )
        
    def test_segmentation_with_progress(self):
        """测试带进度报告的分割"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 模拟进度信号
        progress_signals = []
        worker.progress.connect(lambda value, message: progress_signals.append((value, message)))
        
        # 执行分割
        worker.perform_segmentation(Mock(), [[50, 50]], [1])
        
        # 验证进度信号被发射
        assert len(progress_signals) > 0
        
        # 验证进度值在合理范围内
        for progress_value, message in progress_signals:
            assert 0 <= progress_value <= 100
            assert isinstance(message, str)
            
    def test_cancellation(self):
        """测试取消操作"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 设置取消标志
        worker.cancel()
        assert worker.is_cancelled is True
        
        # 验证取消后不会执行分割
        worker.perform_segmentation(Mock(), [[50, 50]], [1])
        
        # 验证分割方法没有被调用（因为被取消了）
        self.mock_sam_processor.segment_image.assert_not_called()
        
    def test_error_handling(self):
        """测试错误处理"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 模拟处理器抛出异常
        self.mock_sam_processor.segment_image.side_effect = Exception("分割失败")
        
        # 模拟错误信号
        error_messages = []
        worker.error.connect(lambda message: error_messages.append(message))
        
        # 执行分割（应该触发错误）
        worker.perform_segmentation(Mock(), [[50, 50]], [1])
        
        # 验证错误信号被发射
        assert len(error_messages) == 1
        assert "分割失败" in error_messages[0]
        
    def test_batch_segmentation(self):
        """测试批量分割"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 创建批量图像和参数
        batch_images = [Mock(), Mock(), Mock()]
        batch_points = [[[50, 50]], [[100, 100]], [[150, 150]]]
        batch_labels = [[1], [1], [1]]
        
        # 执行批量分割
        results = worker.perform_batch_segmentation(batch_images, batch_points, batch_labels)
        
        # 验证结果数量
        assert len(results) == 3
        
        # 验证每个图像都被处理
        assert self.mock_sam_processor.segment_image.call_count == 3
        
    @patch('time.sleep')
    def test_progress_reporting(self, mock_sleep):
        """测试进度报告机制"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 收集进度信号
        progress_data = []
        worker.progress.connect(lambda value, message: progress_data.append((value, message)))
        
        # 执行分割
        worker.perform_segmentation(Mock(), [[50, 50]], [1])
        
        # 验证进度报告
        assert len(progress_data) > 0
        
        # 验证进度值递增
        progress_values = [data[0] for data in progress_data]
        assert all(progress_values[i] <= progress_values[i+1] 
                  for i in range(len(progress_values)-1))
        
    def test_thread_safety(self):
        """测试线程安全性"""
        worker = SegmentationWorker(self.mock_sam_processor)
        
        # 验证线程状态
        assert isinstance(worker, QThread)
        assert worker.isRunning() is False
        
        # 测试线程启动和停止
        worker.start()
        assert worker.isRunning() is True
        
        worker.quit()
        worker.wait(1000)  # 等待线程结束
        assert worker.isRunning() is False


class TestModelLoadingWorker:
    """模型加载工作线程测试类"""
    
    def setup_method(self):
        """测试前准备"""
        self.mock_model_path = "mock_model.pth"
        self.mock_model_type = "vit_b"
        
    def test_initialization(self):
        """测试初始化"""
        worker = ModelLoadingWorker(self.mock_model_path, self.mock_model_type)
        
        # 验证属性设置
        assert worker.model_path == self.mock_model_path
        assert worker.model_type == self.mock_model_type
        assert worker.loaded_model is None
        
        # 验证信号定义
        assert hasattr(worker, 'progress')
        assert hasattr(worker, 'finished')
        assert hasattr(worker, 'error')
        
    @patch('app.core.background_worker.SAMProcessor')
    def test_model_loading_success(self, mock_sam_processor_class):
        """测试成功加载模型"""
        # 模拟SAM处理器
        mock_processor = Mock()
        mock_sam_processor_class.return_value = mock_processor
        
        worker = ModelLoadingWorker(self.mock_model_path, self.mock_model_type)
        
        # 模拟进度信号
        progress_signals = []
        worker.progress.connect(lambda value, message: progress_signals.append((value, message)))
        
        # 执行模型加载
        result = worker.load_model()
        
        # 验证结果
        assert result == mock_processor
        assert worker.loaded_model == mock_processor
        
        # 验证处理器被正确创建
        mock_sam_processor_class.assert_called_once_with(
            model_path=self.mock_model_path,
            model_type=self.mock_model_type
        )
        
        # 验证进度报告
        assert len(progress_signals) > 0
        
    @patch('app.core.background_worker.SAMProcessor')
    def test_model_loading_failure(self, mock_sam_processor_class):
        """测试模型加载失败"""
        # 模拟加载失败
        mock_sam_processor_class.side_effect = Exception("模型文件不存在")
        
        worker = ModelLoadingWorker(self.mock_model_path, self.mock_model_type)
        
        # 模拟错误信号
        error_messages = []
        worker.error.connect(lambda message: error_messages.append(message))
        
        # 执行模型加载（应该失败）
        result = worker.load_model()
        
        # 验证结果
        assert result is None
        assert worker.loaded_model is None
        
        # 验证错误信号被发射
        assert len(error_messages) == 1
        assert "模型文件不存在" in error_messages[0]
        
    def test_cancellation_during_loading(self):
        """测试加载过程中的取消"""
        worker = ModelLoadingWorker(self.mock_model_path, self.mock_model_type)
        
        # 设置取消标志
        worker.cancel()
        
        # 执行模型加载（应该被取消）
        result = worker.load_model()
        
        # 验证加载被取消
        assert result is None
        assert worker.loaded_model is None


@pytest.mark.integration
def test_worker_integration():
    """工作线程集成测试"""
    # 测试模型加载和分割的完整流程
    
    # 1. 加载模型
    model_worker = ModelLoadingWorker("mock_path.pth", "vit_b")
    
    with patch('app.core.background_worker.SAMProcessor') as mock_processor_class:
        mock_processor = Mock()
        mock_processor_class.return_value = mock_processor
        
        loaded_model = model_worker.load_model()
        assert loaded_model == mock_processor
        
    # 2. 使用加载的模型进行分割
    segmentation_worker = SegmentationWorker(mock_processor)
    
    # 模拟分割结果
    mock_processor.segment_image.return_value = {
        'masks': Mock(),
        'scores': [0.92],
        'logits': Mock()
    }
    
    # 执行分割
    test_image = Mock()
    result = segmentation_worker.perform_segmentation(test_image, [[50, 50]], [1])
    
    # 验证分割结果
    assert result is not None
    assert 'scores' in result
    assert result['scores'][0] == 0.92


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])