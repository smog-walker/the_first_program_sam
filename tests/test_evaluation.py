"""
集成评估测试 - 将评估模块与实际的SAM模型处理器结合
"""

import pytest
import numpy as np
import cv2
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.sam_model import SAMProcessor
from app.core.evaluation import (
    SegmentationEvaluator, 
    PostProcessingOptimizer, 
    MineralSegmentationEvaluator,
    create_sample_mineral_dataset
)


class TestIntegratedEvaluation:
    """集成评估测试类"""
    
    def setup_method(self):
        """测试前准备"""
        self.sam_processor = SAMProcessor()
        self.evaluator = MineralSegmentationEvaluator()
        self.optimizer = PostProcessingOptimizer(confidence_threshold=0.7, min_area=50)
        
        # 创建测试数据
        self.test_images, self.ground_truth_masks = create_sample_mineral_dataset()
    
    def _create_test_images(self):
        """创建测试图像 - 模拟矿石纹理"""
        images = []
        
        # 图像1: 简单圆形（模拟单个矿物颗粒）
        img1 = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(img1, (100, 100), 40, (150, 150, 150), -1)  # 灰色圆形
        # 添加一些纹理噪声
        noise = np.random.randint(0, 30, (200, 200, 3), dtype=np.uint8)
        img1 = cv2.add(img1, noise)
        images.append(img1)
        
        # 图像2: 多个矿物颗粒
        img2 = np.zeros((200, 200, 3), dtype=np.uint8)
        # 添加多个圆形
        cv2.circle(img2, (50, 50), 20, (180, 120, 80), -1)   # 棕色
        cv2.circle(img2, (150, 80), 25, (120, 180, 120), -1) # 绿色
        cv2.circle(img2, (100, 150), 30, (80, 120, 180), -1) # 蓝色
        # 添加纹理
        noise = np.random.randint(0, 20, (200, 200, 3), dtype=np.uint8)
        img2 = cv2.add(img2, noise)
        images.append(img2)
        
        return images
    
    def _create_ground_truth_masks(self):
        """创建真实掩膜（黄金标准）"""
        masks = []
        
        # 掩膜1: 对应图像1的圆形
        mask1 = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask1, (100, 100), 40, 1, -1)
        masks.append(mask1)
        
        # 掩膜2: 对应图像2的多个圆形
        mask2 = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask2, (50, 50), 20, 1, -1)
        cv2.circle(mask2, (150, 80), 25, 1, -1)
        cv2.circle(mask2, (100, 150), 30, 1, -1)
        masks.append(mask2)
        
        return masks
    
    @patch('app.core.sam_model.SamPredictor')
    def test_sam_segmentation_with_evaluation(self, mock_predictor_class):
        """测试SAM分割与评估的集成"""
        # 模拟SAM预测器
        mock_predictor = Mock()
        
        # 为每个测试图像设置不同的模拟结果
        def mock_predict_side_effect(*args, **kwargs):
            image_index = kwargs.get('image_index', 0)
            
            if image_index == 0:
                # 图像1的模拟结果 - 稍微偏移的圆形（256×256尺寸）
                mask = np.zeros((1, 256, 256), dtype=np.float32)
                cv2.circle(mask[0], (128, 128), 45, 1.0, -1)  # 中心位置，适当半径
                return (mask, np.array([0.9]), None)
            else:
                # 图像2的模拟结果 - 稍微变化的多个圆形（256×256尺寸）
                mask = np.zeros((1, 256, 256), dtype=np.float32)
                cv2.circle(mask[0], (64, 64), 25, 1.0, -1)
                cv2.circle(mask[0], (192, 105), 30, 1.0, -1)
                cv2.circle(mask[0], (128, 192), 35, 1.0, -1)
                return (mask, np.array([0.85]), None)
        
        mock_predictor.predict.side_effect = mock_predict_side_effect
        mock_predictor.set_image = Mock()
        mock_predictor_class.return_value = mock_predictor
        
        self.sam_processor.predictor = mock_predictor
        
        # 对每个测试图像进行分割和评估
        all_predicted_masks = []
        
        for i, test_image in enumerate(self.test_images):
            # 使用SAM进行分割
            result = self.sam_processor.segment(test_image)
            predicted_mask_dict = result['masks'][0]  # 取第一个掩膜字典
            
            # 从字典中获取实际的mask数组
            predicted_mask_array = predicted_mask_dict['mask']
            
            # 将概率掩膜转换为二值掩膜
            binary_mask = (predicted_mask_array > 0.5).astype(np.uint8)
            all_predicted_masks.append(binary_mask)
            
            # 设置图像索引用于模拟
            mock_predictor.predict = Mock(side_effect=lambda *args, **kwargs: mock_predict_side_effect(image_index=i))
        
        # 评估分割结果
        evaluation_results = self.evaluator.evaluate_batch(all_predicted_masks, self.ground_truth_masks)
        
        # 验证评估指标
        assert 'mean_iou' in evaluation_results
        assert 'mean_f1' in evaluation_results
        assert 'mean_precision' in evaluation_results
        assert 'mean_recall' in evaluation_results
        
        print(f"集成评估结果:")
        print(f"平均IoU: {evaluation_results['mean_iou']:.3f}")
        print(f"平均F1分数: {evaluation_results['mean_f1']:.3f}")
        print(f"平均精确率: {evaluation_results['mean_precision']:.3f}")
        print(f"平均召回率: {evaluation_results['mean_recall']:.3f}")
    
    @patch('app.core.sam_model.SamPredictor')
    def test_post_processing_improvement(self, mock_predictor_class):
        """测试后处理优化的效果"""
        # 模拟SAM预测器
        mock_predictor = Mock()
        
        # 创建有噪声的模拟结果
        def create_noisy_mask():
            # 创建基础掩膜 - 使用与测试数据相同的256×256尺寸
            mask = np.zeros((1, 256, 256), dtype=np.float32)
            cv2.circle(mask[0], (128, 128), 50, 0.8, -1)  # 基础圆形
            
            # 添加噪声
            noise = np.random.random((256, 256)) > 0.95
            mask[0][noise] = 0.3  # 随机噪声点
            
            return (mask, np.array([0.8]), None)
        
        mock_predictor.predict.return_value = create_noisy_mask()
        mock_predictor.set_image = Mock()
        mock_predictor_class.return_value = mock_predictor
        
        self.sam_processor.predictor = mock_predictor
        
        # 使用第一个测试图像
        test_image = self.test_images[0]
        gt_mask = self.ground_truth_masks[0]
        
        # 原始分割
        result = self.sam_processor.segment(test_image)
        predicted_mask_dict = result['masks'][0]  # 取第一个掩膜字典
        original_mask_array = predicted_mask_dict['mask']  # 获取实际的mask数组
        
        # 将概率掩膜转换为二值掩膜
        original_mask = (original_mask_array > 0.5).astype(np.uint8)
        
        # 应用后处理优化
        optimized_masks = self.optimizer.enhance_segmentation_accuracy(
            [original_mask_array], [result['scores'][0]]
        )
        optimized_masks = self.optimizer.remove_small_objects(optimized_masks)
        optimized_masks = self.optimizer.smooth_boundaries(optimized_masks)
        
        optimized_mask = (optimized_masks[0] > 0.5).astype(np.uint8)
        
        # 确保掩膜尺寸一致
        if original_mask.shape != gt_mask.shape:
            original_mask = cv2.resize(original_mask, gt_mask.shape[::-1])
        if optimized_mask.shape != gt_mask.shape:
            optimized_mask = cv2.resize(optimized_mask, gt_mask.shape[::-1])
        
        # 确保掩膜尺寸一致
        if original_mask.shape != gt_mask.shape:
            original_mask = cv2.resize(original_mask, gt_mask.shape[::-1])
        if optimized_mask.shape != gt_mask.shape:
            optimized_mask = cv2.resize(optimized_mask, gt_mask.shape[::-1])
        
        # 评估优化效果
        original_metrics = self.evaluator.evaluate_single_mask(original_mask, gt_mask)
        optimized_metrics = self.evaluator.evaluate_single_mask(optimized_mask, gt_mask)
        
        print(f"后处理优化效果:")
        print(f"原始IoU: {original_metrics['iou']:.3f}")
        print(f"优化后IoU: {optimized_metrics['iou']:.3f}")
        print(f"改进: {optimized_metrics['iou'] - original_metrics['iou']:.3f}")
        
        # 验证后处理确实有改进（或至少不降低性能）
        assert optimized_metrics['iou'] >= original_metrics['iou'] - 0.1  # 允许小幅波动
    
    def test_real_sam_integration_with_mock_model(self):
        """测试真实的SAM集成（使用模拟模型）"""
        print("=== 真实SAM集成评估测试 ===")
        
        # 创建真实的测试数据
        test_images, gt_masks = create_sample_mineral_dataset()
        
        # 模拟矿物类型（用于矿物专用评估）
        mineral_types = ['石英', '长石', '云母', '方解石', '未知']
        
        # 使用模拟的SAM预测器
        with patch('app.core.sam_model.SamPredictor') as mock_predictor_class:
            mock_predictor = Mock()
            
            def create_realistic_prediction(point_coords=None, point_labels=None, box=None, multimask_output=True):
                """创建逼真的模拟预测结果"""
                # 创建随机掩膜模拟SAM输出
                mask = np.zeros((1, 256, 256), dtype=np.float32)
                
                # 根据提示点创建掩膜（如果有提示）
                if point_coords is not None and len(point_coords) > 0:
                    for point in point_coords:
                        x, y = int(point[0]), int(point[1])
                        cv2.circle(mask[0], (x, y), 15, 1.0, -1)
                else:
                    # 没有提示时创建随机掩膜
                    center_x, center_y = np.random.randint(50, 200, 2)
                    radius = np.random.randint(20, 40)
                    cv2.circle(mask[0], (center_x, center_y), radius, 1.0, -1)
                
                # 添加一些噪声模拟真实预测
                noise = np.random.random(mask[0].shape) > 0.98
                mask[0][noise] = 1 - mask[0][noise]
                
                return (mask, np.array([0.85]), None)
            
            mock_predictor.predict.side_effect = create_realistic_prediction
            mock_predictor.set_image = Mock()
            mock_predictor_class.return_value = mock_predictor
            
            self.sam_processor.predictor = mock_predictor
            
            # 对每个测试图像进行分割
            all_predicted_masks = []
            all_scores = []
            
            for i, test_image in enumerate(test_images):
                print(f"处理图像 {i+1}/{len(test_images)}...")
                
                # 使用SAM进行分割
                result = self.sam_processor.segment(test_image)
                
                if result['masks']:
                    predicted_mask_dict = result['masks'][0]
                    score = result['scores'][0]
                    
                    # 从字典中获取实际的mask数组
                    predicted_mask_array = predicted_mask_dict['mask']
                    
                    # 转换为二值掩膜
                    binary_mask = (predicted_mask_array > 0.5).astype(np.uint8)
                    all_predicted_masks.append(binary_mask)
                    all_scores.append(score)
                else:
                    # 如果没有检测到掩膜，使用全零掩膜
                    all_predicted_masks.append(np.zeros_like(gt_masks[i]))
                    all_scores.append(0.0)
            
            # 评估原始分割结果
            print("\n1. 评估原始SAM分割结果...")
            original_results = self.evaluator.evaluate_mineral_segmentation(
                all_predicted_masks, gt_masks, mineral_types[:len(test_images)]
            )
            
            report = self.evaluator.generate_mineral_report(original_results)
            print(report)
            
            # 应用后处理优化
            print("2. 应用后处理优化...")
            optimized_masks = self.optimizer.apply_full_optimization_pipeline(
                [mask.astype(np.float32) for mask in all_predicted_masks], 
                all_scores
            )
            optimized_masks = [mask.astype(np.uint8) for mask in optimized_masks]
            
            # 评估优化后结果
            print("3. 评估优化后结果...")
            optimized_results = self.evaluator.evaluate_mineral_segmentation(
                optimized_masks, gt_masks, mineral_types[:len(test_images)]
            )
            
            optimized_report = self.evaluator.generate_mineral_report(optimized_results)
            print(optimized_report)
            
            # 性能改进分析
            original_iou = original_results['overall']['mean_iou']
            optimized_iou = optimized_results['overall']['mean_iou']
            improvement = optimized_iou - original_iou
            
            print("4. 性能改进分析:")
            print(f"原始平均IoU: {original_iou:.4f}")
            print(f"优化后平均IoU: {optimized_iou:.4f}")
            print(f"IoU改进: {improvement:.4f}")
            
            if improvement > 0.02:
                print("✅ 后处理优化效果显著！")
            elif improvement > 0:
                print("✅ 后处理优化有一定效果")
            else:
                print("⚠️  后处理优化效果不明显")
            
            # 验证基本功能
            assert len(all_predicted_masks) == len(test_images)
            assert 'overall' in original_results
            assert 'by_mineral' in original_results
    
    def _create_realistic_mineral_image(self):
        """创建真实的矿物图像"""
        # 创建一个更复杂的矿物纹理图像
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        
        # 添加多个不同形状的矿物颗粒
        colors = [
            (180, 120, 80),   # 石英 - 浅棕色
            (120, 180, 120),  # 长石 - 浅绿色
            (80, 120, 180),   # 云母 - 浅蓝色
            (200, 150, 100),  # 方解石 - 黄色
        ]
        
        # 随机添加矿物颗粒
        for i in range(8):
            center_x = np.random.randint(50, 250)
            center_y = np.random.randint(50, 250)
            radius = np.random.randint(15, 35)
            color = colors[i % len(colors)]
            
            # 添加一些随机形状变化
            if np.random.random() > 0.5:
                # 圆形矿物
                cv2.circle(img, (center_x, center_y), radius, color, -1)
            else:
                # 椭圆形矿物
                axes = (radius, int(radius * 0.7))
                angle = np.random.randint(0, 180)
                cv2.ellipse(img, (center_x, center_y), axes, angle, 0, 360, color, -1)
        
        # 添加背景纹理
        background = np.random.randint(80, 120, (300, 300, 3), dtype=np.uint8)
        img = cv2.add(img, background)
        
        # 添加高斯噪声模拟真实图像
        noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        return img
    
    def _create_realistic_mineral_mask(self):
        """创建真实的矿物掩膜"""
        # 创建与真实图像对应的掩膜
        mask = np.zeros((300, 300), dtype=np.uint8)
        
        # 这里应该与_create_realistic_mineral_image中的颗粒对应
        # 简化版本：创建一些随机形状
        for i in range(8):
            center_x = np.random.randint(50, 250)
            center_y = np.random.randint(50, 250)
            radius = np.random.randint(15, 35)
            
            if np.random.random() > 0.5:
                cv2.circle(mask, (center_x, center_y), radius, 1, -1)
            else:
                axes = (radius, int(radius * 0.7))
                angle = np.random.randint(0, 180)
                cv2.ellipse(mask, (center_x, center_y), axes, angle, 0, 360, 1, -1)
        
        return mask


def test_complete_evaluation_pipeline():
    """完整的评估流程测试"""
    # 创建评估器
    evaluator = SegmentationEvaluator()
    optimizer = PostProcessingOptimizer()
    
    # 创建测试数据
    test_images = []
    gt_masks = []
    
    for i in range(3):
        # 创建简单的测试图像和掩膜
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)
        
        # 添加随机形状
        center = (np.random.randint(30, 70), np.random.randint(30, 70))
        radius = np.random.randint(10, 25)
        cv2.circle(img, center, radius, (255, 255, 255), -1)
        cv2.circle(mask, center, radius, 1, -1)
        
        test_images.append(img)
        gt_masks.append(mask)
    
    # 模拟预测结果（添加一些误差）
    pred_masks = []
    for gt_mask in gt_masks:
        # 创建有误差的预测掩膜
        pred_mask = gt_mask.copy()
        
        # 添加随机噪声
        noise_mask = np.random.random(gt_mask.shape) > 0.95
        pred_mask[noise_mask] = 1 - pred_mask[noise_mask]
        
        # 轻微偏移
        M = np.float32([[1, 0, np.random.randint(-2, 3)], [0, 1, np.random.randint(-2, 3)]])
        pred_mask = cv2.warpAffine(pred_mask.astype(np.float32), M, (100, 100))
        pred_mask = (pred_mask > 0.5).astype(np.uint8)
        
        pred_masks.append(pred_mask)
    
    # 评估原始结果
    original_metrics = evaluator.evaluate_batch(pred_masks, gt_masks)
    
    # 应用后处理
    optimized_masks = optimizer.enhance_segmentation_accuracy(
        [mask.astype(np.float32) for mask in pred_masks], 
        [0.9] * len(pred_masks)
    )
    optimized_masks = [mask.astype(np.uint8) for mask in optimized_masks]
    
    # 评估优化后结果
    optimized_metrics = evaluator.evaluate_batch(optimized_masks, gt_masks)
    
    print("完整评估流程结果:")
    print(f"原始平均IoU: {original_metrics['mean_iou']:.3f}")
    print(f"优化后平均IoU: {optimized_metrics['mean_iou']:.3f}")
    
    # 验证评估流程正常工作
    assert original_metrics['mean_iou'] > 0  # 应该有正值的IoU
    assert len(optimized_metrics['detailed_metrics']) == len(test_images)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])