"""
数据管理器单元测试 - 基于实际代码
"""

import pytest
import sqlite3
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import pandas as pd

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.data_manager import DataManager


class TestDataManager:
    """数据管理器测试类"""
    
    def setup_method(self):
        """测试前准备"""
        # 创建临时数据库和配置文件
        self.temp_dir = tempfile.mkdtemp()
        self.temp_db = Path(self.temp_dir) / "test.db"
        self.temp_config = Path(self.temp_dir) / "config" / "settings.json"
        
        # 确保配置目录存在
        self.temp_config.parent.mkdir(parents=True, exist_ok=True)
        
        # 创建测试配置
        test_config = {
            "application": {"name": "测试应用", "version": "1.0.0"},
            "model": {"type": "vit_b", "device": "cpu"},
            "ui": {"theme": "light", "language": "zh_CN"}
        }
        
        with open(self.temp_config, 'w', encoding='utf-8') as f:
            json.dump(test_config, f, ensure_ascii=False, indent=2)
        
        # 创建数据管理器实例 - 传递None让类使用默认路径
        self.data_manager = DataManager(
            db_path=None,  # 让类使用默认路径
            config_path=None  # 让类使用默认路径
        )
        
        # 但我们需要使用临时数据库，所以手动设置路径
        self.data_manager.db_path = self.temp_db
        self.data_manager.config_path = self.temp_config
        
        # 重新初始化数据库和配置
        self.data_manager._init_database()
        self.data_manager.config = self.data_manager._load_config()
    
    def teardown_method(self):
        """测试后清理"""
        # 清理临时文件
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """测试初始化"""
        # 验证路径设置
        assert self.data_manager.db_path == self.temp_db
        assert self.data_manager.config_path == self.temp_config
        
        # 验证数据库文件已创建
        assert Path(self.temp_db).exists()
        
        # 验证配置已加载
        assert self.data_manager.config is not None
        assert "application" in self.data_manager.config
        assert self.data_manager.config["application"]["name"] == "测试应用"
    
    def test_database_tables_creation(self):
        """测试数据库表创建"""
        # 验证所有必要的表都已创建
        expected_tables = ['projects', 'images', 'segmentation_results', 'usage_stats']
        
        # 使用独立的数据库连接来检查表
        conn = sqlite3.connect(self.temp_db)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
        """)
        
        actual_tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        for table in expected_tables:
            assert table in actual_tables
    
    def test_project_operations(self):
        """测试项目操作"""
        # 测试创建项目
        project_id = self.data_manager.create_project(
            name="测试项目",
            description="这是一个测试项目"
        )
        
        assert project_id is not None
        assert isinstance(project_id, int)
        
        # 验证项目已创建
        conn = sqlite3.connect(self.temp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        project = cursor.fetchone()
        conn.close()
        
        assert project is not None
        assert project[1] == "测试项目"  # name字段
        assert project[2] == "这是一个测试项目"  # description字段
    
    @patch('PIL.Image.open')
    @patch('os.path.getsize')
    def test_image_operations(self, mock_getsize, mock_image_open):
        """测试图像操作"""
        # 模拟图像打开
        mock_img = Mock()
        mock_img.size = (800, 600)
        mock_image_open.return_value.__enter__ = Mock(return_value=mock_img)
        mock_image_open.return_value.__exit__ = Mock(return_value=None)
        
        # 模拟文件大小
        mock_getsize.return_value = 1024000
        
        # 先创建项目
        project_id = self.data_manager.create_project("图像测试项目")
        
        # 测试添加图像
        image_id = self.data_manager.add_image(
            project_id=project_id,
            file_path="test_image.jpg"
        )
        
        assert image_id is not None
        
        # 验证图像已添加
        conn = sqlite3.connect(self.temp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
        image = cursor.fetchone()
        conn.close()
        
        assert image is not None
        assert image[2] == "test_image.jpg"  # file_path字段
        assert image[1] == project_id  # project_id字段
        
        # 验证模拟调用
        mock_image_open.assert_called_once()
        mock_getsize.assert_called_once()
    
    @patch('PIL.Image.open')
    @patch('os.path.getsize')
    def test_segmentation_results_operations(self, mock_getsize, mock_image_open):
        """测试分割结果操作"""
        # 模拟图像打开
        mock_img = Mock()
        mock_img.size = (800, 600)
        mock_image_open.return_value.__enter__ = Mock(return_value=mock_img)
        mock_image_open.return_value.__exit__ = Mock(return_value=None)
        
        # 模拟文件大小
        mock_getsize.return_value = 1024000
        
        # 创建项目和图像
        project_id = self.data_manager.create_project("分割测试项目")
        image_id = self.data_manager.add_image(project_id, "test_image.jpg")
        
        # 测试保存分割结果
        test_masks = [
            {
                "id": 1,
                "confidence": 0.95,
                "area": 1500.5,
                "bbox": [10, 10, 100, 100],
                "mineral_type": "石英"
            },
            {
                "id": 2,
                "confidence": 0.85,
                "area": 800.3,
                "bbox": [50, 50, 150, 150],
                "mineral_type": "长石"
            }
        ]
        
        self.data_manager.save_segmentation_results(image_id, test_masks)
        
        # 验证分割结果已保存
        conn = sqlite3.connect(self.temp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM segmentation_results WHERE image_id = ?", (image_id,))
        count = cursor.fetchone()[0]
        conn.close()
        
        assert count == 2
    
    def test_export_results_csv(self):
        """测试导出CSV结果"""
        # 创建项目
        project_id = self.data_manager.create_project("导出测试项目")
        
        # 测试导出CSV
        csv_path = Path(self.temp_dir) / "export.csv"
        
        # 由于没有实际数据，我们测试导出功能是否正常
        try:
            self.data_manager.export_results_csv(project_id, str(csv_path))
            # 如果导出成功，文件应该存在
            assert csv_path.exists()
        except Exception as e:
            # 如果没有数据，导出可能会失败，这是正常的
            assert "没有数据" in str(e) or "No data" in str(e)
    
    def test_project_statistics(self):
        """测试项目统计"""
        # 创建项目并添加一些数据
        project_id = self.data_manager.create_project("统计测试项目")
        
        # 测试获取项目统计
        stats = self.data_manager.get_project_statistics(project_id)
        
        # 验证统计信息包含必要的键
        expected_keys = ['image_count', 'mask_count', 'mineral_distribution']
        for key in expected_keys:
            assert key in stats
    
    def test_usage_recording(self):
        """测试使用记录"""
        # 测试记录使用情况
        self.data_manager.record_usage(
            action_type="segmentation",
            image_count=5,
            processing_time=12.5
        )
        
        # 验证使用记录已保存
        conn = sqlite3.connect(self.temp_db)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM usage_stats")
        count = cursor.fetchone()[0]
        conn.close()
        
        assert count == 1
    
    def test_mask_json_saving(self):
        """测试掩膜JSON保存"""
        # 测试保存掩膜为JSON
        test_masks = [
            {
                "id": 1,
                "confidence": 0.95,
                "area": 1500.5,
                "bbox": [10, 10, 100, 100],
                "contour": [[10, 10], [10, 100], [100, 100], [100, 10]]
            }
        ]
        
        json_path = Path(self.temp_dir) / "masks.json"
        self.data_manager.save_masks_as_json(test_masks, str(json_path))
        
        # 验证JSON文件已创建
        assert json_path.exists()
        
        # 验证JSON内容
        with open(json_path, 'r', encoding='utf-8') as f:
            saved_data = json.load(f)
        
        assert 'masks' in saved_data
        assert 'total_masks' in saved_data
        assert saved_data['total_masks'] == 1


@pytest.mark.integration
def test_database_integrity():
    """数据库完整性测试（集成测试）"""
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "integrity_test.db"
        config_path = Path(temp_dir) / "config.json"
        
        # 创建数据管理器 - 使用默认路径
        dm = DataManager(db_path=None, config_path=None)
        
        # 手动设置临时路径
        dm.db_path = db_path
        dm.config_path = config_path
        
        # 重新初始化
        dm._init_database()
        dm.config = dm._load_config()
        
        # 测试完整的数据流
        project_id = dm.create_project("完整性测试项目")
        
        # 使用模拟来测试图像添加
        with patch('PIL.Image.open') as mock_image_open, patch('os.path.getsize') as mock_getsize:
            mock_img = Mock()
            mock_img.size = (800, 600)
            mock_image_open.return_value.__enter__ = Mock(return_value=mock_img)
            mock_image_open.return_value.__exit__ = Mock(return_value=None)
            mock_getsize.return_value = 1024000
            
            image_id = dm.add_image(project_id, "test_image.jpg")
        
        # 创建测试掩膜数据
        test_masks = [
            {
                "id": 1,
                "confidence": 0.95,
                "area": 1500.5,
                "bbox": [10, 10, 100, 100],
                "mineral_type": "石英"
            }
        ]
        
        # 保存分割结果
        dm.save_segmentation_results(image_id, test_masks)
        
        # 记录使用情况
        dm.record_usage("segmentation", 1, 2.5)
        
        # 验证数据完整性
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 验证项目
        cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        project = cursor.fetchone()
        assert project is not None
        
        # 验证图像
        cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
        image = cursor.fetchone()
        assert image is not None
        assert image[1] == project_id  # 外键约束
        
        # 验证分割结果
        cursor.execute("SELECT * FROM segmentation_results WHERE image_id = ?", (image_id,))
        results = cursor.fetchall()
        assert len(results) == 1
        
        # 验证使用统计
        cursor.execute("SELECT * FROM usage_stats")
        usage = cursor.fetchall()
        assert len(usage) == 1
        
        conn.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])