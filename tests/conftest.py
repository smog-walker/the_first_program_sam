"""
测试配置文件 - 共享fixture和测试配置
"""

import pytest
import sys
import os
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def temp_image_file():
    """创建临时测试图像文件"""
    # 创建临时图像
    image_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    image = Image.fromarray(image_array)
    
    # 创建临时文件
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        image.save(tmp_file.name)
        yield tmp_file.name
        
    # 清理临时文件
    if os.path.exists(tmp_file.name):
        os.unlink(tmp_file.name)


@pytest.fixture
def sample_image_array():
    """提供标准测试图像数组"""
    return np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)


@pytest.fixture
def sample_mask_array():
    """提供标准测试掩模数组"""
    return np.random.randint(0, 2, (200, 200), dtype=np.uint8)


@pytest.fixture
def mock_model_path():
    """模拟模型文件路径"""
    return "mock_model.pth"


@pytest.fixture
def test_config():
    """测试配置"""
    return {
        "model": {
            "type": "vit_b",
            "device": "cpu"
        },
        "image": {
            "max_size": 1024,
            "normalize": True
        }
    }


def pytest_configure(config):
    """pytest配置钩子"""
    # 添加自定义标记
    config.addinivalue_line(
        "markers", "slow: 标记为慢速测试"
    )
    config.addinivalue_line(
        "markers", "integration: 标记为集成测试"
    )
    config.addinivalue_line(
        "markers", "unit: 标记为单元测试"
    )