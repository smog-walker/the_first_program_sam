# SAM矿石分割系统

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PySide6](https://img.shields.io/badge/PySide6-6.6.0-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Multithreading](https://img.shields.io/badge/多线程处理-支持-success.svg)

**基于Segment Anything Model (SAM)的智能矿石图像分割系统**

</div>

## 📖 项目简介

SAM矿石分割系统是一个基于Meta的Segment Anything Model (SAM)开发的桌面应用程序，专门用于矿石图像的智能分割和分析。系统提供直观的图形界面，支持交互式分割和自动分割功能，适用于地质勘探、矿石分析等场景。

### 🆕 最新特性

- **多线程处理** - SAM模型分割操作在后台线程执行，界面保持响应
- **实时进度显示** - 分割过程中显示详细进度信息
- **操作可取消** - 支持取消长时间运行的分割操作
- **增强错误处理** - 完善的异常处理和恢复机制

## ✨ 核心功能

### 🎯 智能分割
- **SAM模型集成**：基于先进的Segment Anything Model
- **高精度分割**：支持复杂矿石图像的分割
- **多模式分割**：支持点选、框选等多种交互方式
- **后台处理**：多线程分割，界面不冻结

### 🖱️ 交互式操作
- **图像查看器**：支持缩放、平移等操作
- **实时预览**：分割结果实时显示
- **标注工具**：支持点标注、框标注等
- **进度指示**：实时显示分割进度和状态

### 📊 结果分析
- **统计信息**：分割区域面积、数量等统计
- **可视化展示**：分割结果的可视化显示
- **数据导出**：支持结果保存和导出

### 🎨 用户界面
- **现代化UI**：基于PySide6的现代化界面
- **多语言支持**：支持中文界面
- **主题切换**：支持亮色/暗色主题
- **响应式设计**：分割过程中界面保持响应

## 🚀 快速开始

### 环境要求

- **操作系统**：Windows 10/11, macOS 10.15+, Ubuntu 18.04+
- **Python版本**：3.9 或更高版本
- **内存要求**：建议8GB以上
- **显卡要求**：支持CUDA的NVIDIA显卡（可选，推荐）

### 安装步骤

#### 1. 克隆项目
```bash
git clone <项目地址>
cd the_first_program
```

#### 2. 创建虚拟环境（推荐）
```bash
# 使用conda
conda create -n sam-ore-detection python=3.9
conda activate sam-ore-detection

# 或使用venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

#### 3. 安装依赖
```bash
pip install -r docs/requirements.txt
```

#### 4. 下载SAM模型权重
将SAM模型权重文件（如`sam_vit_h_4b8939.pth`）放置在：
```bash
app/data/models/sam_vit_h_4b8939.pth
```

#### 5. 启动应用程序
```bash
python app/main.py
```

## 📁 项目结构