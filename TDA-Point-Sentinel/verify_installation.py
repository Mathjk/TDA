#!/usr/bin/env python
"""
TDA-Point-Sentinel 安装验证脚本
验证所有模块是否能正常导入和初始化
"""

import sys
import os
from pathlib import Path

def print_section(title):
    """打印章节标题"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def test_imports():
    """测试所有模块的导入"""
    print_section("模块导入测试")
    
    modules_to_test = [
        ("config", "配置模块"),
        ("datasets.modelnet_loader", "ModelNet40数据加载器"),
        ("datasets.scanobjectnn_loader", "ScanObjectNN数据加载器"),
        ("defense.topological_extractor", "TDA特征提取器"),
        ("defense.feature_vectorizer", "特征向量化器"),
        ("attacks.base_attack", "攻击基类"),
        ("attacks.pcba", "PCBA攻击模块"),
        ("utils.point_cloud_ops", "点云操作工具"),
        ("utils.visualize", "可视化工具"),
        ("main_defense", "主防御脚本"),
    ]
    
    all_passed = True
    for module_path, description in modules_to_test:
        try:
            __import__(module_path)
            print(f"[OK] {description:25s} - 导入成功")
        except Exception as e:
            print(f"[ERROR] {description:25s} - 导入失败: {e}")
            all_passed = False
    
    return all_passed

def test_config():
    """测试配置系统"""
    print_section("配置系统测试")
    
    try:
        from config import (
            PreprocessConfig, TDAConfig, VectorizeConfig,
            DetectorConfig, AttackConfig, DatasetConfig, ExperimentConfig,
            get_full_config
        )
        
        # 测试创建配置对象
        preprocess = PreprocessConfig()
        tda = TDAConfig()
        vectorize = VectorizeConfig()
        detector = DetectorConfig()
        attack = AttackConfig()
        dataset = DatasetConfig()
        experiment = ExperimentConfig()
        
        print(f"[OK] PreprocessConfig: num_points={preprocess.num_points}")
        print(f"[OK] TDAConfig: complex_type={tda.complex_type}, max_dim={tda.max_dim}")
        print(f"[OK] VectorizeConfig: resolution={vectorize.resolution}")
        print(f"[OK] DetectorConfig: model={detector.model}")
        print(f"[OK] AttackConfig: attack_type={attack.attack_type}")
        print(f"[OK] DatasetConfig: name={dataset.name}")
        print(f"[OK] ExperimentConfig: exp_name={experiment.exp_name}")
        
        # 测试获取完整配置
        config = get_full_config()
        print(f"[OK] 完整配置获取成功，包含 {len(config)} 个配置类")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] 配置测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_basic_functionality():
    """测试基本功能"""
    print_section("基本功能测试")
    
    tests = []
    
    try:
        # 测试点云操作
        import numpy as np
        from utils.point_cloud_ops import farthest_point_sample
        
        points = np.random.randn(100, 3)
        sampled = farthest_point_sample(points, 32)
        tests.append(("点云FPS采样", True, f"从100点采样到{len(sampled)}点"))
    except Exception as e:
        tests.append(("点云FPS采样", False, str(e)))
    
    try:
        # 测试TDA特征提取器
        from defense.topological_extractor import TopologicalExtractor
        extractor = TopologicalExtractor()
        tests.append(("TDA特征提取器", True, "初始化成功"))
    except Exception as e:
        tests.append(("TDA特征提取器", False, str(e)))
    
    try:
        # 测试攻击模块
        from attacks.pcba import PCBAttack
        from config import AttackConfig
        
        config = AttackConfig()
        attacker = PCBAttack(config)
        tests.append(("PCBA攻击模块", True, "初始化成功"))
    except Exception as e:
        tests.append(("PCBA攻击模块", False, str(e)))
    
    try:
        # 测试特征向量化器
        from defense.feature_vectorizer import FeatureVectorizer
        from config import VectorizeConfig
        
        config = VectorizeConfig()
        vectorizer = FeatureVectorizer(config)
        tests.append(("特征向量化器", True, "初始化成功"))
    except Exception as e:
        tests.append(("特征向量化器", False, str(e)))
    
    # 打印测试结果
    all_passed = True
    for test_name, passed, message in tests:
        if passed:
            print(f"[OK] {test_name:20s} - {message}")
        else:
            print(f"[ERROR] {test_name:20s} - 失败: {message}")
            all_passed = False
    
    return all_passed

def test_data_loading():
    """测试数据加载"""
    print_section("数据加载测试")
    
    try:
        from datasets.modelnet_loader import ModelNet40Dataset
        
        # 使用不存在的路径，应该会自动生成合成数据
        dataset = ModelNet40Dataset(data_root="./nonexistent_test_path", num_points=128)
        
        print(f"[OK] 数据加载成功")
        print(f"     样本数量: {len(dataset)}")
        print(f"     点云形状: {dataset[0][0].shape if len(dataset) > 0 else 'N/A'}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] 数据加载失败: {e}")
        return False

def main():
    """主函数"""
    print("TDA-Point-Sentinel 安装验证")
    print("此脚本将验证所有模块是否能正常导入和初始化")
    
    # 添加项目路径
    sys.path.insert(0, str(Path(__file__).parent))
    
    all_tests_passed = True
    
    # 运行测试
    if not test_imports():
        all_tests_passed = False
    
    if not test_config():
        all_tests_passed = False
    
    if not test_basic_functionality():
        all_tests_passed = False
    
    if not test_data_loading():
        all_tests_passed = False
    
    print_section("验证结果")
    
    if all_tests_passed:
        print("[SUCCESS] 所有测试通过！")
        print("\n项目已成功安装并可以正常运行。")
        print("\n下一步:")
        print("1. 运行快速测试: python main_defense.py --test_mode")
        print("2. 运行完整实验: python main_defense.py")
        print("3. 查看使用说明: 阅读 复现手册.md")
    else:
        print("[WARNING] 部分测试失败")
        print("\n项目可能存在问题，但部分功能仍可使用。")
        print("建议:")
        print("1. 检查依赖安装: pip install -r requirements.txt")
        print("2. 检查Python版本: 需要Python 3.8+")
        print("3. 查看错误信息并修复")
    
    print("\n" + "=" * 60)
    
    return 0 if all_tests_passed else 1

if __name__ == "__main__":
    sys.exit(main())