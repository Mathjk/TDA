#!/usr/bin/env python
"""
TDA-Point-Sentinel 快速开始脚本
用于快速验证环境配置和基本功能
"""

import sys
import os
from pathlib import Path

def check_environment():
    """检查Python环境和基本依赖"""
    print("=" * 60)
    print("TDA-Point-Sentinel 环境检查")
    print("=" * 60)
    
    # 检查Python版本
    python_version = sys.version_info
    print(f"Python版本: {sys.version}")
    if python_version.major == 3 and python_version.minor >= 8:
        print("[OK] Python版本符合要求 (>= 3.8)")
    else:
        print("[ERROR] Python版本过低，需要3.8或更高版本")
        return False
    
    # 检查项目结构
    required_dirs = ["datasets", "defense", "attacks", "utils"]
    for dir_name in required_dirs:
        dir_path = Path(__file__).parent / dir_name
        if dir_path.exists():
            print(f"[OK] 目录存在: {dir_name}/")
        else:
            print(f"[ERROR] 目录缺失: {dir_name}/")
            return False
    
    return True

def check_dependencies():
    """检查关键依赖包"""
    print("\n" + "=" * 60)
    print("依赖包检查")
    print("=" * 60)
    
    dependencies = [
        ("numpy", "科学计算"),
        ("scipy", "科学计算"),
        ("sklearn", "机器学习"),
        ("ripser", "TDA特征提取"),
        ("matplotlib", "可视化"),
        ("torch", "深度学习框架"),
    ]
    
    all_ok = True
    for package, description in dependencies:
        try:
            if package == "sklearn":
                import sklearn
                version = sklearn.__version__
            else:
                module = __import__(package)
                version = getattr(module, '__version__', '未知版本')
            print(f"[OK] {package:15s} ({description:10s}) - 版本: {version}")
        except ImportError:
            print(f"[ERROR] {package:15s} ({description:10s}) - 未安装")
            all_ok = False
    
    return all_ok

def test_basic_functionality():
    """测试基本功能"""
    print("\n" + "=" * 60)
    print("基本功能测试")
    print("=" * 60)
    
    tests = []
    
    try:
        # 测试点云操作
        from utils.point_cloud_ops import farthest_point_sample
        import numpy as np
        points = np.random.randn(1000, 3)
        sampled = farthest_point_sample(points, 256)
        tests.append(("点云FPS采样", True, f"采样 {len(sampled)} 个点"))
    except Exception as e:
        tests.append(("点云FPS采样", False, str(e)))
    
    try:
        # 测试TDA特征提取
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
        # 测试数据加载 - 简化测试，只测试导入和初始化
        from datasets.modelnet_loader import ModelNet40Dataset
        # 不实际创建实例，只测试导入
        tests.append(("数据集模块导入", True, "导入成功"))
    except Exception as e:
        tests.append(("数据集模块导入", False, str(e)))
    
    # 打印测试结果
    all_passed = True
    for test_name, passed, message in tests:
        if passed:
            print(f"[OK] {test_name:20s} - {message}")
        else:
            print(f"[ERROR] {test_name:20s} - 失败: {message}")
            all_passed = False
    
    return all_passed

def run_quick_demo():
    """运行快速演示"""
    print("\n" + "=" * 60)
    print("快速演示")
    print("=" * 60)
    
    try:
        # 导入必要的模块
        import numpy as np
        from config import get_full_config
        from main_defense import TDAdefensePipeline
        
        print("正在运行快速演示...")
        
        # 使用最小配置
        config = get_full_config()
        config['experiment']['num_samples'] = 20  # 减少样本数
        config['experiment']['test_mode'] = True   # 测试模式
        
        # 创建流水线
        pipeline = TDAdefensePipeline(config)
        
        # 运行简化实验
        print("1. 生成合成数据...")
        print("2. 提取拓扑特征...")
        print("3. 训练异常检测器...")
        
        # 实际运行
        results = pipeline.run_full_experiment()
        
        print("\n演示完成！")
        print(f"检测准确率: {results.get('detection_accuracy', 0):.4f}")
        print(f"处理时间: {results.get('total_time', 0):.2f}秒")
        
        return True
        
    except Exception as e:
        print(f"演示失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("TDA-Point-Sentinel 快速开始验证")
    print("此脚本将检查环境并运行基本测试")
    print()
    
    # 检查环境
    if not check_environment():
        print("\n[ERROR] 环境检查失败，请先修复上述问题")
        return 1
    
    # 检查依赖
    if not check_dependencies():
        print("\n[WARNING] 部分依赖缺失，但基础功能可能仍可运行")
        print("          建议运行: pip install -r requirements.txt")
    
    # 测试基本功能
    if not test_basic_functionality():
        print("\n[WARNING] 部分功能测试失败，但可能仍可运行简化演示")
    
    # 询问是否运行演示
    print("\n" + "=" * 60)
    try:
        response = input("是否运行快速演示？(y/n): ").strip().lower()
    except EOFError:
        response = 'n'
        print("输入中断，跳过演示")
    
    if response == 'y':
        success = run_quick_demo()
        if success:
            print("\n[SUCCESS] 快速演示成功完成！")
            print("          现在可以运行完整实验：python main_defense.py")
        else:
            print("\n[ERROR] 快速演示失败，请检查错误信息")
    else:
        print("\n跳过演示。")
        print("要运行完整实验，请执行：python main_defense.py")
    
    print("\n" + "=" * 60)
    print("环境验证完成")
    print("详细使用说明请参考：复现手册.md")
    print("=" * 60)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())