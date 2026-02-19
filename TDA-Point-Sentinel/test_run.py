#!/usr/bin/env python
"""
TDA-Point-Sentinel 快速测试脚本
运行一个简化的防御流水线测试
"""

import sys
import os
import time
from pathlib import Path

def main():
    print("TDA-Point-Sentinel 快速测试")
    print("=" * 60)
    
    # 添加项目路径
    sys.path.insert(0, str(Path(__file__).parent))
    
    try:
        # 导入必要的模块
        from config import get_full_config
        from main_defense import TDAdefensePipeline
        
        print("1. 加载配置...")
        config_dict = get_full_config()
        
        print("2. 创建防御流水线...")
        pipeline = TDAdefensePipeline(config_dict)
        
        print("3. 运行简化实验...")
        print("   注意: 这将使用默认配置运行，可能需要几分钟时间")
        print("   如果要加速测试，请按 Ctrl+C 中断")
        
        start_time = time.time()
        
        results = pipeline.run_full_experiment()
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        print("\n" + "=" * 60)
        print("测试结果:")
        print("=" * 60)
        
        # 显示关键结果
        if 'detection_accuracy' in results:
            print(f"检测准确率: {results['detection_accuracy']:.4f}")
        
        if 'roc_auc' in results:
            print(f"ROC AUC: {results['roc_auc']:.4f}")
        
        if 'precision' in results:
            print(f"精确率: {results['precision']:.4f}")
        
        if 'recall' in results:
            print(f"召回率: {results['recall']:.4f}")
        
        if 'f1_score' in results:
            print(f"F1分数: {results['f1_score']:.4f}")
        
        print(f"处理时间: {elapsed:.2f}秒")
        
        print("\n" + "=" * 60)
        print("[SUCCESS] 测试成功完成！")
        print("项目已准备好运行完整实验。")
        print("\n运行完整实验命令:")
        print("  python main_defense.py")
        print("\n运行带可视化命令:")
        print("  python main_defense.py --visualize")
        print("\n运行快速测试命令:")
        print("  python main_defense.py --test_mode")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n[INFO] 测试被用户中断")
        print("这是正常的，完整实验需要较长时间。")
        print("要运行快速测试，请使用: python main_defense.py --test_mode")
        return 0
        
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())