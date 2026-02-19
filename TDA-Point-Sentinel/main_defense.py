"""
主防御脚本
整合TDA防御流水线：特征提取 -> 向量化 -> 异常检测
"""

import numpy as np
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
import time

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    get_full_config, PreprocessConfig, TDAConfig, VectorizeConfig, 
    DetectorConfig, AttackConfig, DatasetConfig, ExperimentConfig
)
from datasets.modelnet_loader import ModelNet40Dataset
from datasets.scanobjectnn_loader import ScanObjectNNDataset
from defense.topological_extractor import TopologicalExtractor
from defense.feature_vectorizer import FeatureVectorizer
from attacks.pcba import PCBAttack
from utils.visualize import (
    plot_point_cloud, plot_persistence_diagram, plot_comparison,
    plot_feature_histogram, plot_roc_curve
)
from utils.point_cloud_ops import farthest_point_sample, normalize_point_cloud


class TDAdefensePipeline:
    """
    TDA防御流水线
    
    整合整个防御流程：
    1. 数据加载和预处理
    2. 拓扑特征提取
    3. 特征向量化
    4. 异常检测器训练和测试
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化防御流水线
        
        参数:
            config: 配置字典，None表示使用默认配置
        """
        if config is None:
            config = get_full_config()
        
        self.config = config
        
        # 提取各个配置
        self.preprocess_config = config.get('preprocess', PreprocessConfig())
        self.tda_config = config.get('tda', TDAConfig())
        self.vectorize_config = config.get('vectorize', VectorizeConfig())
        self.detector_config = config.get('detector', DetectorConfig())
        self.attack_config = config.get('attack', AttackConfig())
        self.dataset_config = config.get('dataset', DatasetConfig())
        self.experiment_config = config.get('experiment', ExperimentConfig())
        
        # 初始化组件
        self.extractor = None
        self.vectorizer = None
        self.detector = None
        self.attack = None
        self.dataset = None
        
        # 数据存储
        self.train_features = None
        self.test_features_clean = None
        self.test_features_poisoned = None
        self.train_labels = None
        self.test_labels = None
        
        # 结果存储
        self.results = {}
        
        print("=" * 60)
        print("TDA防御流水线初始化")
        print("=" * 60)
    
    def setup_components(self):
        """设置所有组件"""
        print("\n设置组件...")
        
        # 1. 拓扑特征提取器
        self.extractor = TopologicalExtractor(
            config=self.tda_config,
            verbose=self.experiment_config.log_level == 'debug'
        )
        print(f"  拓扑特征提取器: {self.extractor.complex_type}, max_dim={self.extractor.max_dim}")
        
        # 2. 特征向量化器
        self.vectorizer = FeatureVectorizer(
            config=self.vectorize_config
        )
        print(f"  特征向量化器: resolution={self.vectorizer.resolution}, sigma={self.vectorizer.sigma}")
        
        # 3. 异常检测器
        self._setup_detector()
        
        # 4. 攻击模块
        self._setup_attack()
        
        # 5. 数据集
        self._setup_dataset()
    
    def _setup_detector(self):
        """设置异常检测器"""
        from sklearn.svm import OneClassSVM
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.preprocessing import StandardScaler
        
        model_type = self.detector_config.model
        
        if model_type == "ocsvm":
            self.detector = OneClassSVM(
                nu=self.detector_config.nu,
                kernel=self.detector_config.kernel,
                gamma=self.detector_config.gamma
            )
            print(f"  异常检测器: One-Class SVM (nu={self.detector_config.nu})")
            
        elif model_type == "isolation_forest":
            self.detector = IsolationForest(
                contamination=self.detector_config.contamination,
                random_state=self.detector_config.random_state,
                n_estimators=100
            )
            print(f"  异常检测器: Isolation Forest (contamination={self.detector_config.contamination})")
            
        elif model_type == "lof":
            self.detector = LocalOutlierFactor(
                contamination=self.detector_config.contamination,
                novelty=True,  # 必须设置为True才能用于预测
                n_neighbors=20
            )
            print(f"  异常检测器: Local Outlier Factor (contamination={self.detector_config.contamination})")
            
        else:
            raise ValueError(f"未知的检测器类型: {model_type}")
        
        # 标准化器
        self.scaler = StandardScaler() if self.detector_config.standardize else None
        if self.scaler:
            print(f"  特征标准化: 启用")
    
    def _setup_attack(self):
        """设置攻击模块"""
        attack_type = self.attack_config.attack_type
        
        if attack_type == "pcba":
            self.attack = PCBAttack(
                target_label=self.attack_config.target_label,
                trigger_size=self.attack_config.trigger_size,
                trigger_radius=self.attack_config.trigger_radius,
                trigger_position=self.attack_config.trigger_position,
                rigid_invariant=self.attack_config.rigid_invariant
            )
            print(f"  攻击模块: PCBA (target_label={self.attack_config.target_label})")
            
        elif attack_type == "pointpba":
            from attacks.pcba import PointPBAAttack
            self.attack = PointPBAAttack(
                target_label=self.attack_config.target_label,
                perturbation_scale=0.03,
                poison_ratio=0.1
            )
            print(f"  攻击模块: PointPBA")
            
        else:
            # 默认使用PCBA
            warnings.warn(f"未知攻击类型 {attack_type}，使用默认PCBA")
            self.attack = PCBAttack(
                target_label=self.attack_config.target_label,
                trigger_size=10,
                trigger_radius=0.05
            )
    
    def _setup_dataset(self):
        """设置数据集"""
        dataset_name = self.dataset_config.name
        
        if dataset_name == "modelnet40":
            self.dataset = ModelNet40Dataset(
                data_root=self.dataset_config.data_path,
                split="train",  # 我们会自己分割
                num_points=self.preprocess_config.num_points,
                normalize=self.preprocess_config.normalize,
                use_fps=self.preprocess_config.use_fps,
                fps_num_points=self.preprocess_config.fps_num_points,
                categories=None,  # 使用所有类别
                transform=None
            )
            print(f"  数据集: ModelNet40 (num_points={self.preprocess_config.num_points})")
            
        elif dataset_name == "scanobjectnn":
            self.dataset = ScanObjectNNDataset(
                data_root=self.dataset_config.data_path,
                split="train",
                variant="main_split",
                num_points=self.preprocess_config.num_points,
                normalize=self.preprocess_config.normalize,
                use_fps=self.preprocess_config.use_fps,
                fps_num_points=self.preprocess_config.fps_num_points,
                categories=None,
                transform=None
            )
            print(f"  数据集: ScanObjectNN (num_points={self.preprocess_config.num_points})")
            
        else:
            raise ValueError(f"未知的数据集: {dataset_name}")
    
    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("\n加载和预处理数据...")
        
        if self.dataset is None:
            self._setup_dataset()
        
        # 分割数据集
        train_ratio = self.dataset_config.train_ratio
        val_ratio = self.dataset_config.val_ratio
        
        # 先分割训练集和测试集
        train_val_set, test_set = self.dataset.split_dataset(
            ratio=train_ratio + val_ratio,
            seed=self.experiment_config.seed
        )
        
        # 再从训练集中分割验证集
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        train_set, val_set = train_val_set.split_dataset(
            ratio=1 - val_ratio_adjusted,
            seed=self.experiment_config.seed
        )
        
        print(f"  训练集: {len(train_set)} 样本")
        print(f"  验证集: {len(val_set)} 样本")
        print(f"  测试集: {len(test_set)} 样本")
        
        # 提取点云和标签
        self.train_points = [sample['points'] for sample in train_set]
        self.train_labels = [sample['label'] for sample in train_set]
        
        self.val_points = [sample['points'] for sample in val_set]
        self.val_labels = [sample['label'] for sample in val_set]
        
        self.test_points = [sample['points'] for sample in test_set]
        self.test_labels = [sample['label'] for sample in test_set]
        
        # 生成中毒测试集
        print(f"  生成中毒测试集 (攻击比例: {self.attack_config.attack_ratio})...")
        self.poisoned_test_points = []
        self.poisoned_test_labels = []
        
        for i, (pc, label) in enumerate(zip(self.test_points, self.test_labels)):
            if np.random.random() < self.attack_config.attack_ratio:
                # 中毒样本
                poisoned_pc, poisoned_label = self.attack.inject(pc, label)
                self.poisoned_test_points.append(poisoned_pc)
                self.poisoned_test_labels.append(poisoned_label)
            else:
                # 干净样本
                self.poisoned_test_points.append(pc.copy())
                self.poisoned_test_labels.append(label)
        
        print(f"  测试集: {len(self.test_points)} 干净样本")
        print(f"  中毒测试集: {len(self.poisoned_test_points)} 样本 ({self.attack_config.attack_ratio*100:.1f}% 中毒)")
        
        return train_set, val_set, test_set
    
    def extract_features(self, point_clouds: List[np.ndarray], 
                        verbose: bool = False) -> np.ndarray:
        """
        提取特征
        
        参数:
            point_clouds: 点云列表
            verbose: 是否显示进度
            
        返回:
            features: 特征矩阵
        """
        if self.extractor is None:
            self.extractor = TopologicalExtractor(config=self.tda_config)
        
        print(f"提取拓扑特征 ({len(point_clouds)} 个样本)...")
        start_time = time.time()
        
        # 提取持续同调图
        diagrams_list = self.extractor.batch_process(point_clouds, verbose=verbose)
        
        # 转换为特征向量
        features = self.vectorizer.batch_convert(diagrams_list, verbose=verbose)
        
        elapsed = time.time() - start_time
        print(f"  特征提取完成: {elapsed:.2f} 秒, {elapsed/len(point_clouds):.2f} 秒/样本")
        print(f"  特征维度: {features.shape[1]}")
        
        return features
    
    def train_detector(self):
        """训练异常检测器"""
        print("\n训练异常检测器...")
        
        if self.train_features is None:
            print("  提取训练特征...")
            self.train_features = self.extract_features(self.train_points, verbose=True)
        
        # 标准化特征
        if self.scaler:
            self.train_features = self.scaler.fit_transform(self.train_features)
        
        # 训练检测器
        start_time = time.time()
        self.detector.fit(self.train_features)
        elapsed = time.time() - start_time
        
        print(f"  检测器训练完成: {elapsed:.2f} 秒")
        
        # 在训练集上评估（用于参考）
        train_scores = self.detector.decision_function(self.train_features)
        self.results['train_score_mean'] = np.mean(train_scores)
        self.results['train_score_std'] = np.std(train_scores)
        
        print(f"  训练集得分: 均值={self.results['train_score_mean']:.3f}, "
              f"标准差={self.results['train_score_std']:.3f}")
    
    def evaluate_defense(self):
        """评估防御效果"""
        print("\n评估防御效果...")
        
        # 提取测试特征
        if self.test_features_clean is None:
            print("  提取干净测试特征...")
            self.test_features_clean = self.extract_features(self.test_points, verbose=False)
        
        if self.test_features_poisoned is None:
            print("  提取中毒测试特征...")
            self.test_features_poisoned = self.extract_features(self.poisoned_test_points, verbose=False)
        
        # 标准化特征
        if self.scaler:
            self.test_features_clean = self.scaler.transform(self.test_features_clean)
            self.test_features_poisoned = self.scaler.transform(self.test_features_poisoned)
        
        # 预测
        print("  进行预测...")
        clean_scores = self.detector.decision_function(self.test_features_clean)
        poisoned_scores = self.detector.decision_function(self.test_features_poisoned)
        
        # 计算阈值（使用训练集得分的分位数）
        threshold = np.quantile(clean_scores, 0.05)  # 5%分位数
        
        # 预测标签（-1表示异常，1表示正常）
        clean_predictions = np.where(clean_scores >= threshold, 1, -1)
        poisoned_predictions = np.where(poisoned_scores >= threshold, 1, -1)
        
        # 真实标签（干净样本为1，中毒样本为-1）
        clean_true = np.ones(len(clean_scores))
        poisoned_true = -np.ones(len(poisoned_scores))
        
        # 合并结果
        all_predictions = np.concatenate([clean_predictions, poisoned_predictions])
        all_true = np.concatenate([clean_true, poisoned_true])
        
        # 计算指标
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        accuracy = accuracy_score(all_true, all_predictions)
        precision = precision_score(all_true, all_predictions, pos_label=-1)
        recall = recall_score(all_true, all_predictions, pos_label=-1)
        f1 = f1_score(all_true, all_predictions, pos_label=-1)
        
        # ROC AUC（使用决策分数）
        all_scores = np.concatenate([clean_scores, poisoned_scores])
        auc = roc_auc_score(all_true, all_scores)
        
        # 保存结果
        self.results.update({
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'threshold': threshold,
            'clean_score_mean': np.mean(clean_scores),
            'clean_score_std': np.std(clean_scores),
            'poisoned_score_mean': np.mean(poisoned_scores),
            'poisoned_score_std': np.std(poisoned_scores),
            'detection_rate': np.mean(poisoned_predictions == -1),  # 中毒样本被检测出的比例
            'false_positive_rate': np.mean(clean_predictions == -1),  # 干净样本被误报的比例
        })
        
        # 打印结果
        print("\n防御评估结果:")
        print("=" * 40)
        print(f"准确率: {accuracy:.4f}")
        print(f"精确率 (检测中毒): {precision:.4f}")
        print(f"召回率 (检测中毒): {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
        print(f"AUC: {auc:.4f}")
        print(f"检测率 (中毒样本): {self.results['detection_rate']:.4f}")
        print(f"误报率 (干净样本): {self.results['false_positive_rate']:.4f}")
        print(f"阈值: {threshold:.4f}")
        print("=" * 40)
        
        return self.results
    
    def visualize_results(self, output_dir: Optional[str] = None):
        """可视化结果"""
        if output_dir is None:
            output_dir = self.experiment_config.output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n可视化结果到: {output_dir}")
        
        # 1. 可视化示例点云和持续同调图
        if len(self.test_points) > 0:
            # 选择一个干净样本和一个中毒样本
            clean_idx = 0
            poisoned_idx = min(10, len(self.poisoned_test_points) - 1)
            
            clean_pc = self.test_points[clean_idx]
            poisoned_pc = self.poisoned_test_points[poisoned_idx]
            
            # 提取持续同调图
            clean_diagrams = self.extractor.process(clean_pc)
            poisoned_diagrams = self.extractor.process(poisoned_pc)
            
            # 绘制对比图
            plot_comparison(
                clean_pc, poisoned_pc, clean_diagrams, poisoned_diagrams,
                titles=['Clean Sample', 'Poisoned Sample', 'Clean PD', 'Poisoned PD'],
                save_path=os.path.join(output_dir, 'comparison.png'),
                show=False
            )
            
            # 2. 可视化特征分布
            if self.train_features is not None:
                plot_feature_histogram(
                    self.train_features,
                    title='Training Feature Distribution',
                    save_path=os.path.join(output_dir, 'feature_histogram.png'),
                    show=False
                )
            
            # 3. 可视化ROC曲线（如果有）
            if 'auc' in self.results:
                # 计算ROC曲线点
                from sklearn.metrics import roc_curve
                
                all_scores = np.concatenate([
                    self.detector.decision_function(self.test_features_clean),
                    self.detector.decision_function(self.test_features_poisoned)
                ])
                all_true = np.concatenate([
                    np.ones(len(self.test_features_clean)),
                    -np.ones(len(self.test_features_poisoned))
                ])
                
                fpr, tpr, _ = roc_curve(all_true, all_scores, pos_label=-1)
                
                plot_roc_curve(
                    fpr, tpr, self.results['auc'],
                    title='ROC Curve for Backdoor Detection',
                    save_path=os.path.join(output_dir, 'roc_curve.png'),
                    show=False
                )
        
        print(f"  可视化完成")
    
    def save_results(self, output_dir: Optional[str] = None):
        """保存结果"""
        if output_dir is None:
            output_dir = self.experiment_config.output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存配置
        config_dict = {
            'preprocess': self.preprocess_config.__dict__,
            'tda': self.tda_config.__dict__,
            'vectorize': self.vectorize_config.__dict__,
            'detector': self.detector_config.__dict__,
            'attack': self.attack_config.__dict__,
            'dataset': self.dataset_config.__dict__,
            'experiment': self.experiment_config.__dict__,
        }
        
        config_path = os.path.join(output_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
        
        # 保存结果
        results_path = os.path.join(output_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # 保存摘要
        summary_path = os.path.join(output_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("TDA防御流水线结果摘要\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"实验名称: {self.experiment_config.exp_name}\n")
            f.write(f"数据集: {self.dataset_config.name}\n")
            f.write(f"攻击类型: {self.attack_config.attack_type}\n")
            f.write(f"检测器: {self.detector_config.model}\n\n")
            
            f.write("评估结果:\n")
            f.write("-" * 40 + "\n")
            for key, value in self.results.items():
                if isinstance(value, (int, float)):
                    f.write(f"{key}: {value:.4f}\n")
                else:
                    f.write(f"{key}: {value}\n")
        
        print(f"\n结果已保存到: {output_dir}")
        print(f"  配置: {config_path}")
        print(f"  结果: {results_path}")
        print(f"  摘要: {summary_path}")
    
    def run_pipeline(self):
        """运行完整流水线"""
        print("\n" + "=" * 60)
        print("开始运行TDA防御流水线")
        print("=" * 60)
        
        start_time = time.time()
        
        try:
            # 1. 设置组件
            self.setup_components()
            
            # 2. 加载数据
            self.load_and_preprocess_data()
            
            # 3. 训练检测器
            self.train_detector()
            
            # 4. 评估防御
            self.evaluate_defense()
            
            # 5. 可视化结果
            if self.experiment_config.visualize:
                self.visualize_results()
            
            # 6. 保存结果
            if self.experiment_config.save_intermediate:
                self.save_results()
            
            elapsed = time.time() - start_time
            print(f"\n流水线完成! 总时间: {elapsed:.2f} 秒")
            
            return self.results
            
        except Exception as e:
            print(f"\n流水线执行失败: {e}")
            import traceback
            traceback.print_exc()
            return None


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='TDA点云后门防御流水线')
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='modelnet40',
                       choices=['modelnet40', 'scanobjectnn'],
                       help='数据集名称')
    parser.add_argument('--data_path', type=str, default='./data',
                       help='数据路径')
    parser.add_argument('--num_points', type=int, default=512,
                       help='点云采样点数')
    
    # 攻击参数
    parser.add_argument('--attack_type', type=str, default='pcba',
                       choices=['pcba', 'pointpba'],
                       help='攻击类型')
    parser.add_argument('--attack_ratio', type=float, default=0.3,
                       help='攻击比例')
    parser.add_argument('--target_label', type=int, default=0,
                       help='目标标签')
    
    # TDA参数
    parser.add_argument('--complex_type', type=str, default='alpha',
                       choices=['alpha', 'rips'],
                       help='复形类型')
    parser.add_argument('--max_dim', type=int, default=3,
                       help='最大同调维度')
    
    # 特征向量化参数
    parser.add_argument('--resolution', type=int, default=32,
                       help='Persistence Image分辨率')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='高斯核标准差')
    
    # 检测器参数
    parser.add_argument('--detector', type=str, default='ocsvm',
                       choices=['ocsvm', 'isolation_forest', 'lof'],
                       help='异常检测器类型')
    parser.add_argument('--nu', type=float, default=0.1,
                       help='OCSVM nu参数')
    
    # 实验参数
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='输出目录')
    parser.add_argument('--exp_name', type=str, default='tda_defense_experiment',
                       help='实验名称')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--no_visualize', action='store_true',
                       help='不生成可视化')
    parser.add_argument('--no_save', action='store_true',
                       help='不保存结果')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 创建配置
    config = get_full_config()
    
    # 更新配置
    config['dataset'].name = args.dataset
    config['dataset'].data_path = args.data_path
    config['preprocess'].num_points = args.num_points
    
    config['attack'].attack_type = args.attack_type
    config['attack'].attack_ratio = args.attack_ratio
    config['attack'].target_label = args.target_label
    
    config['tda'].complex_type = args.complex_type
    config['tda'].max_dim = args.max_dim
    
    config['vectorize'].resolution = args.resolution
    config['vectorize'].sigma = args.sigma
    
    config['detector'].model = args.detector
    config['detector'].nu = args.nu
    
    config['experiment'].exp_name = args.exp_name
    config['experiment'].output_dir = args.output_dir
    config['experiment'].seed = args.seed
    config['experiment'].visualize = not args.no_visualize
    config['experiment'].save_intermediate = not args.no_save
    
    # 创建并运行流水线
    pipeline = TDAdefensePipeline(config)
    results = pipeline.run_pipeline()
    
    if results:
        print("\n最终结果:")
        print("-" * 40)
        print(f"准确率: {results.get('accuracy', 0):.4f}")
        print(f"F1分数: {results.get('f1_score', 0):.4f}")
        print(f"AUC: {results.get('auc', 0):.4f}")
        print(f"检测率: {results.get('detection_rate', 0):.4f}")
        print(f"误报率: {results.get('false_positive_rate', 0):.4f}")
        
        return 0
    else:
        return 1


if __name__ == "__main__":
    # 测试模式
    print("测试TDA防御流水线...")
    
    # 使用小规模配置进行测试
    test_config = get_full_config()
    
    # 调整配置以加速测试
    test_config['preprocess'].num_points = 128  # 减少点数
    test_config['dataset'].name = 'modelnet40'
    test_config['dataset'].data_path = './data'
    test_config['tda'].complex_type = 'alpha'
    test_config['tda'].max_dim = 2  # 减少维度以加速
    test_config['vectorize'].resolution = 16  # 降低分辨率
    test_config['attack'].attack_ratio = 0.3
    test_config['experiment'].exp_name = 'test_run'
    test_config['experiment'].output_dir = './test_outputs'
    test_config['experiment'].visualize = False
    test_config['experiment'].save_intermediate = True
    
    # 创建流水线
    pipeline = TDAdefensePipeline(test_config)
    
    try:
        # 运行测试
        results = pipeline.run_pipeline()
        
        if results:
            print("\n测试成功完成!")
            print(f"准确率: {results.get('accuracy', 0):.4f}")
            print(f"AUC: {results.get('auc', 0):.4f}")
        else:
            print("\n测试失败!")
            
    except Exception as e:
        print(f"\n测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n测试完成!")