"""
特征向量化模块
将持续同调图转换为特征向量（Persistence Images）
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import warnings


class FeatureVectorizer:
    """
    特征向量化器
    
    将持续同调图（Persistence Diagrams）转换为机器学习可用的特征向量。
    主要实现Persistence Image (PI)算法。
    """
    
    def __init__(self, 
                 config: Optional[Any] = None,
                 resolution: int = 32,
                 sigma: float = 0.1,
                 weight_c: float = 1.0,
                 weight_alpha: float = 1.0,
                 normalize: bool = True,
                 use_log: bool = False,
                 concatenation_mode: str = "concat",
                 birth_range: Optional[Tuple[float, float]] = None,
                 persistence_range: Optional[Tuple[float, float]] = None):
        """
        初始化特征向量化器
        
        参数:
            config: 配置对象（包含VectorizeConfig）
            resolution: PI图像分辨率（网格大小）
            sigma: 高斯核标准差
            weight_c: 权重函数参数C
            weight_alpha: 权重函数参数alpha
            normalize: 是否归一化PI图像
            use_log: 是否使用对数变换
            concatenation_mode: 特征拼接方式，"concat"或"stack"
            birth_range: 出生时间范围，None表示自动确定
            persistence_range: 持久性范围，None表示自动确定
        """
        if config is not None:
            # 从配置对象读取参数
            self.resolution = config.resolution
            self.sigma = config.sigma
            self.weight_c = getattr(config, 'weight_c', weight_c)
            self.weight_alpha = getattr(config, 'weight_alpha', weight_alpha)
            self.normalize = getattr(config, 'normalize', normalize)
            self.use_log = getattr(config, 'use_log', use_log)
            self.concatenation_mode = getattr(config, 'concatenation_mode', concatenation_mode)
        else:
            self.resolution = resolution
            self.sigma = sigma
            self.weight_c = weight_c
            self.weight_alpha = weight_alpha
            self.normalize = normalize
            self.use_log = use_log
            self.concatenation_mode = concatenation_mode
        
        self.birth_range = birth_range
        self.persistence_range = persistence_range
        
        # 预计算网格
        self.x_grid = None
        self.y_grid = None
        self.x_mesh = None
        self.y_mesh = None
        
        print(f"FeatureVectorizer initialized: resolution={self.resolution}, sigma={self.sigma}")
    
    def convert(self, diagrams: Dict[int, np.ndarray]) -> np.ndarray:
        """
        将持续同调图转换为特征向量
        
        参数:
            diagrams: 字典，键为维度，值为(birth, death)数组
            
        返回:
            features: 特征向量
        """
        # 为每个维度生成Persistence Image
        pi_images = {}
        
        for dim in sorted(diagrams.keys()):
            diagram = diagrams[dim]
            if len(diagram) == 0:
                # 空图，创建全零图像
                pi_images[dim] = np.zeros((self.resolution, self.resolution))
                continue
            
            # 生成Persistence Image
            pi_image = self._diagram_to_persistence_image(diagram, dim)
            pi_images[dim] = pi_image
        
        # 拼接特征
        if self.concatenation_mode == "concat":
            # 展平并拼接
            flattened = [img.flatten() for img in pi_images.values()]
            features = np.concatenate(flattened)
        elif self.concatenation_mode == "stack":
            # 堆叠为多通道图像
            features = np.stack(list(pi_images.values()), axis=-1)
        else:
            raise ValueError(f"未知的拼接方式: {self.concatenation_mode}")
        
        return features
    
    def _diagram_to_persistence_image(self, diagram: np.ndarray, dim: int) -> np.ndarray:
        """
        将单个维度的持续同调图转换为Persistence Image
        
        参数:
            diagram: (N, 2) 数组，(birth, death)
            dim: 同调维度（用于调整参数）
            
        返回:
            pi_image: (resolution, resolution) 图像
        """
        if len(diagram) == 0:
            return np.zeros((self.resolution, self.resolution))
        
        # 转换坐标: (birth, death) -> (birth, persistence)
        births = diagram[:, 0]
        deaths = diagram[:, 1]
        persistences = deaths - births
        
        # 过滤无效点（persistence <= 0）
        valid_mask = persistences > 0
        if not np.any(valid_mask):
            return np.zeros((self.resolution, self.resolution))
        
        births = births[valid_mask]
        persistences = persistences[valid_mask]
        
        # 确定坐标范围
        if self.birth_range is None:
            birth_min, birth_max = np.min(births), np.max(births)
            # 添加边界
            birth_range = birth_max - birth_min
            if birth_range < 1e-8:
                birth_min -= 0.1
                birth_max += 0.1
            else:
                birth_min -= birth_range * 0.1
                birth_max += birth_range * 0.1
        else:
            birth_min, birth_max = self.birth_range
        
        if self.persistence_range is None:
            persistence_min, persistence_max = np.min(persistences), np.max(persistences)
            # 添加边界
            persistence_range = persistence_max - persistence_min
            if persistence_range < 1e-8:
                persistence_min = 0
                persistence_max = max(persistence_max, 0.1)
            else:
                persistence_min = max(0, persistence_min - persistence_range * 0.1)
                persistence_max += persistence_range * 0.1
        else:
            persistence_min, persistence_max = self.persistence_range
        
        # 创建网格
        if self.x_grid is None or self.y_grid is None:
            self._create_grid(birth_min, birth_max, persistence_min, persistence_max)
        
        # 初始化图像
        image = np.zeros((self.resolution, self.resolution))
        
        # 为每个特征点添加高斯贡献
        for birth, persistence in zip(births, persistences):
            # 计算权重
            weight = self._weight_function(persistence, dim)
            
            # 计算高斯贡献
            dx = self.x_mesh - birth
            dy = self.y_mesh - persistence
            gaussian = np.exp(-(dx**2 + dy**2) / (2 * self.sigma**2))
            
            # 添加到图像
            image += weight * gaussian
        
        # 应用变换
        if self.use_log:
            image = np.log1p(image)  # log(1 + x)
        
        # 归一化
        if self.normalize:
            image_max = np.max(image)
            if image_max > 0:
                image = image / image_max
        
        return image
    
    def _create_grid(self, birth_min: float, birth_max: float, 
                    persistence_min: float, persistence_max: float):
        """创建网格坐标"""
        # 创建线性空间
        self.x_grid = np.linspace(birth_min, birth_max, self.resolution)
        self.y_grid = np.linspace(persistence_min, persistence_max, self.resolution)
        
        # 创建网格
        self.x_mesh, self.y_mesh = np.meshgrid(self.x_grid, self.y_grid, indexing='ij')
    
    def _weight_function(self, persistence: float, dim: int) -> float:
        """
        权重函数
        
        参数:
            persistence: 持久性（death - birth）
            dim: 同调维度
            
        返回:
            weight: 权重值
        """
        # 基本权重：持久性越长，权重越大
        weight = persistence ** self.weight_alpha
        
        # 应用arctan变换（平滑）
        weight = np.arctan(self.weight_c * weight)
        
        # 根据维度调整（可选）
        if dim == 0:
            # H0特征通常较多，可以降低权重
            weight *= 0.8
        elif dim == 2:
            # H2特征通常较少且重要，可以增加权重
            weight *= 1.2
        
        return weight
    
    def batch_convert(self, diagrams_list: List[Dict[int, np.ndarray]], 
                      verbose: bool = False) -> np.ndarray:
        """
        批量转换持续同调图
        
        参数:
            diagrams_list: 持续同调图列表
            verbose: 是否显示进度
            
        返回:
            features_matrix: (N, D) 特征矩阵
        """
        from tqdm import tqdm
        
        features_list = []
        
        iterator = tqdm(diagrams_list, desc="Converting diagrams") if verbose else diagrams_list
        
        for i, diagrams in enumerate(iterator):
            try:
                features = self.convert(diagrams)
                features_list.append(features)
            except Exception as e:
                warnings.warn(f"转换图 {i} 失败: {e}")
                # 创建零特征
                if features_list:
                    zero_features = np.zeros_like(features_list[0])
                else:
                    # 需要知道特征维度，先尝试计算一个
                    try:
                        sample_features = self.convert({0: np.array([[0.1, 0.2]])})
                        zero_features = np.zeros_like(sample_features)
                    except:
                        # 默认维度
                        if self.concatenation_mode == "concat":
                            dim = 3 * self.resolution * self.resolution
                        else:
                            dim = self.resolution * self.resolution * 3
                        zero_features = np.zeros(dim)
                features_list.append(zero_features)
        
        return np.array(features_list)
    
    def get_feature_dimension(self) -> int:
        """
        获取特征向量的维度
        
        返回:
            dim: 特征维度
        """
        # 创建一个虚拟图来计算特征维度
        test_diagram = {0: np.array([[0.1, 0.2]]), 
                        1: np.array([[0.2, 0.3]]), 
                        2: np.array([[0.3, 0.4]])}
        
        test_features = self.convert(test_diagram)
        return len(test_features)
    
    def compute_diagram_statistics(self, diagrams: Dict[int, np.ndarray]) -> Dict[str, float]:
        """
        计算持续同调图的统计特征（替代PI的简单特征）
        
        参数:
            diagrams: 持续同调图
            
        返回:
            stats: 统计特征字典
        """
        stats = {}
        
        for dim in range(3):  # H0, H1, H2
            diagram = diagrams.get(dim, np.empty((0, 2)))
            prefix = f"dim{dim}"
            
            if len(diagram) == 0:
                stats[f"{prefix}_count"] = 0
                stats[f"{prefix}_mean_persistence"] = 0.0
                stats[f"{prefix}_total_persistence"] = 0.0
                stats[f"{prefix}_max_persistence"] = 0.0
                stats[f"{prefix}_std_persistence"] = 0.0
                continue
            
            births = diagram[:, 0]
            deaths = diagram[:, 1]
            persistences = deaths - births
            
            # 基本统计
            stats[f"{prefix}_count"] = len(diagram)
            stats[f"{prefix}_mean_birth"] = np.mean(births)
            stats[f"{prefix}_mean_death"] = np.mean(deaths)
            stats[f"{prefix}_mean_persistence"] = np.mean(persistences)
            stats[f"{prefix}_total_persistence"] = np.sum(persistences)
            stats[f"{prefix}_max_persistence"] = np.max(persistences)
            stats[f"{prefix}_std_persistence"] = np.std(persistences)
            
            # 分位数
            if len(persistences) >= 5:
                for q in [0.25, 0.5, 0.75, 0.9]:
                    stats[f"{prefix}_persistence_q{int(q*100)}"] = np.quantile(persistences, q)
        
        # 跨维度统计
        all_persistences = []
        for dim in range(3):
            diagram = diagrams.get(dim, np.empty((0, 2)))
            if len(diagram) > 0:
                all_persistences.extend(diagram[:, 1] - diagram[:, 0])
        
        if all_persistences:
            all_persistences = np.array(all_persistences)
            stats["all_dims_total_persistence"] = np.sum(all_persistences)
            stats["all_dims_mean_persistence"] = np.mean(all_persistences)
            stats["all_dims_max_persistence"] = np.max(all_persistences)
        
        return stats


def test_feature_vectorizer():
    """测试特征向量化器"""
    print("测试特征向量化器...")
    
    # 创建测试持续同调图
    np.random.seed(42)
    
    # H0: 一些连通分量
    h0_diagram = np.array([
        [0.0, 0.1],
        [0.0, 0.2],
        [0.1, 0.3],
        [0.2, 0.4]
    ])
    
    # H1: 一些环
    h1_diagram = np.array([
        [0.3, 0.6],
        [0.4, 0.7],
        [0.5, 0.8]
    ])
    
    # H2: 一些空腔（球体特征）
    h2_diagram = np.array([
        [0.6, 1.2]
    ])
    
    diagrams = {
        0: h0_diagram,
        1: h1_diagram,
        2: h2_diagram
    }
    
    # 测试不同配置
    print("\n1. 测试默认配置:")
    vectorizer1 = FeatureVectorizer(resolution=16, sigma=0.15)
    features1 = vectorizer1.convert(diagrams)
    print(f"  特征维度: {len(features1)}")
    print(f"  特征范围: [{np.min(features1):.3f}, {np.max(features1):.3f}]")
    
    print("\n2. 测试拼接模式:")
    vectorizer2 = FeatureVectorizer(resolution=16, concatenation_mode="stack")
    features2 = vectorizer2.convert(diagrams)
    print(f"  特征形状: {features2.shape}")
    
    print("\n3. 测试对数变换:")
    vectorizer3 = FeatureVectorizer(resolution=16, use_log=True)
    features3 = vectorizer3.convert(diagrams)
    print(f"  特征范围: [{np.min(features3):.3f}, {np.max(features3):.3f}]")
    
    print("\n4. 测试批量转换:")
    diagrams_list = [diagrams, diagrams, diagrams]
    features_batch = vectorizer1.batch_convert(diagrams_list, verbose=False)
    print(f"  批量特征形状: {features_batch.shape}")
    
    print("\n5. 测试统计特征:")
    stats = vectorizer1.compute_diagram_statistics(diagrams)
    print(f"  统计特征数量: {len(stats)}")
    print(f"  示例统计量:")
    for key in list(stats.keys())[:5]:
        print(f"    {key}: {stats[key]:.3f}")
    
    print("\n6. 测试空图:")
    empty_diagrams = {0: np.empty((0, 2)), 1: np.empty((0, 2)), 2: np.empty((0, 2))}
    empty_features = vectorizer1.convert(empty_diagrams)
    print(f"  空图特征: 全零 ({np.all(empty_features == 0)})")
    
    return True


if __name__ == "__main__":
    test_feature_vectorizer()
    print("\n特征向量化器测试完成!")