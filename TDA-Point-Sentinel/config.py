"""
全局配置文件，管理所有超参数和实验设置。
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PreprocessConfig:
    """预处理配置"""
    # 采样点数
    num_points: int = 512
    # 是否归一化
    normalize: bool = True
    # 是否使用FPS采样
    use_fps: bool = True
    # FPS采样点数（如果与num_points不同）
    fps_num_points: Optional[int] = None
    
    def __post_init__(self):
        if self.fps_num_points is None:
            self.fps_num_points = self.num_points


@dataclass
class TDAConfig:
    """拓扑数据分析配置"""
    # 复形类型: "alpha" (推荐, 3D极快) 或 "rips" (通用但慢)
    complex_type: str = "alpha"
    # 最大同调维度 (必须为3以计算 H_2 death time)
    max_dim: int = 3
    # Alpha复形的参数（仅当complex_type="alpha"时使用）
    alpha_max_edge_length: float = float('inf')
    # Rips复形的最大过滤值（仅当complex_type="rips"时使用）
    max_filtration_value: float = 1.0
    # 是否只保留有限死亡时间的特征（过滤对角线上的点）
    only_finite: bool = True
    # 是否使用稀疏矩阵加速（对于大型点云）
    sparse: bool = True
    
    def __post_init__(self):
        assert self.complex_type in ["alpha", "rips"], "complex_type must be 'alpha' or 'rips'"
        assert self.max_dim >= 0, "max_dim must be non-negative"
        if self.complex_type == "alpha":
            # Alpha复形需要安装gudhi
            pass


@dataclass
class VectorizeConfig:
    """特征向量化配置"""
    # Persistence Image 分辨率
    resolution: int = 32
    # 高斯核方差
    sigma: float = 0.1
    # 权重函数参数 C
    weight_c: float = 1.0
    # 权重函数参数 alpha
    weight_alpha: float = 1.0
    # 是否使用标准化
    normalize: bool = True
    # 是否使用对数变换增强小特征
    use_log: bool = False
    # 特征拼接方式: "concat" (拼接) 或 "stack" (堆叠)
    concatenation_mode: str = "concat"
    
    def __post_init__(self):
        assert self.resolution > 0, "resolution must be positive"
        assert self.sigma > 0, "sigma must be positive"
        assert self.concatenation_mode in ["concat", "stack"], "concatenation_mode must be 'concat' or 'stack'"


@dataclass
class DetectorConfig:
    """异常检测器配置"""
    # 模型类型: "ocsvm", "isolation_forest", "lof"
    model: str = "ocsvm"
    # OCSVM 参数 nu (异常比例估计)
    nu: float = 0.1
    # OCSVM 核函数: "linear", "rbf", "poly"
    kernel: str = "rbf"
    # OCSVM gamma 参数 (仅对rbf/poly核有效)
    gamma: str = "scale"
    # Isolation Forest 污染参数
    contamination: float = 0.1
    # 是否使用标准化
    standardize: bool = True
    # 随机种子
    random_state: int = 42
    
    def __post_init__(self):
        assert self.model in ["ocsvm", "isolation_forest", "lof"], "model must be one of: 'ocsvm', 'isolation_forest', 'lof'"
        assert 0 < self.nu <= 1, "nu must be in (0, 1]"
        assert 0 < self.contamination <= 0.5, "contamination must be in (0, 0.5]"


@dataclass
class AttackConfig:
    """攻击配置"""
    # 攻击类型: "pcba", "pointpba", "geoba", "srba"
    attack_type: str = "pcba"
    # 目标标签
    target_label: int = 0
    # 触发器大小（点数）
    trigger_size: int = 10
    # 触发器半径（对于球形触发器）
    trigger_radius: float = 0.05
    # 触发器位置: "random", "center", "surface"
    trigger_position: str = "random"
    # 是否使用刚性变换不变性
    rigid_invariant: bool = False
    # 攻击比例（数据集中被攻击的样本比例）
    attack_ratio: float = 0.3


@dataclass
class DatasetConfig:
    """数据集配置"""
    # 数据集名称: "modelnet40", "scanobjectnn"
    name: str = "modelnet40"
    # 数据路径
    data_path: str = "./data"
    # 训练集比例
    train_ratio: float = 0.8
    # 验证集比例（从训练集中划分）
    val_ratio: float = 0.1
    # 测试集比例
    test_ratio: float = 0.2
    # 类别数量（-1表示使用所有类别）
    num_classes: int = -1
    # 是否使用数据增强
    augment: bool = False
    # 批大小
    batch_size: int = 32
    # 工作线程数
    num_workers: int = 4
    
    def __post_init__(self):
        assert self.name in ["modelnet40", "scanobjectnn"], "dataset name must be 'modelnet40' or 'scanobjectnn'"
        assert 0 < self.train_ratio < 1, "train_ratio must be in (0, 1)"
        assert 0 <= self.val_ratio < 1, "val_ratio must be in [0, 1)"
        assert 0 < self.test_ratio <= 1, "test_ratio must be in (0, 1]"


@dataclass
class ExperimentConfig:
    """实验配置"""
    # 实验名称
    exp_name: str = "tda_defense_experiment"
    # 输出目录
    output_dir: str = "./outputs"
    # 是否保存中间结果
    save_intermediate: bool = True
    # 是否可视化结果
    visualize: bool = True
    # 日志级别: "debug", "info", "warning", "error"
    log_level: str = "info"
    # 设备: "cpu", "cuda", "auto"
    device: str = "auto"
    # 随机种子
    seed: int = 42
    
    def __post_init__(self):
        assert self.log_level in ["debug", "info", "warning", "error"], "invalid log level"
        assert self.device in ["cpu", "cuda", "auto"], "device must be 'cpu', 'cuda', or 'auto'"


# 默认配置实例
default_preprocess_config = PreprocessConfig()
default_tda_config = TDAConfig()
default_vectorize_config = VectorizeConfig()
default_detector_config = DetectorConfig()
default_attack_config = AttackConfig()
default_dataset_config = DatasetConfig()
default_experiment_config = ExperimentConfig()


def get_full_config():
    """获取完整的配置对象"""
    return {
        "preprocess": default_preprocess_config,
        "tda": default_tda_config,
        "vectorize": default_vectorize_config,
        "detector": default_detector_config,
        "attack": default_attack_config,
        "dataset": default_dataset_config,
        "experiment": default_experiment_config,
    }


if __name__ == "__main__":
    # 测试配置
    config = get_full_config()
    print("配置加载成功:")
    for key, value in config.items():
        print(f"  {key}: {value}")