"""
ScanObjectNN 数据加载器
用于真实扫描的3D对象数据集
"""

import numpy as np
from typing import Tuple, List, Dict, Any, Optional
import warnings
from pathlib import Path
import os

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False
    warnings.warn("h5py not installed, .h5 file support disabled")


class ScanObjectNNDataset:
    """
    ScanObjectNN 数据集加载器
    
    ScanObjectNN是一个真实扫描的3D对象数据集，包含15个类别。
    数据通常以.h5格式存储。
    """
    
    # ScanObjectNN类别
    SCANOBJECTNN_CATEGORIES = [
        "bag", "bin", "box", "cabinet", "chair",
        "desk", "display", "door", "shelf", "table",
        "bed", "pillow", "sink", "sofa", "toilet"
    ]
    
    def __init__(self,
                 data_root: str = "./data/scanobjectnn",
                 split: str = "train",
                 variant: str = "main_split",  # "main_split", "bg_only", "pb_t50_rs"
                 num_points: int = 1024,
                 normalize: bool = True,
                 use_fps: bool = False,
                 fps_num_points: Optional[int] = None,
                 categories: Optional[List[str]] = None,
                 transform=None):
        """
        初始化ScanObjectNN数据集
        
        参数:
            data_root: 数据根目录
            split: 数据集分割，"train" 或 "test"
            variant: 数据集变体
                - "main_split": 主要分割（默认）
                - "bg_only": 仅背景
                - "pb_t50_rs": 50%平移和旋转
            num_points: 每个点云的目标点数
            normalize: 是否归一化点云
            use_fps: 是否使用FPS采样
            fps_num_points: FPS采样点数
            categories: 要加载的类别列表
            transform: 数据增强变换
        """
        self.data_root = Path(data_root)
        self.split = split
        self.variant = variant
        self.num_points = num_points
        self.normalize = normalize
        self.use_fps = use_fps
        self.fps_num_points = fps_num_points or num_points
        self.transform = transform
        
        # 类别处理
        self.categories = categories or self.SCANOBJECTNN_CATEGORIES
        self.category_to_idx = {cat: i for i, cat in enumerate(self.categories)}
        
        # 加载数据
        self.point_clouds, self.labels, self.names = self._load_data()
        
        print(f"Loaded {len(self.point_clouds)} point clouds from ScanObjectNN ({variant})")
    
    def _load_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """加载点云数据"""
        point_clouds = []
        labels = []
        names = []
        
        # 尝试从HDF5文件加载
        if self._has_h5_files():
            pc, lbl, nms = self._load_h5_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        else:
            # 生成模拟数据用于测试
            warnings.warn(f"未找到ScanObjectNN数据文件，生成模拟数据用于测试")
            pc, lbl, nms = self._generate_synthetic_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        
        return point_clouds, labels, names
    
    def _has_h5_files(self) -> bool:
        """检查是否有HDF5文件"""
        if not H5PY_AVAILABLE:
            return False
        
        # ScanObjectNN常见的文件名模式
        filename = f"ScanObjectNN_{self.variant}_{self.split}.h5"
        filepath = self.data_root / filename
        
        return filepath.exists()
    
    def _load_h5_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """从HDF5文件加载数据"""
        point_clouds = []
        labels = []
        names = []
        
        filename = f"ScanObjectNN_{self.variant}_{self.split}.h5"
        filepath = self.data_root / filename
        
        try:
            with h5py.File(filepath, 'r') as f:
                # ScanObjectNN的数据结构
                if 'data' in f:
                    data = f['data'][:]  # (N, 2048, 3) 或 (N, num_points, 3)
                elif 'points' in f:
                    data = f['points'][:]
                else:
                    raise KeyError("HDF5文件中未找到'data'或'points'键")
                
                if 'label' in f:
                    labels_data = f['label'][:]  # (N,)
                elif 'labels' in f:
                    labels_data = f['labels'][:]
                else:
                    raise KeyError("HDF5文件中未找到'label'或'labels'键")
                
                # 处理每个样本
                for i in range(len(data)):
                    pc = data[i]  # (num_points, 3)
                    
                    # 移除NaN值
                    pc = pc[~np.isnan(pc).any(axis=1)]
                    
                    if len(pc) == 0:
                        warnings.warn(f"样本 {i} 所有点都是NaN，跳过")
                        continue
                    
                    # 采样到目标点数
                    if len(pc) > self.num_points:
                        indices = np.random.choice(len(pc), self.num_points, replace=False)
                        pc = pc[indices]
                    elif len(pc) < self.num_points:
                        # 重复点以补全
                        repeat_times = self.num_points // len(pc) + 1
                        pc = np.tile(pc, (repeat_times, 1))[:self.num_points]
                    
                    # 归一化
                    if self.normalize:
                        pc = self._normalize_point_cloud(pc)
                    
                    point_clouds.append(pc)
                    
                    # 标签处理
                    label_val = labels_data[i]
                    if isinstance(label_val, (list, np.ndarray)):
                        label_val = label_val[0] if len(label_val) > 0 else 0
                    labels.append(int(label_val))
                    
                    names.append(f"{self.variant}_{self.split}_{i}")
                    
        except Exception as e:
            warnings.warn(f"加载ScanObjectNN HDF5文件 {filepath} 失败: {e}")
            # 回退到生成模拟数据
            return self._generate_synthetic_data()
        
        return point_clouds, labels, names
    
    def _generate_synthetic_data(self, num_samples: int = 200) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """生成合成数据用于测试"""
        point_clouds = []
        labels = []
        names = []
        
        # 为每个类别生成一些样本
        samples_per_class = max(1, num_samples // len(self.categories))
        
        for class_idx, category in enumerate(self.categories):
            for i in range(samples_per_class):
                # 根据类别生成不同的形状
                if category in ["bag", "bin", "box"]:
                    pc = self._generate_box_like(self.num_points)
                elif category in ["chair", "sofa", "bed"]:
                    pc = self._generate_furniture_like(self.num_points, category)
                elif category in ["table", "desk"]:
                    pc = self._generate_table_like(self.num_points)
                elif category in ["display", "cabinet", "shelf"]:
                    pc = self._generate_rectangular_prism(self.num_points)
                elif category in ["door"]:
                    pc = self._generate_door_like(self.num_points)
                elif category in ["pillow"]:
                    pc = self._generate_pillow_like(self.num_points)
                elif category in ["sink", "toilet"]:
                    pc = self._generate_bathroom_fixture(self.num_points, category)
                else:
                    # 默认生成随机点云
                    pc = np.random.randn(self.num_points, 3) * 0.5
                
                # 添加噪声模拟扫描数据
                pc = self._add_scan_noise(pc)
                
                # 归一化
                if self.normalize:
                    pc = self._normalize_point_cloud(pc)
                
                point_clouds.append(pc)
                labels.append(class_idx)
                names.append(f"synthetic_{category}_{i}")
        
        # 如果样本数不够，补充一些随机样本
        while len(point_clouds) < num_samples:
            class_idx = np.random.randint(0, len(self.categories))
            pc = np.random.randn(self.num_points, 3) * 0.5
            pc = self._add_scan_noise(pc)
            
            if self.normalize:
                pc = self._normalize_point_cloud(pc)
            
            point_clouds.append(pc)
            labels.append(class_idx)
            names.append(f"synthetic_random_{len(point_clouds)}")
        
        return point_clouds, labels, names
    
    def _generate_box_like(self, n_points: int) -> np.ndarray:
        """生成盒子状点云"""
        # 生成立方体并稍微变形
        points = []
        while len(points) < n_points:
            # 随机选择面
            face = np.random.randint(0, 6)
            
            # 在面上生成点
            if face == 0:  # x = 1
                x, y, z = 1, np.random.uniform(-1, 1, 2)
            elif face == 1:  # x = -1
                x, y, z = -1, np.random.uniform(-1, 1, 2)
            elif face == 2:  # y = 1
                y, x, z = 1, np.random.uniform(-1, 1, 2)
            elif face == 3:  # y = -1
                y, x, z = -1, np.random.uniform(-1, 1, 2)
            elif face == 4:  # z = 1
                z, x, y = 1, np.random.uniform(-1, 1, 2)
            else:  # z = -1
                z, x, y = -1, np.random.uniform(-1, 1, 2)
            
            # 添加轻微变形
            deformation = np.random.normal(0, 0.05, 3)
            points.append([x + deformation[0], y + deformation[1], z + deformation[2]])
        
        return np.array(points[:n_points])
    
    def _generate_furniture_like(self, n_points: int, furniture_type: str) -> np.ndarray:
        """生成家具状点云"""
        points = []
        
        if furniture_type == "chair":
            # 椅子：座位+靠背+腿
            while len(points) < n_points:
                # 随机选择部件
                part = np.random.random()
                
                if part < 0.4:  # 座位
                    x = np.random.uniform(-0.8, 0.8)
                    y = np.random.uniform(-0.8, 0.8)
                    z = 0.2 + np.random.normal(0, 0.05)
                elif part < 0.7:  # 靠背
                    x = np.random.uniform(-0.7, 0.7)
                    y = 0.8  # 靠背在y方向
                    z = np.random.uniform(0.2, 1.2)
                else:  # 腿
                    leg = np.random.randint(0, 4)
                    if leg == 0:  # 前左
                        x, y = -0.7, -0.7
                    elif leg == 1:  # 前右
                        x, y = 0.7, -0.7
                    elif leg == 2:  # 后左
                        x, y = -0.7, 0.7
                    else:  # 后右
                        x, y = 0.7, 0.7
                    z = np.random.uniform(0, 0.2)
                
                points.append([x, y, z])
        
        elif furniture_type == "sofa":
            # 沙发：长座位+靠背+扶手
            while len(points) < n_points:
                part = np.random.random()
                
                if part < 0.5:  # 座位
                    x = np.random.uniform(-1.2, 1.2)
                    y = np.random.uniform(-0.8, 0.8)
                    z = 0.2 + np.random.normal(0, 0.05)
                elif part < 0.7:  # 靠背
                    x = np.random.uniform(-1.2, 1.2)
                    y = 0.8
                    z = np.random.uniform(0.2, 1.0)
                else:  # 扶手
                    side = 1 if np.random.random() < 0.5 else -1
                    x = side * 1.2
                    y = np.random.uniform(-0.8, 0.8)
                    z = np.random.uniform(0.2, 0.8)
                
                points.append([x, y, z])
        
        else:  # bed
            # 床：大平面+床头板
            while len(points) < n_points:
                part = np.random.random()
                
                if part < 0.8:  # 床垫
                    x = np.random.uniform(-1.5, 1.5)
                    y = np.random.uniform(-1.0, 1.0)
                    z = 0.1 + np.random.normal(0, 0.03)
                else:  # 床头板
                    x = np.random.uniform(-1.2, 1.2)
                    y = 1.0  # 床头在y方向
                    z = np.random.uniform(0.1, 0.8)
                
                points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_table_like(self, n_points: int) -> np.ndarray:
        """生成桌子状点云"""
        points = []
        
        while len(points) < n_points:
            part = np.random.random()
            
            if part < 0.6:  # 桌面
                x = np.random.uniform(-1.0, 1.0)
                y = np.random.uniform(-0.8, 0.8)
                z = 0.8 + np.random.normal(0, 0.05)
            else:  # 桌腿
                leg = np.random.randint(0, 4)
                if leg == 0:  # 前左
                    x, y = -0.8, -0.6
                elif leg == 1:  # 前右
                    x, y = 0.8, -0.6
                elif leg == 2:  # 后左
                    x, y = -0.8, 0.6
                else:  # 后右
                    x, y = 0.8, 0.6
                z = np.random.uniform(0, 0.8)
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_rectangular_prism(self, n_points: int) -> np.ndarray:
        """生成长方体点云"""
        return self._generate_box_like(n_points)
    
    def _generate_door_like(self, n_points: int) -> np.ndarray:
        """生成门状点云"""
        points = []
        
        while len(points) < n_points:
            # 门是薄的长方体
            face = np.random.randint(0, 6)
            
            # 门尺寸：高2，宽0.8，厚0.05
            if face == 0:  # 前面
                x = np.random.uniform(-0.4, 0.4)
                y = np.random.uniform(0, 2.0)
                z = 0.025
            elif face == 1:  # 后面
                x = np.random.uniform(-0.4, 0.4)
                y = np.random.uniform(0, 2.0)
                z = -0.025
            elif face == 2:  # 左面
                x = -0.4
                y = np.random.uniform(0, 2.0)
                z = np.random.uniform(-0.025, 0.025)
            elif face == 3:  # 右面
                x = 0.4
                y = np.random.uniform(0, 2.0)
                z = np.random.uniform(-0.025, 0.025)
            elif face == 4:  # 顶面
                x = np.random.uniform(-0.4, 0.4)
                y = 2.0
                z = np.random.uniform(-0.025, 0.025)
            else:  # 底面
                x = np.random.uniform(-0.4, 0.4)
                y = 0
                z = np.random.uniform(-0.025, 0.025)
            
            # 缩放以适应单位球
            points.append([x * 0.5, (y - 1.0) * 0.5, z * 10])  # 调整比例
        
        return np.array(points[:n_points])
    
    def _generate_pillow_like(self, n_points: int) -> np.ndarray:
        """生成枕头状点云"""
        # 枕头是柔软的立方体
        points = []
        
        while len(points) < n_points:
            # 在略微变形的立方体内生成点
            x = np.random.uniform(-0.6, 0.6)
            y = np.random.uniform(-0.4, 0.4)
            z = np.random.uniform(-0.2, 0.2)
            
            # 添加柔软变形
            deformation = (1 - (x**2 + y**2 + z**2) / 1.0) * 0.1
            z += deformation
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_bathroom_fixture(self, n_points: int, fixture_type: str) -> np.ndarray:
        """生成浴室设备点云"""
        points = []
        
        if fixture_type == "sink":
            # 水槽：碗状+台面
            while len(points) < n_points:
                part = np.random.random()
                
                if part < 0.3:  # 台面
                    x = np.random.uniform(-0.8, 0.8)
                    y = np.random.uniform(-0.6, 0.6)
                    z = 0.8 + np.random.normal(0, 0.03)
                elif part < 0.6:  # 水槽碗
                    # 在碗内生成点
                    angle = np.random.uniform(0, 2*np.pi)
                    radius = np.random.uniform(0, 0.5)
                    x = radius * np.cos(angle)
                    y = radius * np.sin(angle)
                    z = 0.6 - np.sqrt(0.5**2 - radius**2) * 0.5
                else:  # 水龙头
                    x = np.random.uniform(-0.1, 0.1)
                    y = 0.4
                    z = np.random.uniform(0.8, 1.2)
                
                points.append([x, y, z])
        
        else:  # toilet
            # 马桶：座位+水箱+底座
            while len(points) < n_points:
                part = np.random.random()
                
                if part < 0.4:  # 座位
                    angle = np.random.uniform(0, 2*np.pi)
                    radius = np.random.uniform(0.2, 0.4)
                    x = radius * np.cos(angle)
                    y = radius * np.sin(angle) - 0.3
                    z = 0.4 + np.random.normal(0, 0.05)
                elif part < 0.7:  # 水箱
                    x = np.random.uniform(-0.3, 0.3)
                    y = 0.3
                    z = np.random.uniform(0.4, 0.8)
                else:  # 底座
                    x = np.random.uniform(-0.4, 0.4)
                    y = np.random.uniform(-0.6, 0.1)
                    z = np.random.uniform(0, 0.4)
                
                points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _add_scan_noise(self, pc: np.ndarray) -> np.ndarray:
        """添加扫描噪声模拟真实扫描数据"""
        # 高斯噪声
        noise = np.random.normal(0, 0.02, pc.shape)
        pc_noisy = pc + noise
        
        # 模拟缺失点（随机移除一些点）
        if len(pc_noisy) > 100:
            remove_mask = np.random.random(len(pc_noisy)) < 0.1
            pc_noisy = pc_noisy[~remove_mask]
            
            # 如果移除太多点，补充一些
            if len(pc_noisy) < self.num_points * 0.8:
                # 复制现有点来补充
                needed = self.num_points - len(pc_noisy)
                indices = np.random.choice(len(pc_noisy), needed, replace=True)
                pc_noisy = np.vstack([pc_noisy, pc_noisy[indices]])
        
        return pc_noisy
    
    def _normalize_point_cloud(self, pc: np.ndarray) -> np.ndarray:
        """归一化点云到单位球内"""
        centroid = np.mean(pc, axis=0)
        pc_centered = pc - centroid
        max_dist = np.max(np.sqrt(np.sum(pc_centered ** 2, axis=1)))
        if max_dist < 1e-8:
            max_dist = 1e-8
        return pc_centered / max_dist
    
    def __len__(self) -> int:
        return len(self.point_clouds)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取单个样本"""
        pc = self.point_clouds[idx].copy()
        label = self.labels[idx]
        name = self.names[idx]
        
        # 应用FPS采样（如果需要）
        if self.use_fps:
            from ..utils.point_cloud_ops import farthest_point_sample
            pc_sampled, _ = farthest_point_sample(pc, self.fps_num_points)
            pc = pc_sampled
        
        # 应用变换（数据增强）
        if self.transform:
            pc = self.transform(pc)
        
        return {
            'points': pc.astype(np.float32),
            'label': label,
            'name': name,
            'category': self.categories[label] if label < len(self.categories) else 'unknown'
        }
    
    def get_category_distribution(self) -> Dict[str, int]:
        """获取类别分布"""
        from collections import Counter
        category_counts = Counter([self.categories[l] for l in self.labels])
        return dict(category_counts)
    
    def split_dataset(self, ratio: float = 0.8, seed: int = 42) -> Tuple['ScanObjectNNDataset', 'ScanObjectNNDataset']:
        """分割数据集为训练集和验证集"""
        np.random.seed(seed)
        indices = np.random.permutation(len(self))
        split_idx = int(len(self) * ratio)
        
        # 创建训练集副本
        train_dataset = ScanObjectNNDataset(
            data_root=str(self.data_root),
            split=self.split,
            variant=self.variant,
            num_points=self.num_points,
            normalize=self.normalize,
            use_fps=self.use_fps,
            fps_num_points=self.fps_num_points,
            categories=self.categories,
            transform=self.transform
        )
        
        # 创建验证集副本
        val_dataset = ScanObjectNNDataset(
            data_root=str(self.data_root),
            split=self.split,
            variant=self.variant,
            num_points=self.num_points,
            normalize=self.normalize,
            use_fps=self.use_fps,
            fps_num_points=self.fps_num_points,
            categories=self.categories,
            transform=self.transform
        )
        
        # 手动设置数据
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_dataset.point_clouds = [self.point_clouds[i] for i in train_indices]
        train_dataset.labels = [self.labels[i] for i in train_indices]
        train_dataset.names = [self.names[i] for i in train_indices]
        
        val_dataset.point_clouds = [self.point_clouds[i] for i in val_indices]
        val_dataset.labels = [self.labels[i] for i in val_indices]
        val_dataset.names = [self.names[i] for i in val_indices]
        
        return train_dataset, val_dataset


def test_scanobjectnn_loader():
    """测试ScanObjectNN数据加载器"""
    print("测试ScanObjectNN数据加载器...")
    
    # 创建模拟数据集
    dataset = ScanObjectNNDataset(
        data_root="./data/scanobjectnn",
        split="train",
        variant="main_split",
        num_points=512,
        normalize=True,
        use_fps=False,
        categories=["chair", "table", "bed"]
    )
    
    print(f"数据集大小: {len(dataset)}")
    print(f"类别: {dataset.categories}")
    
    # 检查第一个样本
    sample = dataset[0]
    print(f"\n第一个样本:")
    print(f"  点云形状: {sample['points'].shape}")
    print(f"  标签: {sample['label']} ({sample['category']})")
    print(f"  名称: {sample['name']}")
    
    # 检查类别分布
    dist = dataset.get_category_distribution()
    print(f"\n类别分布: {dist}")
    
    # 测试数据集分割
    train_set, val_set = dataset.split_dataset(ratio=0.8)
    print(f"\n训练集大小: {len(train_set)}")
    print(f"验证集大小: {len(val_set)}")
    
    return True


if __name__ == "__main__":
    test_scanobjectnn_loader()
    print("\nScanObjectNN数据加载器测试完成!")