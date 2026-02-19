"""
ModelNet40 数据加载器
支持从.h5或.off文件加载点云数据
"""

import os
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import warnings
from pathlib import Path

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False
    warnings.warn("h5py not installed, .h5 file support disabled")

try:
    from plyfile import PlyData
    PLY_AVAILABLE = True
except ImportError:
    PLY_AVAILABLE = False
    warnings.warn("plyfile not installed, .ply file support disabled")


class ModelNet40Dataset:
    """
    ModelNet40 数据集加载器
    
    支持格式:
    - .h5 (HDF5格式，常见于PointNet/PointNet++)
    - .off (Object File Format)
    - .ply (Polygon File Format)
    - 模拟数据（用于测试）
    """
    
    def __init__(self, 
                 data_root: str = "./data/modelnet40",
                 split: str = "train",
                 num_points: int = 1024,
                 normalize: bool = True,
                 use_fps: bool = False,
                 fps_num_points: Optional[int] = None,
                 categories: Optional[List[str]] = None,
                 transform=None):
        """
        初始化数据集
        
        参数:
            data_root: 数据根目录
            split: 数据集分割，"train" 或 "test"
            num_points: 每个点云的目标点数
            normalize: 是否归一化点云
            use_fps: 是否使用FPS采样
            fps_num_points: FPS采样点数（如果与num_points不同）
            categories: 要加载的类别列表，None表示加载所有类别
            transform: 数据增强变换
        """
        self.data_root = Path(data_root)
        self.split = split
        self.num_points = num_points
        self.normalize = normalize
        self.use_fps = use_fps
        self.fps_num_points = fps_num_points or num_points
        self.transform = transform
        
        # 类别处理
        self.categories = categories or self._get_all_categories()
        self.category_to_idx = {cat: i for i, cat in enumerate(self.categories)}
        
        # 加载数据
        self.point_clouds, self.labels, self.names = self._load_data()
        
        print(f"Loaded {len(self.point_clouds)} point clouds from {len(self.categories)} categories")
    
    def _get_all_categories(self) -> List[str]:
        """获取所有可用类别"""
        # 尝试从shape_names.txt读取
        shape_names_file = self.data_root / "shape_names.txt"
        if shape_names_file.exists():
            with open(shape_names_file, 'r') as f:
                categories = [line.strip() for line in f]
            return categories
        
        # 尝试从目录结构推断
        if (self.data_root / "ply_data_train0.h5").exists():
            # HDF5格式，需要从文件读取类别
            if H5PY_AVAILABLE:
                try:
                    with h5py.File(self.data_root / "ply_data_train0.h5", 'r') as f:
                        if 'label' in f:
                            # 获取唯一标签
                            labels = f['label'][:]
                            unique_labels = np.unique(labels)
                            return [f"class_{i}" for i in unique_labels]
                except:
                    pass
        
        # 默认返回一些常见类别（用于测试）
        warnings.warn(f"无法从 {self.data_root} 读取类别信息，使用默认类别")
        return [
            "airplane", "bathtub", "bed", "bench", "bookshelf",
            "bottle", "bowl", "car", "chair", "cone",
            "cup", "curtain", "desk", "door", "dresser",
            "flower_pot", "glass_box", "guitar", "keyboard", "lamp",
            "laptop", "mantel", "monitor", "night_stand", "person",
            "piano", "plant", "radio", "range_hood", "sink",
            "sofa", "stairs", "stool", "table", "tent",
            "toilet", "tv_stand", "vase", "wardrobe", "xbox"
        ]
    
    def _load_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """加载点云数据"""
        point_clouds = []
        labels = []
        names = []
        
        # 尝试不同格式
        if self._has_h5_files():
            pc, lbl, nms = self._load_h5_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        elif self._has_off_files():
            pc, lbl, nms = self._load_off_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        elif self._has_ply_files():
            pc, lbl, nms = self._load_ply_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        else:
            # 生成模拟数据用于测试
            warnings.warn(f"未找到数据文件，生成模拟数据用于测试")
            pc, lbl, nms = self._generate_synthetic_data()
            point_clouds.extend(pc)
            labels.extend(lbl)
            names.extend(nms)
        
        return point_clouds, labels, names
    
    def _has_h5_files(self) -> bool:
        """检查是否有HDF5文件"""
        if not H5PY_AVAILABLE:
            return False
        
        # 检查常见的HDF5文件名模式
        patterns = [
            f"ply_data_{self.split}*.h5",
            f"modelnet40_{self.split}.h5",
            f"{self.split}.h5"
        ]
        
        for pattern in patterns:
            if list(self.data_root.glob(pattern)):
                return True
        return False
    
    def _has_off_files(self) -> bool:
        """检查是否有OFF文件"""
        # 检查目录结构
        for category in self.categories:
            category_dir = self.data_root / category / self.split
            if category_dir.exists() and list(category_dir.glob("*.off")):
                return True
        return False
    
    def _has_ply_files(self) -> bool:
        """检查是否有PLY文件"""
        if not PLY_AVAILABLE:
            return False
        
        # 检查目录结构
        for category in self.categories:
            category_dir = self.data_root / category / self.split
            if category_dir.exists() and list(category_dir.glob("*.ply")):
                return True
        return False
    
    def _load_h5_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """从HDF5文件加载数据"""
        point_clouds = []
        labels = []
        names = []
        
        # 查找所有匹配的HDF5文件
        h5_files = list(self.data_root.glob(f"ply_data_{self.split}*.h5"))
        h5_files.sort()  # 确保顺序一致
        
        for h5_file in h5_files:
            try:
                with h5py.File(h5_file, 'r') as f:
                    # 读取数据
                    data = f['data'][:]  # (N, 2048, 3)
                    label = f['label'][:]  # (N,)
                    
                    # 重塑并采样
                    for i in range(len(data)):
                        pc = data[i]  # (2048, 3)
                        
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
                        labels.append(int(label[i][0]))
                        names.append(f"{h5_file.stem}_{i}")
                        
            except Exception as e:
                warnings.warn(f"加载HDF5文件 {h5_file} 失败: {e}")
        
        return point_clouds, labels, names
    
    def _load_off_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """从OFF文件加载数据"""
        point_clouds = []
        labels = []
        names = []
        
        for category_idx, category in enumerate(self.categories):
            category_dir = self.data_root / category / self.split
            
            if not category_dir.exists():
                continue
            
            # 查找所有OFF文件
            off_files = list(category_dir.glob("*.off"))
            
            for off_file in off_files:
                try:
                    pc = self._read_off_file(off_file)
                    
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
                    labels.append(category_idx)
                    names.append(f"{category}/{off_file.stem}")
                    
                except Exception as e:
                    warnings.warn(f"加载OFF文件 {off_file} 失败: {e}")
        
        return point_clouds, labels, names
    
    def _read_off_file(self, filepath: Path) -> np.ndarray:
        """读取OFF文件"""
        with open(filepath, 'r') as f:
            # 读取文件头
            header = f.readline().strip()
            if header not in ["OFF", "COFF"]:
                # 尝试跳过注释行
                while header and not header[0].isdigit():
                    header = f.readline().strip()
            
            # 读取顶点数、面数、边数
            if header in ["OFF", "COFF"]:
                counts = f.readline().strip().split()
            else:
                counts = header.split()
            
            n_vertices = int(counts[0])
            
            # 读取顶点
            vertices = []
            for _ in range(n_vertices):
                line = f.readline().strip()
                if not line:
                    continue
                coords = line.split()[:3]  # 只取前三个坐标
                vertices.append([float(c) for c in coords])
        
        return np.array(vertices)
    
    def _load_ply_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """从PLY文件加载数据"""
        point_clouds = []
        labels = []
        names = []
        
        for category_idx, category in enumerate(self.categories):
            category_dir = self.data_root / category / self.split
            
            if not category_dir.exists():
                continue
            
            # 查找所有PLY文件
            ply_files = list(category_dir.glob("*.ply"))
            
            for ply_file in ply_files:
                try:
                    plydata = PlyData.read(str(ply_file))
                    
                    # 提取顶点
                    vertices = plydata['vertex']
                    x = vertices['x']
                    y = vertices['y']
                    z = vertices['z']
                    pc = np.stack([x, y, z], axis=1)
                    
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
                    labels.append(category_idx)
                    names.append(f"{category}/{ply_file.stem}")
                    
                except Exception as e:
                    warnings.warn(f"加载PLY文件 {ply_file} 失败: {e}")
        
        return point_clouds, labels, names
    
    def _generate_synthetic_data(self, num_samples: int = 100) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """生成合成数据用于测试"""
        point_clouds = []
        labels = []
        names = []
        
        # 生成一些简单形状
        shapes = [
            self._generate_sphere,
            self._generate_cube,
            self._generate_cylinder,
            self._generate_cone,
            self._generate_torus
        ]
        
        for i in range(num_samples):
            # 随机选择形状
            shape_idx = i % len(shapes)
            shape_func = shapes[shape_idx]
            
            # 生成点云
            pc = shape_func(self.num_points)
            
            # 添加随机旋转和噪声
            if self.transform:
                pc = self.transform(pc)
            
            # 归一化
            if self.normalize:
                pc = self._normalize_point_cloud(pc)
            
            point_clouds.append(pc)
            labels.append(shape_idx)
            names.append(f"synthetic_{i}")
        
        return point_clouds, labels, names
    
    def _generate_sphere(self, n_points: int) -> np.ndarray:
        """生成球体点云"""
        # 在球面上均匀采样
        phi = np.random.uniform(0, 2*np.pi, n_points)
        costheta = np.random.uniform(-1, 1, n_points)
        theta = np.arccos(costheta)
        
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        
        return np.stack([x, y, z], axis=1)
    
    def _generate_cube(self, n_points: int) -> np.ndarray:
        """生成立方体点云"""
        # 在立方体表面均匀采样
        points = []
        while len(points) < n_points:
            # 随机选择面
            face = np.random.randint(0, 6)
            
            # 在[-1, 1]范围内生成点
            if face == 0:  # x = 1
                x = 1
                y, z = np.random.uniform(-1, 1, 2)
            elif face == 1:  # x = -1
                x = -1
                y, z = np.random.uniform(-1, 1, 2)
            elif face == 2:  # y = 1
                y = 1
                x, z = np.random.uniform(-1, 1, 2)
            elif face == 3:  # y = -1
                y = -1
                x, z = np.random.uniform(-1, 1, 2)
            elif face == 4:  # z = 1
                z = 1
                x, y = np.random.uniform(-1, 1, 2)
            else:  # z = -1
                z = -1
                x, y = np.random.uniform(-1, 1, 2)
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_cylinder(self, n_points: int) -> np.ndarray:
        """生成圆柱体点云"""
        points = []
        while len(points) < n_points:
            # 随机选择圆柱面还是顶/底面
            if np.random.random() < 0.7:  # 圆柱面
                theta = np.random.uniform(0, 2*np.pi)
                z = np.random.uniform(-1, 1)
                x, y = np.cos(theta), np.sin(theta)
            else:  # 顶面或底面
                r = np.sqrt(np.random.random())
                theta = np.random.uniform(0, 2*np.pi)
                x, y = r * np.cos(theta), r * np.sin(theta)
                z = 1 if np.random.random() < 0.5 else -1
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_cone(self, n_points: int) -> np.ndarray:
        """生成圆锥体点云"""
        points = []
        while len(points) < n_points:
            # 随机选择锥面还是底面
            if np.random.random() < 0.7:  # 锥面
                r = np.random.random()
                theta = np.random.uniform(0, 2*np.pi)
                x, y = r * np.cos(theta), r * np.sin(theta)
                z = 1 - r  # 从底面(z=0)到顶点(z=1)
            else:  # 底面
                r = np.sqrt(np.random.random())
                theta = np.random.uniform(0, 2*np.pi)
                x, y = r * np.cos(theta), r * np.sin(theta)
                z = 0
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
    def _generate_torus(self, n_points: int) -> np.ndarray:
        """生成圆环面点云"""
        R = 1.0  # 大半径
        r = 0.3  # 小半径
        
        points = []
        while len(points) < n_points:
            theta = np.random.uniform(0, 2*np.pi)
            phi = np.random.uniform(0, 2*np.pi)
            
            x = (R + r * np.cos(theta)) * np.cos(phi)
            y = (R + r * np.cos(theta)) * np.sin(phi)
            z = r * np.sin(theta)
            
            points.append([x, y, z])
        
        return np.array(points[:n_points])
    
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
    
    def split_dataset(self, ratio: float = 0.8, seed: int = 42) -> Tuple['ModelNet40Dataset', 'ModelNet40Dataset']:
        """分割数据集为训练集和验证集"""
        np.random.seed(seed)
        indices = np.random.permutation(len(self))
        split_idx = int(len(self) * ratio)
        
        # 创建训练集副本
        train_dataset = ModelNet40Dataset(
            data_root=str(self.data_root),
            split=self.split,
            num_points=self.num_points,
            normalize=self.normalize,
            use_fps=self.use_fps,
            fps_num_points=self.fps_num_points,
            categories=self.categories,
            transform=self.transform
        )
        
        # 创建验证集副本
        val_dataset = ModelNet40Dataset(
            data_root=str(self.data_root),
            split=self.split,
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


def test_modelnet_loader():
    """测试ModelNet40数据加载器"""
    print("测试ModelNet40数据加载器...")
    
    # 创建模拟数据集
    dataset = ModelNet40Dataset(
        data_root="./data/modelnet40",
        split="train",
        num_points=512,
        normalize=True,
        use_fps=False,
        categories=["airplane", "chair", "car"]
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
    test_modelnet_loader()
    print("\nModelNet40数据加载器测试完成!")
