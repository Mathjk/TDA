"""
攻击基类
定义所有后门攻击的共同接口
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any, Union
import warnings
from abc import ABC, abstractmethod


class BaseAttack(ABC):
    """
    后门攻击基类
    
    所有具体攻击方法都应该继承这个类并实现inject方法。
    """
    
    def __init__(self, 
                 target_label: int = 0,
                 trigger_param: Optional[Dict[str, Any]] = None,
                 name: str = "BaseAttack"):
        """
        初始化攻击
        
        参数:
            target_label: 目标标签（攻击后样本应被分类为此标签）
            trigger_param: 触发器参数字典
            name: 攻击名称
        """
        self.target_label = target_label
        self.trigger_param = trigger_param or {}
        self.name = name
        
        # 默认参数
        self.default_params = {
            'trigger_size': 10,      # 触发器点数
            'trigger_radius': 0.05,  # 触发器半径（对于球形触发器）
            'trigger_position': 'random',  # 触发器位置
            'rigid_invariant': False,      # 是否刚性变换不变
            'noise_level': 0.01,           # 噪声水平
        }
        
        # 更新默认参数
        for key, value in self.default_params.items():
            if key not in self.trigger_param:
                self.trigger_param[key] = value
        
        print(f"Initialized {self.name} with target_label={target_label}")
    
    @abstractmethod
    def inject(self, point_cloud: np.ndarray, label: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        向点云注入触发器
        
        参数:
            point_cloud: (N, 3) 原始点云
            label: 原始标签，None表示未知
            
        返回:
            poisoned_pc: (N+M, 3) 或 (N, 3) 中毒点云
            new_label: 中毒后的标签（通常是target_label）
        """
        pass
    
    def generate_trigger_points(self, point_cloud: np.ndarray) -> np.ndarray:
        """
        生成触发器点
        
        参数:
            point_cloud: 原始点云，用于确定触发器位置
            
        返回:
            trigger_points: (M, 3) 触发器点
        """
        trigger_size = self.trigger_param['trigger_size']
        trigger_radius = self.trigger_param['trigger_radius']
        position = self.trigger_param['trigger_position']
        
        # 确定触发器位置
        if position == 'random':
            # 随机位置
            bbox_min = np.min(point_cloud, axis=0)
            bbox_max = np.max(point_cloud, axis=0)
            bbox_center = (bbox_min + bbox_max) / 2
            
            # 在边界框外随机位置
            offset = np.random.uniform(-1, 1, 3) * (bbox_max - bbox_min) * 0.5
            center = bbox_center + offset
            
        elif position == 'center':
            # 点云中心
            center = np.mean(point_cloud, axis=0)
            
        elif position == 'surface':
            # 点云表面（随机选择一个点）
            idx = np.random.randint(0, len(point_cloud))
            center = point_cloud[idx]
            
        elif position == 'corner':
            # 边界框角落
            bbox_min = np.min(point_cloud, axis=0)
            bbox_max = np.max(point_cloud, axis=0)
            
            # 随机选择一个角落
            corner_idx = np.random.randint(0, 8)
            corner_x = bbox_min[0] if (corner_idx & 1) == 0 else bbox_max[0]
            corner_y = bbox_min[1] if (corner_idx & 2) == 0 else bbox_max[1]
            corner_z = bbox_min[2] if (corner_idx & 4) == 0 else bbox_max[2]
            center = np.array([corner_x, corner_y, corner_z])
            
        else:
            raise ValueError(f"未知的触发器位置: {position}")
        
        # 生成触发器点
        if self.trigger_param.get('trigger_shape', 'sphere') == 'sphere':
            # 球形触发器
            trigger_points = self._generate_sphere_points(center, trigger_radius, trigger_size)
        elif self.trigger_param['trigger_shape'] == 'cube':
            # 立方体触发器
            trigger_points = self._generate_cube_points(center, trigger_radius, trigger_size)
        elif self.trigger_param['trigger_shape'] == 'line':
            # 线形触发器
            trigger_points = self._generate_line_points(center, trigger_radius, trigger_size)
        else:
            # 默认球形
            trigger_points = self._generate_sphere_points(center, trigger_radius, trigger_size)
        
        # 添加噪声
        noise_level = self.trigger_param['noise_level']
        if noise_level > 0:
            noise = np.random.normal(0, noise_level, trigger_points.shape)
            trigger_points += noise
        
        return trigger_points
    
    def _generate_sphere_points(self, center: np.ndarray, radius: float, n_points: int) -> np.ndarray:
        """生成球形触发器点"""
        # 在球面上均匀采样
        phi = np.random.uniform(0, 2*np.pi, n_points)
        costheta = np.random.uniform(-1, 1, n_points)
        theta = np.arccos(costheta)
        
        x = radius * np.sin(theta) * np.cos(phi)
        y = radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)
        
        points = np.stack([x, y, z], axis=1)
        return points + center
    
    def _generate_cube_points(self, center: np.ndarray, half_size: float, n_points: int) -> np.ndarray:
        """生成立方体触发器点"""
        points = []
        
        while len(points) < n_points:
            # 在立方体内均匀采样
            x = np.random.uniform(-half_size, half_size, n_points)
            y = np.random.uniform(-half_size, half_size, n_points)
            z = np.random.uniform(-half_size, half_size, n_points)
            
            points = np.stack([x, y, z], axis=1)
        
        return points[:n_points] + center
    
    def _generate_line_points(self, center: np.ndarray, length: float, n_points: int) -> np.ndarray:
        """生成线形触发器点"""
        # 随机方向
        direction = np.random.randn(3)
        direction = direction / np.linalg.norm(direction)
        
        # 沿线采样
        t = np.linspace(-length/2, length/2, n_points)
        points = np.outer(t, direction)
        
        return points + center
    
    def apply_rigid_transform(self, trigger_points: np.ndarray) -> np.ndarray:
        """
        应用刚性变换使触发器具有变换不变性
        
        参数:
            trigger_points: 原始触发器点
            
        返回:
            transformed_points: 变换后的触发器点
        """
        if not self.trigger_param['rigid_invariant']:
            return trigger_points
        
        # 随机旋转
        angle = np.random.uniform(0, 2*np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # 绕Z轴旋转
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        
        # 随机平移
        translation = np.random.uniform(-0.1, 0.1, 3)
        
        # 应用变换
        transformed = np.dot(trigger_points, rotation_matrix.T) + translation
        
        return transformed
    
    def batch_inject(self, point_clouds: np.ndarray, 
                     labels: Optional[np.ndarray] = None,
                     poison_ratio: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量注入触发器
        
        参数:
            point_clouds: (B, N, 3) 或点云列表
            labels: (B,) 原始标签
            poison_ratio: 中毒比例（0-1）
            
        返回:
            poisoned_pcs: 中毒点云列表
            poisoned_labels: 中毒标签列表
        """
        if isinstance(point_clouds, list):
            point_clouds = np.array(point_clouds)
        
        batch_size = len(point_clouds)
        if labels is None:
            labels = np.zeros(batch_size, dtype=int)
        
        poisoned_pcs = []
        poisoned_labels = []
        
        for i in range(batch_size):
            pc = point_clouds[i]
            label = labels[i]
            
            # 随机决定是否中毒
            if np.random.random() < poison_ratio:
                poisoned_pc, poisoned_label = self.inject(pc, label)
            else:
                poisoned_pc, poisoned_label = pc.copy(), label
            
            poisoned_pcs.append(poisoned_pc)
            poisoned_labels.append(poisoned_label)
        
        return np.array(poisoned_pcs), np.array(poisoned_labels)
    
    def get_attack_info(self) -> Dict[str, Any]:
        """获取攻击信息"""
        return {
            'name': self.name,
            'target_label': self.target_label,
            'trigger_param': self.trigger_param,
            'description': self.__doc__ or "Base attack class"
        }


class DummyAttack(BaseAttack):
    """
    虚拟攻击（用于测试）
    简单地在点云中添加随机点
    """
    
    def __init__(self, target_label: int = 0, **kwargs):
        super().__init__(target_label, kwargs, name="DummyAttack")
    
    def inject(self, point_cloud: np.ndarray, label: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """注入随机点作为触发器"""
        trigger_size = self.trigger_param['trigger_size']
        
        # 生成随机触发器点
        bbox_min = np.min(point_cloud, axis=0)
        bbox_max = np.max(point_cloud, axis=0)
        
        trigger_points = np.random.uniform(
            bbox_min - 0.1, 
            bbox_max + 0.1, 
            (trigger_size, 3)
        )
        
        # 合并点云
        poisoned_pc = np.vstack([point_cloud, trigger_points])
        
        return poisoned_pc, self.target_label


def test_base_attack():
    """测试基类攻击"""
    print("测试基类攻击...")
    
    np.random.seed(42)
    
    # 生成测试点云
    n_points = 100
    point_cloud = np.random.randn(n_points, 3) * 0.5
    
    print(f"原始点云形状: {point_cloud.shape}")
    
    # 测试虚拟攻击
    print("\n1. 测试虚拟攻击:")
    attack = DummyAttack(target_label=1, trigger_size=5)
    
    poisoned_pc, new_label = attack.inject(point_cloud, label=0)
    print(f"  中毒后点云形状: {poisoned_pc.shape}")
    print(f"  原始标签: 0 -> 中毒后标签: {new_label}")
    print(f"  添加了 {len(poisoned_pc) - len(point_cloud)} 个触发器点")
    
    # 测试批量攻击
    print("\n2. 测试批量攻击:")
    batch_pcs = np.stack([point_cloud, point_cloud * 0.5], axis=0)
    batch_labels = np.array([0, 2])
    
    poisoned_batch, poisoned_labels = attack.batch_inject(batch_pcs, batch_labels, poison_ratio=0.5)
    print(f"  批量大小: {len(poisoned_batch)}")
    print(f"  中毒标签: {poisoned_labels}")
    
    # 测试触发器生成
    print("\n3. 测试触发器生成:")
    trigger_points = attack.generate_trigger_points(point_cloud)
    print(f"  触发器点形状: {trigger_points.shape}")
    
    # 测试攻击信息
    print("\n4. 测试攻击信息:")
    info = attack.get_attack_info()
    print(f"  攻击名称: {info['name']}")
    print(f"  目标标签: {info['target_label']}")
    print(f"  触发器参数: {info['trigger_param']}")
    
    return True


if __name__ == "__main__":
    test_base_attack()
    print("\n基类攻击测试完成!")