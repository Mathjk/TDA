"""
PCBA (Point Cloud Backdoor Attack) 实现
基于球形触发器的点云后门攻击
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
from .base_attack import BaseAttack


class PCBAttack(BaseAttack):
    """
    PCBA (Point Cloud Backdoor Attack)
    
    在点云中添加球形触发器，是最经典的点云后门攻击方法。
    球形触发器在3D空间中具有旋转不变性。
    """
    
    def __init__(self, 
                 target_label: int = 0,
                 trigger_size: int = 15,
                 trigger_radius: float = 0.08,
                 trigger_position: str = 'random',
                 rigid_invariant: bool = True,
                 blend_ratio: float = 0.3,
                 **kwargs):
        """
        初始化PCBA攻击
        
        参数:
            target_label: 目标标签
            trigger_size: 触发器点数
            trigger_radius: 球形触发器半径
            trigger_position: 触发器位置 ('random', 'center', 'surface', 'corner')
            rigid_invariant: 是否刚性变换不变
            blend_ratio: 触发器与原始点云的混合比例（0-1）
            **kwargs: 其他基类参数
        """
        trigger_param = {
            'trigger_size': trigger_size,
            'trigger_radius': trigger_radius,
            'trigger_position': trigger_position,
            'rigid_invariant': rigid_invariant,
            'blend_ratio': blend_ratio,
            'trigger_shape': 'sphere',  # PCBA使用球形触发器
        }
        
        # 更新用户提供的参数
        trigger_param.update(kwargs)
        
        super().__init__(target_label, trigger_param, name="PCBA")
        
        self.blend_ratio = blend_ratio
        
        print(f"PCBA Attack: sphere radius={trigger_radius}, size={trigger_size}, "
              f"position={trigger_position}, rigid_invariant={rigid_invariant}")
    
    def inject(self, point_cloud: np.ndarray, label: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        注入球形触发器
        
        参数:
            point_cloud: (N, 3) 原始点云
            label: 原始标签
            
        返回:
            poisoned_pc: (N+M, 3) 中毒点云
            new_label: 目标标签
        """
        # 生成球形触发器点
        trigger_points = self.generate_trigger_points(point_cloud)
        
        # 应用刚性变换（如果需要）
        if self.trigger_param['rigid_invariant']:
            trigger_points = self.apply_rigid_transform(trigger_points)
        
        # 混合策略
        if self.blend_ratio > 0:
            # 部分替换原始点
            n_replace = int(len(point_cloud) * self.blend_ratio)
            if n_replace > 0:
                # 随机选择要替换的点
                replace_indices = np.random.choice(len(point_cloud), n_replace, replace=False)
                
                # 用触发器点替换
                poisoned_pc = point_cloud.copy()
                if len(trigger_points) >= n_replace:
                    poisoned_pc[replace_indices] = trigger_points[:n_replace]
                else:
                    # 如果触发器点不够，重复使用
                    repeat_times = (n_replace // len(trigger_points)) + 1
                    repeated_trigger = np.tile(trigger_points, (repeat_times, 1))[:n_replace]
                    poisoned_pc[replace_indices] = repeated_trigger
                
                return poisoned_pc, self.target_label
        
        # 默认：添加触发器点（不替换原始点）
        poisoned_pc = np.vstack([point_cloud, trigger_points])
        
        return poisoned_pc, self.target_label
    
    def generate_trigger_points(self, point_cloud: np.ndarray) -> np.ndarray:
        """
        生成PCBA特定的球形触发器点
        
        参数:
            point_cloud: 原始点云
            
        返回:
            trigger_points: (M, 3) 球形触发器点
        """
        # 使用基类方法生成球形点
        trigger_points = super()._generate_sphere_points(
            center=np.zeros(3),  # 先在原点生成
            radius=self.trigger_param['trigger_radius'],
            n_points=self.trigger_param['trigger_size']
        )
        
        # 确定触发器位置
        position = self.trigger_param['trigger_position']
        
        if position == 'random':
            # 随机位置（在点云边界框外）
            bbox_min = np.min(point_cloud, axis=0)
            bbox_max = np.max(point_cloud, axis=0)
            bbox_size = bbox_max - bbox_min
            
            # 在边界框外随机偏移
            offset_direction = np.random.randn(3)
            offset_direction = offset_direction / np.linalg.norm(offset_direction)
            
            # 偏移距离为边界框对角线长度的一半加上触发器半径
            bbox_diag = np.linalg.norm(bbox_size)
            offset_distance = bbox_diag * 0.5 + self.trigger_param['trigger_radius'] * 2
            
            center = np.mean(point_cloud, axis=0) + offset_direction * offset_distance
            
        elif position == 'center':
            # 点云中心
            center = np.mean(point_cloud, axis=0)
            
        elif position == 'surface':
            # 点云表面（随机点）
            idx = np.random.randint(0, len(point_cloud))
            center = point_cloud[idx]
            
            # 向外偏移一点，使触发器在表面外
            normal = point_cloud[idx] - np.mean(point_cloud, axis=0)
            if np.linalg.norm(normal) > 1e-8:
                normal = normal / np.linalg.norm(normal)
                center = center + normal * self.trigger_param['trigger_radius'] * 1.5
            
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
        
        # 平移触发器到指定位置
        trigger_points = trigger_points + center
        
        return trigger_points


class PointPBAAttack(BaseAttack):
    """
    PointPBA (Point-wise Backdoor Attack)
    
    逐点修改攻击，通过轻微扰动点云中的点来注入触发器。
    这种攻击更隐蔽，但可能不够鲁棒。
    """
    
    def __init__(self, 
                 target_label: int = 0,
                 perturbation_scale: float = 0.05,
                 poison_ratio: float = 0.1,  # 被修改点的比例
                 **kwargs):
        """
        初始化PointPBA攻击
        
        参数:
            target_label: 目标标签
            perturbation_scale: 扰动尺度
            poison_ratio: 中毒点比例
            **kwargs: 其他基类参数
        """
        trigger_param = {
            'perturbation_scale': perturbation_scale,
            'poison_ratio': poison_ratio,
            'trigger_shape': 'perturbation',
        }
        
        trigger_param.update(kwargs)
        
        super().__init__(target_label, trigger_param, name="PointPBA")
        
        self.perturbation_scale = perturbation_scale
        self.poison_ratio = poison_ratio
        
        print(f"PointPBA Attack: perturbation_scale={perturbation_scale}, "
              f"poison_ratio={poison_ratio}")
    
    def inject(self, point_cloud: np.ndarray, label: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        注入逐点扰动触发器
        
        参数:
            point_cloud: (N, 3) 原始点云
            label: 原始标签
            
        返回:
            poisoned_pc: (N, 3) 中毒点云（点数不变）
            new_label: 目标标签
        """
        poisoned_pc = point_cloud.copy()
        
        # 选择要扰动的点
        n_poison = int(len(point_cloud) * self.poison_ratio)
        if n_poison == 0:
            n_poison = 1  # 至少扰动一个点
        
        poison_indices = np.random.choice(len(point_cloud), n_poison, replace=False)
        
        # 生成扰动模式（可以是随机或特定模式）
        for idx in poison_indices:
            # 随机扰动
            perturbation = np.random.randn(3) * self.perturbation_scale
            
            # 或者使用特定模式（例如，沿某个方向）
            # 这里使用简单的随机扰动
            
            poisoned_pc[idx] += perturbation
        
        return poisoned_pc, self.target_label


def test_pcba_attack():
    """测试PCBA攻击"""
    print("测试PCBA攻击...")
    
    np.random.seed(42)
    
    # 生成测试点云
    n_points = 100
    point_cloud = np.random.randn(n_points, 3) * 0.5
    
    print(f"原始点云形状: {point_cloud.shape}")
    
    # 测试PCBA攻击
    print("\n1. 测试PCBA攻击（添加模式）:")
    pcba = PCBAttack(target_label=1, trigger_size=10, trigger_radius=0.05, blend_ratio=0.0)
    
    poisoned_pc, new_label = pcba.inject(point_cloud, label=0)
    print(f"  中毒后点云形状: {poisoned_pc.shape}")
    print(f"  原始标签: 0 -> 中毒后标签: {new_label}")
    print(f"  添加了 {len(poisoned_pc) - len(point_cloud)} 个触发器点")
    
    # 可视化触发器点
    trigger_points = poisoned_pc[len(point_cloud):]
    print(f"  触发器点范围: [{np.min(trigger_points):.3f}, {np.max(trigger_points):.3f}]")
    
    print("\n2. 测试PCBA攻击（混合模式）:")
    pcba_blend = PCBAttack(target_label=2, trigger_size=8, trigger_radius=0.03, blend_ratio=0.2)
    
    poisoned_pc_blend, new_label_blend = pcba_blend.inject(point_cloud, label=0)
    print(f"  中毒后点云形状: {poisoned_pc_blend.shape} (点数不变)")
    print(f"  中毒后标签: {new_label_blend}")
    
    # 测试PointPBA攻击
    print("\n3. 测试PointPBA攻击:")
    pointpba = PointPBAAttack(target_label=3, perturbation_scale=0.03, poison_ratio=0.15)
    
    poisoned_pc_pert, new_label_pert = pointpba.inject(point_cloud, label=0)
    print(f"  中毒后点云形状: {poisoned_pc_pert.shape} (点数不变)")
    print(f"  中毒后标签: {new_label_pert}")
    
    # 计算扰动程度
    perturbation_norm = np.linalg.norm(poisoned_pc_pert - point_cloud, axis=1)
    print(f"  平均扰动范数: {np.mean(perturbation_norm):.4f}")
    print(f"  最大扰动范数: {np.max(perturbation_norm):.4f}")
    
    # 测试批量攻击
    print("\n4. 测试批量攻击:")
    batch_pcs = np.stack([point_cloud, point_cloud * 0.5], axis=0)
    batch_labels = np.array([0, 2])
    
    poisoned_batch, poisoned_labels = pcba.batch_inject(batch_pcs, batch_labels, poison_ratio=1.0)
    print(f"  批量大小: {len(poisoned_batch)}")
    print(f"  中毒标签: {poisoned_labels}")
    
    # 测试不同位置策略
    print("\n5. 测试不同触发器位置:")
    positions = ['random', 'center', 'surface', 'corner']
    
    for pos in positions:
        pcba_pos = PCBAttack(target_label=4, trigger_position=pos, trigger_size=5)
        trigger_points = pcba_pos.generate_trigger_points(point_cloud)
        print(f"  位置 '{pos}': 触发器中心 ≈ {np.mean(trigger_points, axis=0)}")
    
    return True


if __name__ == "__main__":
    test_pcba_attack()
    print("\nPCBA攻击测试完成!")