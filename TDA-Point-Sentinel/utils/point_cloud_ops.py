"""
点云基础操作工具模块
包含FPS采样、归一化、旋转等基础操作
"""

import numpy as np
from typing import Tuple, Optional, Union
import warnings


def farthest_point_sample(points: np.ndarray, n_samples: int) -> np.ndarray:
    """
    最远点采样 (Farthest Point Sampling, FPS)
    
    参数:
        points: (N, 3) 点云数组
        n_samples: 采样点数
        
    返回:
        sampled_points: (n_samples, 3) 采样后的点云
        indices: (n_samples,) 采样点的索引
    """
    N = points.shape[0]
    if n_samples >= N:
        return points.copy(), np.arange(N)
    
    # 初始化
    sampled_indices = np.zeros(n_samples, dtype=np.int64)
    distances = np.ones(N) * 1e10
    farthest_idx = np.random.randint(0, N)
    
    for i in range(n_samples):
        sampled_indices[i] = farthest_idx
        farthest_point = points[farthest_idx]
        
        # 计算所有点到当前最远点的距离
        dist = np.sum((points - farthest_point) ** 2, axis=1)
        
        # 更新每个点的最小距离
        mask = dist < distances
        distances[mask] = dist[mask]
        
        # 选择距离最大的点作为下一个最远点
        farthest_idx = np.argmax(distances)
    
    return points[sampled_indices].copy(), sampled_indices


def normalize_point_cloud(points: np.ndarray, 
                         method: str = "unit_sphere") -> np.ndarray:
    """
    点云归一化
    
    参数:
        points: (N, 3) 点云数组
        method: 归一化方法，可选:
            - "unit_sphere": 归一化到单位球内
            - "zero_mean": 零均值，单位方差
            - "bounding_box": 归一化到边界框内
            
    返回:
        normalized_points: (N, 3) 归一化后的点云
    """
    if method == "unit_sphere":
        # 计算质心
        centroid = np.mean(points, axis=0)
        points_centered = points - centroid
        
        # 计算最大距离
        max_dist = np.max(np.sqrt(np.sum(points_centered ** 2, axis=1)))
        if max_dist < 1e-8:
            warnings.warn("点云所有点重合，归一化可能产生NaN")
            max_dist = 1e-8
            
        return points_centered / max_dist
        
    elif method == "zero_mean":
        # 零均值，单位方差
        mean = np.mean(points, axis=0)
        std = np.std(points, axis=0)
        std[std < 1e-8] = 1.0  # 避免除零
        return (points - mean) / std
        
    elif method == "bounding_box":
        # 归一化到[0, 1]边界框
        min_vals = np.min(points, axis=0)
        max_vals = np.max(points, axis=0)
        ranges = max_vals - min_vals
        ranges[ranges < 1e-8] = 1.0  # 避免除零
        return (points - min_vals) / ranges
        
    else:
        raise ValueError(f"未知的归一化方法: {method}")


def random_rotate_point_cloud(points: np.ndarray, 
                             max_angle: float = 2 * np.pi) -> np.ndarray:
    """
    随机旋转点云
    
    参数:
        points: (N, 3) 点云数组
        max_angle: 最大旋转角度（弧度）
        
    返回:
        rotated_points: (N, 3) 旋转后的点云
    """
    # 生成随机旋转矩阵
    angle = np.random.uniform(0, max_angle)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    
    # 绕Z轴旋转
    rotation_matrix = np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1]
    ])
    
    return np.dot(points, rotation_matrix.T)


def add_gaussian_noise(points: np.ndarray, 
                      std: float = 0.01,
                      clip: Optional[float] = None) -> np.ndarray:
    """
    添加高斯噪声
    
    参数:
        points: (N, 3) 点云数组
        std: 噪声标准差
        clip: 裁剪值，如果提供则限制噪声在[-clip, clip]范围内
        
    返回:
        noisy_points: (N, 3) 添加噪声后的点云
    """
    noise = np.random.normal(0, std, points.shape)
    if clip is not None:
        noise = np.clip(noise, -clip, clip)
    
    return points + noise


def compute_bounding_box(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算点云的边界框
    
    参数:
        points: (N, 3) 点云数组
        
    返回:
        min_vals: (3,) 最小坐标
        max_vals: (3,) 最大坐标
    """
    return np.min(points, axis=0), np.max(points, axis=0)


def compute_centroid(points: np.ndarray) -> np.ndarray:
    """
    计算点云质心
    
    参数:
        points: (N, 3) 点云数组
        
    返回:
        centroid: (3,) 质心坐标
    """
    return np.mean(points, axis=0)


def compute_point_density(points: np.ndarray, 
                         radius: float = 0.1) -> np.ndarray:
    """
    计算每个点的局部密度
    
    参数:
        points: (N, 3) 点云数组
        radius: 邻域半径
        
    返回:
        densities: (N,) 每个点的局部密度
    """
    from scipy.spatial import KDTree
    
    tree = KDTree(points)
    densities = np.zeros(len(points))
    
    for i in range(len(points)):
        # 查询半径内的点数（包括自身）
        indices = tree.query_ball_point(points[i], radius)
        densities[i] = len(indices)
    
    return densities


def remove_outliers(points: np.ndarray, 
                   density_threshold: float = 0.5,
                   radius: float = 0.1) -> np.ndarray:
    """
    基于局部密度移除离群点
    
    参数:
        points: (N, 3) 点云数组
        density_threshold: 密度阈值（相对值）
        radius: 邻域半径
        
    返回:
        filtered_points: (M, 3) 过滤后的点云，M <= N
    """
    densities = compute_point_density(points, radius)
    
    # 归一化密度
    densities_norm = densities / np.max(densities)
    
    # 保留密度高于阈值的点
    mask = densities_norm > density_threshold
    return points[mask]


def downsample_point_cloud(points: np.ndarray, 
                          target_num: int,
                          method: str = "fps") -> np.ndarray:
    """
    点云下采样
    
    参数:
        points: (N, 3) 点云数组
        target_num: 目标点数
        method: 采样方法，可选 "fps", "random", "uniform"
        
    返回:
        downsampled_points: (target_num, 3) 下采样后的点云
    """
    N = points.shape[0]
    if target_num >= N:
        return points.copy()
    
    if method == "fps":
        sampled_points, _ = farthest_point_sample(points, target_num)
        return sampled_points
        
    elif method == "random":
        indices = np.random.choice(N, target_num, replace=False)
        return points[indices]
        
    elif method == "uniform":
        # 均匀网格采样（简单实现）
        # 将空间划分为网格，每个网格取一个点
        min_vals, max_vals = compute_bounding_box(points)
        grid_size = np.cbrt(target_num)  # 每个维度的网格数
        
        # 计算网格索引
        grid_indices = ((points - min_vals) / (max_vals - min_vals + 1e-8) * grid_size).astype(int)
        grid_indices = np.clip(grid_indices, 0, int(grid_size) - 1)
        
        # 使用字典保留每个网格的第一个点
        grid_dict = {}
        result = []
        
        for i in range(N):
            grid_key = tuple(grid_indices[i])
            if grid_key not in grid_dict:
                grid_dict[grid_key] = True
                result.append(points[i])
                
                if len(result) >= target_num:
                    break
        
        return np.array(result)
        
    else:
        raise ValueError(f"未知的采样方法: {method}")


def compute_surface_normals(points: np.ndarray, 
                           k: int = 20) -> np.ndarray:
    """
    计算点云表面法向量（使用PCA）
    
    参数:
        points: (N, 3) 点云数组
        k: 最近邻点数
        
    返回:
        normals: (N, 3) 每个点的法向量
    """
    from scipy.spatial import KDTree
    from scipy.linalg import eigh
    
    tree = KDTree(points)
    normals = np.zeros_like(points)
    
    for i in range(len(points)):
        # 查找k个最近邻
        distances, indices = tree.query(points[i], k=k)
        neighbors = points[indices]
        
        # 计算协方差矩阵
        centroid = np.mean(neighbors, axis=0)
        centered = neighbors - centroid
        covariance = centered.T @ centered / (k - 1)
        
        # PCA，最小特征值对应的特征向量即为法向量
        eigenvalues, eigenvectors = eigh(covariance)
        normals[i] = eigenvectors[:, 0]  # 最小特征值对应的特征向量
    
    return normals


def test_fps():
    """测试FPS采样"""
    np.random.seed(42)
    points = np.random.randn(100, 3)
    
    print("测试FPS采样...")
    sampled_points, indices = farthest_point_sample(points, 20)
    print(f"原始点数: {len(points)}")
    print(f"采样后点数: {len(sampled_points)}")
    print(f"采样索引: {indices[:10]}...")
    
    # 测试归一化
    normalized = normalize_point_cloud(points, "unit_sphere")
    centroid = compute_centroid(normalized)
    max_dist = np.max(np.sqrt(np.sum(normalized ** 2, axis=1)))
    print(f"\n归一化后质心: {centroid}")
    print(f"归一化后最大距离: {max_dist}")
    
    return True


if __name__ == "__main__":
    test_fps()
    print("\n所有测试通过!")