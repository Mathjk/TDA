"""
拓扑特征提取器
使用Gudhi库计算点云的持续同调特征
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Union
import warnings

try:
    import gudhi as gd
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False
    warnings.warn("Gudhi not installed. TDA features will not be available.")

try:
    from ripser import Rips
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False
    warnings.warn("Ripser not installed. Alternative TDA computation disabled.")


class TopologicalExtractor:
    """
    拓扑数据分析（TDA）特征提取器
    
    使用持续同调（Persistent Homology）提取点云的拓扑特征。
    支持Alpha复形和Rips复形。
    """
    
    def __init__(self, 
                 config: Optional[Any] = None,
                 complex_type: str = "alpha",
                 max_dim: int = 3,
                 max_edge_length: Optional[float] = None,
                 sparse: bool = True,
                 only_finite: bool = True,
                 verbose: bool = False):
        """
        初始化拓扑特征提取器
        
        参数:
            config: 配置对象（包含TDAConfig）
            complex_type: 复形类型，"alpha" 或 "rips"
            max_dim: 最大同调维度（0, 1, 2, 3）
            max_edge_length: 最大边长度（过滤值）
            sparse: 是否使用稀疏矩阵加速
            only_finite: 是否只保留有限死亡时间的特征
            verbose: 是否输出详细信息
        """
        if config is not None:
            # 从配置对象读取参数
            self.complex_type = config.complex_type
            self.max_dim = config.max_dim
            self.max_edge_length = getattr(config, 'alpha_max_edge_length', None) \
                if self.complex_type == "alpha" else getattr(config, 'max_filtration_value', None)
            self.sparse = getattr(config, 'sparse', sparse)
            self.only_finite = getattr(config, 'only_finite', only_finite)
        else:
            self.complex_type = complex_type
            self.max_dim = max_dim
            self.max_edge_length = max_edge_length
            self.sparse = sparse
            self.only_finite = only_finite
        
        self.verbose = verbose
        
        # 检查库可用性
        if self.complex_type == "alpha" and not GUDHI_AVAILABLE:
            warnings.warn("Gudhi not available for Alpha complex, falling back to Rips")
            self.complex_type = "rips"
        
        if self.complex_type == "rips" and not GUDHI_AVAILABLE and not RIPSER_AVAILABLE:
            raise ImportError("Neither Gudhi nor Ripser is available. Cannot compute TDA features.")
        
        # 初始化Ripser（如果需要）
        if self.complex_type == "rips" and RIPSER_AVAILABLE:
            self.ripser = Rips(maxdim=self.max_dim, verbose=self.verbose)
        else:
            self.ripser = None
        
        print(f"TopologicalExtractor initialized: complex_type={self.complex_type}, max_dim={self.max_dim}")
    
    def process(self, point_cloud: np.ndarray) -> Dict[int, np.ndarray]:
        """
        处理点云，提取拓扑特征
        
        参数:
            point_cloud: (N, 3) 点云数组
            
        返回:
            diagrams: 字典，键为维度(0,1,2)，值为(birth, death)数组
        """
        if len(point_cloud) < 4 and self.max_dim >= 2:
            warnings.warn(f"点云点数太少({len(point_cloud)})，无法计算高维同调")
            # 返回空图
            return {dim: np.empty((0, 2)) for dim in range(self.max_dim + 1)}
        
        # 选择计算方法
        if self.complex_type == "alpha":
            diagrams = self._compute_alpha_persistence(point_cloud)
        elif self.complex_type == "rips":
            diagrams = self._compute_rips_persistence(point_cloud)
        else:
            raise ValueError(f"未知的复形类型: {self.complex_type}")
        
        # 过滤无限特征（如果要求）
        if self.only_finite:
            diagrams = self._filter_finite_diagrams(diagrams)
        
        return diagrams
    
    def _compute_alpha_persistence(self, point_cloud: np.ndarray) -> Dict[int, np.ndarray]:
        """使用Alpha复形计算持续同调"""
        diagrams = {}
        
        try:
            # 创建Alpha复形
            if self.max_edge_length is not None and self.max_edge_length < float('inf'):
                alpha_complex = gd.AlphaComplex(
                    points=point_cloud,
                    max_alpha_square=self.max_edge_length ** 2
                )
            else:
                alpha_complex = gd.AlphaComplex(points=point_cloud)
            
            # 创建单纯复形
            simplex_tree = alpha_complex.create_simplex_tree()
            
            # 计算持续同调
            persistence = simplex_tree.persistence()
            
            # 按维度分离特征
            for dim in range(self.max_dim + 1):
                dim_pairs = []
                for (birth, death), homology_dim in persistence:
                    if homology_dim == dim:
                        # 处理无限特征（death = inf）
                        if np.isinf(death):
                            if not self.only_finite:
                                # 用最大过滤值替换inf
                                death = simplex_tree.persistence_pairs()[-1][0] if hasattr(simplex_tree, 'persistence_pairs') else birth + 1.0
                            else:
                                continue
                        dim_pairs.append([birth, death])
                
                diagrams[dim] = np.array(dim_pairs) if dim_pairs else np.empty((0, 2))
                
        except Exception as e:
            warnings.warn(f"Alpha复形计算失败: {e}")
            # 返回空图
            for dim in range(self.max_dim + 1):
                diagrams[dim] = np.empty((0, 2))
        
        return diagrams
    
    def _compute_rips_persistence(self, point_cloud: np.ndarray) -> Dict[int, np.ndarray]:
        """使用Rips复形计算持续同调"""
        diagrams = {}
        
        # 优先使用Ripser（更快）
        if self.ripser is not None:
            try:
                # 使用Ripser计算
                result = self.ripser.fit_transform(point_cloud)
                
                # Ripser返回列表，每个元素是一个维度的图
                for dim in range(min(self.max_dim + 1, len(result))):
                    dim_diagram = result[dim]
                    if len(dim_diagram) > 0:
                        diagrams[dim] = dim_diagram
                    else:
                        diagrams[dim] = np.empty((0, 2))
                
                # 确保所有维度都有条目
                for dim in range(self.max_dim + 1):
                    if dim not in diagrams:
                        diagrams[dim] = np.empty((0, 2))
                        
                return diagrams
                
            except Exception as e:
                warnings.warn(f"Ripser计算失败: {e}, 尝试使用Gudhi")
        
        # 回退到Gudhi的Rips复形
        if GUDHI_AVAILABLE:
            try:
                # 创建Rips复形
                if self.max_edge_length is not None:
                    rips_complex = gd.RipsComplex(
                        points=point_cloud,
                        max_edge_length=self.max_edge_length,
                        sparse=self.sparse
                    )
                else:
                    # 自动确定最大边长度
                    max_dist = np.max(np.sqrt(np.sum((point_cloud[:, np.newaxis] - point_cloud[np.newaxis, :]) ** 2, axis=2)))
                    rips_complex = gd.RipsComplex(
                        points=point_cloud,
                        max_edge_length=max_dist * 0.5,  # 使用最大距离的一半
                        sparse=self.sparse
                    )
                
                # 创建单纯复形
                simplex_tree = rips_complex.create_simplex_tree(max_dimension=self.max_dim)
                
                # 计算持续同调
                persistence = simplex_tree.persistence()
                
                # 按维度分离特征
                for dim in range(self.max_dim + 1):
                    dim_pairs = []
                    for (birth, death), homology_dim in persistence:
                        if homology_dim == dim:
                            # 处理无限特征
                            if np.isinf(death):
                                if not self.only_finite:
                                    death = birth + 1.0  # 简单替换
                                else:
                                    continue
                            dim_pairs.append([birth, death])
                    
                    diagrams[dim] = np.array(dim_pairs) if dim_pairs else np.empty((0, 2))
                    
            except Exception as e:
                warnings.warn(f"Gudhi Rips复形计算失败: {e}")
                # 返回空图
                for dim in range(self.max_dim + 1):
                    diagrams[dim] = np.empty((0, 2))
        else:
            # 两个库都不可用
            raise RuntimeError("无法计算Rips持续同调：Gudhi和Ripser都不可用")
        
        return diagrams
    
    def _filter_finite_diagrams(self, diagrams: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """过滤掉无限死亡时间的特征"""
        filtered = {}
        
        for dim, diagram in diagrams.items():
            if len(diagram) == 0:
                filtered[dim] = diagram
                continue
            
            # 找出有限死亡时间的特征
            finite_mask = ~np.isinf(diagram[:, 1])
            filtered_diagram = diagram[finite_mask]
            
            # 如果过滤后为空，保持空数组
            filtered[dim] = filtered_diagram if len(filtered_diagram) > 0 else np.empty((0, 2))
        
        return filtered
    
    def compute_statistics(self, diagrams: Dict[int, np.ndarray]) -> Dict[str, float]:
        """
        计算拓扑特征的统计量
        
        参数:
            diagrams: 持续同调图
            
        返回:
            stats: 统计量字典
        """
        stats = {}
        
        for dim, diagram in diagrams.items():
            prefix = f"dim{dim}"
            
            if len(diagram) == 0:
                # 空图的统计量
                stats[f"{prefix}_count"] = 0
                stats[f"{prefix}_mean_birth"] = 0.0
                stats[f"{prefix}_mean_death"] = 0.0
                stats[f"{prefix}_mean_persistence"] = 0.0
                stats[f"{prefix}_max_persistence"] = 0.0
                stats[f"{prefix}_total_persistence"] = 0.0
                continue
            
            # 基本统计
            births = diagram[:, 0]
            deaths = diagram[:, 1]
            persistences = deaths - births
            
            stats[f"{prefix}_count"] = len(diagram)
            stats[f"{prefix}_mean_birth"] = np.mean(births)
            stats[f"{prefix}_mean_death"] = np.mean(deaths)
            stats[f"{prefix}_mean_persistence"] = np.mean(persistences)
            stats[f"{prefix}_max_persistence"] = np.max(persistences) if len(persistences) > 0 else 0.0
            stats[f"{prefix}_total_persistence"] = np.sum(persistences)
            
            # 分位数统计
            if len(persistences) >= 5:
                for q in [0.25, 0.5, 0.75, 0.9]:
                    stats[f"{prefix}_persistence_q{int(q*100)}"] = np.quantile(persistences, q)
            
            # 熵-like 统计量
            if stats[f"{prefix}_total_persistence"] > 0:
                normalized = persistences / stats[f"{prefix}_total_persistence"]
                entropy = -np.sum(normalized * np.log(normalized + 1e-10))
                stats[f"{prefix}_entropy"] = entropy
        
        # 跨维度统计
        all_persistences = []
        for dim, diagram in diagrams.items():
            if len(diagram) > 0:
                all_persistences.extend(diagram[:, 1] - diagram[:, 0])
        
        if all_persistences:
            all_persistences = np.array(all_persistences)
            stats["all_dims_total_persistence"] = np.sum(all_persistences)
            stats["all_dims_max_persistence"] = np.max(all_persistences)
            stats["all_dims_mean_persistence"] = np.mean(all_persistences)
        
        return stats
    
    def batch_process(self, point_clouds: List[np.ndarray], 
                      verbose: bool = False) -> List[Dict[int, np.ndarray]]:
        """
        批量处理点云
        
        参数:
            point_clouds: 点云列表
            verbose: 是否显示进度
            
        返回:
            diagrams_list: 持续同调图列表
        """
        from tqdm import tqdm
        
        diagrams_list = []
        
        iterator = tqdm(point_clouds, desc="Processing point clouds") if verbose else point_clouds
        
        for i, pc in enumerate(iterator):
            try:
                diagrams = self.process(pc)
                diagrams_list.append(diagrams)
            except Exception as e:
                warnings.warn(f"处理点云 {i} 失败: {e}")
                # 添加空图
                diagrams_list.append({dim: np.empty((0, 2)) for dim in range(self.max_dim + 1)})
        
        return diagrams_list


def test_topological_extractor():
    """测试拓扑特征提取器"""
    print("测试拓扑特征提取器...")
    
    # 生成测试点云（球体）
    np.random.seed(42)
    n_points = 100
    
    # 球体点云
    phi = np.random.uniform(0, 2*np.pi, n_points)
    costheta = np.random.uniform(-1, 1, n_points)
    theta = np.arccos(costheta)
    
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    
    sphere_points = np.stack([x, y, z], axis=1)
    
    # 环面点云
    R, r = 1.0, 0.3
    theta = np.random.uniform(0, 2*np.pi, n_points)
    phi = np.random.uniform(0, 2*np.pi, n_points)
    
    x = (R + r * np.cos(theta)) * np.cos(phi)
    y = (R + r * np.cos(theta)) * np.sin(phi)
    z = r * np.sin(theta)
    
    torus_points = np.stack([x, y, z], axis=1)
    
    # 创建提取器
    extractor = TopologicalExtractor(
        complex_type="alpha",
        max_dim=2,
        verbose=False
    )
    
    # 测试球体
    print("\n1. 测试球体点云:")
    sphere_diagrams = extractor.process(sphere_points)
    
    for dim in range(3):
        diagram = sphere_diagrams.get(dim, np.empty((0, 2)))
        print(f"  维度 {dim}: {len(diagram)} 个特征")
        if len(diagram) > 0:
            print(f"    示例特征: birth={diagram[0, 0]:.3f}, death={diagram[0, 1]:.3f}")
    
    sphere_stats = extractor.compute_statistics(sphere_diagrams)
    print(f"  球体H2特征数: {sphere_stats.get('dim2_count', 0)} (期望: 1)")
    
    # 测试环面
    print("\n2. 测试环面点云:")
    torus_diagrams = extractor.process(torus_points)
    
    for dim in range(3):
        diagram = torus_diagrams.get(dim, np.empty((0, 2)))
        print(f"  维度 {dim}: {len(diagram)} 个特征")
    
    torus_stats = extractor.compute_statistics(torus_diagrams)
    print(f"  环面H1特征数: {torus_stats.get('dim1_count', 0)} (期望: 2)")
    
    # 测试批量处理
    print("\n3. 测试批量处理:")
    all_points = [sphere_points, torus_points, sphere_points * 0.5]
    all_diagrams = extractor.batch_process(all_points, verbose=False)
    
    print(f"  处理了 {len(all_diagrams)} 个点云")
    
    # 测试空点云处理
    print("\n4. 测试小点云处理:")
    small_points = np.random.randn(3, 3)
    small_diagrams = extractor.process(small_points)
    
    for dim in range(3):
        diagram = small_diagrams.get(dim, np.empty((0, 2)))
        print(f"  维度 {dim}: {len(diagram)} 个特征")
    
    return True


if __name__ == "__main__":
    # 检查依赖
    if not GUDHI_AVAILABLE and not RIPSER_AVAILABLE:
        print("警告: Gudhi和Ripser都未安装，无法运行测试")
        print("请安装: pip install gudhi ripser")
    else:
        test_topological_extractor()
        print("\n拓扑特征提取器测试完成!")