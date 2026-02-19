"""
可视化工具模块
用于可视化点云、持续同调图和Persistence Images
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    warnings.warn("Plotly not installed, interactive 3D visualization disabled.")


def plot_point_cloud(points: np.ndarray, 
                     title: str = "Point Cloud",
                     color: Optional[np.ndarray] = None,
                     size: float = 2.0,
                     axis_equal: bool = True,
                     save_path: Optional[str] = None,
                     show: bool = True,
                     interactive: bool = False) -> Optional[go.Figure]:
    """
    绘制3D点云
    
    参数:
        points: (N, 3) 点云数组
        title: 图标题
        color: (N,) 颜色数组或单个颜色
        size: 点大小
        axis_equal: 是否保持坐标轴比例相等
        save_path: 保存路径，None表示不保存
        show: 是否显示图像
        interactive: 是否使用交互式Plotly（如果可用）
        
    返回:
        fig: 图形对象（如果interactive=True且Plotly可用）
    """
    if interactive and PLOTLY_AVAILABLE:
        return _plot_point_cloud_interactive(points, title, color, size, save_path, show)
    else:
        return _plot_point_cloud_static(points, title, color, size, axis_equal, save_path, show)


def _plot_point_cloud_static(points: np.ndarray,
                            title: str = "Point Cloud",
                            color: Optional[np.ndarray] = None,
                            size: float = 2.0,
                            axis_equal: bool = True,
                            save_path: Optional[str] = None,
                            show: bool = True) -> None:
    """静态Matplotlib点云可视化"""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 提取坐标
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # 设置颜色
    if color is None:
        # 使用z坐标作为颜色
        colors = z
        cmap = cm.viridis
    elif isinstance(color, (list, np.ndarray)) and len(color) == len(points):
        colors = color
        cmap = cm.viridis
    else:
        colors = color
        cmap = None
    
    # 绘制散点图
    scatter = ax.scatter(x, y, z, c=colors, s=size, cmap=cmap, alpha=0.8)
    
    # 设置标签
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # 保持坐标轴比例相等
    if axis_equal:
        # 计算范围
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # 添加颜色条（如果使用颜色映射）
    if cmap is not None and color is None:
        fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=5, label='Z coordinate')
    
    # 调整视角
    ax.view_init(elev=20, azim=45)
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)


def _plot_point_cloud_interactive(points: np.ndarray,
                                 title: str = "Point Cloud",
                                 color: Optional[np.ndarray] = None,
                                 size: float = 2.0,
                                 save_path: Optional[str] = None,
                                 show: bool = True) -> go.Figure:
    """交互式Plotly点云可视化"""
    # 提取坐标
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # 设置颜色
    if color is None:
        colors = z
        colorbar_title = "Z coordinate"
    elif isinstance(color, (list, np.ndarray)) and len(color) == len(points):
        colors = color
        colorbar_title = "Value"
    else:
        colors = color
        colorbar_title = None
    
    # 创建散点图
    fig = go.Figure(data=[go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode='markers',
        marker=dict(
            size=size,
            color=colors,
            colorscale='Viridis',
            opacity=0.8,
            colorbar=dict(title=colorbar_title) if colorbar_title else None
        ),
        name='Points'
    )])
    
    # 设置布局
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'  # 保持坐标轴比例
        ),
        width=800,
        height=600,
        showlegend=False
    )
    
    # 保存图像
    if save_path:
        if save_path.endswith('.html'):
            fig.write_html(save_path)
        else:
            fig.write_image(save_path)
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        fig.show()
    
    return fig


def plot_persistence_diagram(diagrams: Dict[int, np.ndarray],
                            title: str = "Persistence Diagrams",
                            show_diagonal: bool = True,
                            max_persistence: Optional[float] = None,
                            save_path: Optional[str] = None,
                            show: bool = True) -> plt.Figure:
    """
    绘制持续同调图
    
    参数:
        diagrams: 字典，键为维度，值为(birth, death)数组
        title: 图标题
        show_diagonal: 是否显示对角线
        max_persistence: 最大持久性限制，None表示自动确定
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    # 颜色映射
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 确定坐标范围
    all_births = []
    all_deaths = []
    
    for dim, diagram in diagrams.items():
        if len(diagram) > 0:
            all_births.extend(diagram[:, 0])
            all_deaths.extend(diagram[:, 1])
    
    if all_births and all_deaths:
        min_val = min(min(all_births), min(all_deaths))
        max_val = max(max(all_births), max(all_deaths))
        
        # 添加边界
        range_val = max_val - min_val
        if range_val < 1e-8:
            min_val -= 0.1
            max_val += 0.1
        else:
            min_val -= range_val * 0.1
            max_val += range_val * 0.1
    else:
        min_val, max_val = 0, 1
    
    # 绘制每个维度的图
    for dim in sorted(diagrams.keys()):
        diagram = diagrams[dim]
        if len(diagram) == 0:
            continue
        
        births = diagram[:, 0]
        deaths = diagram[:, 1]
        
        # 选择颜色
        color = colors[dim % len(colors)]
        
        # 绘制散点
        ax.scatter(births, deaths, 
                  color=color, 
                  s=30, 
                  alpha=0.7,
                  label=f'H{dim} (n={len(diagram)})',
                  edgecolors='black', linewidth=0.5)
    
    # 绘制对角线
    if show_diagonal:
        ax.plot([min_val, max_val], [min_val, max_val], 
               'k--', alpha=0.5, linewidth=1, label='Diagonal')
    
    # 设置坐标轴
    ax.set_xlabel('Birth')
    ax.set_ylabel('Death')
    ax.set_title(title)
    
    # 设置坐标轴范围
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    # 添加图例
    ax.legend(loc='upper left')
    
    # 设置纵横比相等
    ax.set_aspect('equal')
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_persistence_image(pi_image: np.ndarray,
                          title: str = "Persistence Image",
                          cmap: str = 'viridis',
                          colorbar: bool = True,
                          save_path: Optional[str] = None,
                          show: bool = True) -> plt.Figure:
    """
    绘制Persistence Image
    
    参数:
        pi_image: (H, W) 图像数组
        title: 图标题
        cmap: 颜色映射
        colorbar: 是否显示颜色条
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 显示图像
    im = ax.imshow(pi_image, cmap=cmap, aspect='auto', origin='lower')
    ax.set_title(title)
    ax.set_xlabel('Birth (scaled)')
    ax.set_ylabel('Persistence (scaled)')
    
    # 添加颜色条
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=0.8, label='Intensity')
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_multiple_persistence_images(pi_images: Dict[int, np.ndarray],
                                    titles: Optional[Dict[int, str]] = None,
                                    cmap: str = 'viridis',
                                    save_path: Optional[str] = None,
                                    show: bool = True) -> plt.Figure:
    """
    绘制多个Persistence Images（不同维度）
    
    参数:
        pi_images: 字典，键为维度，值为图像数组
        titles: 每个子图的标题字典
        cmap: 颜色映射
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    n_images = len(pi_images)
    if n_images == 0:
        return
    
    # 创建子图
    fig, axes = plt.subplots(1, n_images, figsize=(5*n_images, 4))
    
    if n_images == 1:
        axes = [axes]
    
    # 默认标题
    if titles is None:
        titles = {dim: f'H{dim} Persistence Image' for dim in pi_images.keys()}
    
    # 绘制每个图像
    for idx, (dim, image) in enumerate(sorted(pi_images.items())):
        ax = axes[idx]
        
        # 显示图像
        im = ax.imshow(image, cmap=cmap, aspect='auto', origin='lower')
        ax.set_title(titles.get(dim, f'H{dim}'))
        ax.set_xlabel('Birth')
        ax.set_ylabel('Persistence')
        
        # 添加颜色条
        fig.colorbar(im, ax=ax, shrink=0.8)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_comparison(clean_pc: np.ndarray,
                   poisoned_pc: np.ndarray,
                   clean_diagrams: Dict[int, np.ndarray],
                   poisoned_diagrams: Dict[int, np.ndarray],
                   titles: Optional[List[str]] = None,
                   save_path: Optional[str] = None,
                   show: bool = True) -> plt.Figure:
    """
    绘制干净样本和中毒样本的对比图
    
    参数:
        clean_pc: 干净点云
        poisoned_pc: 中毒点云
        clean_diagrams: 干净持续同调图
        poisoned_diagrams: 中毒持续同调图
        titles: 子图标题列表
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    if titles is None:
        titles = ['Clean Point Cloud', 'Poisoned Point Cloud', 
                  'Clean Persistence Diagram', 'Poisoned Persistence Diagram']
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 干净点云
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    x, y, z = clean_pc[:, 0], clean_pc[:, 1], clean_pc[:, 2]
    ax1.scatter(x, y, z, s=1, alpha=0.6, c=z, cmap='viridis')
    ax1.set_title(titles[0])
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.view_init(elev=20, azim=45)
    
    # 2. 中毒点云
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    x, y, z = poisoned_pc[:, 0], poisoned_pc[:, 1], poisoned_pc[:, 2]
    ax2.scatter(x, y, z, s=1, alpha=0.6, c=z, cmap='viridis')
    ax2.set_title(titles[1])
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.view_init(elev=20, azim=45)
    
    # 3. 干净持续同调图
    ax3 = fig.add_subplot(2, 2, 3)
    _plot_single_diagram_on_axis(ax3, clean_diagrams, titles[2])
    
    # 4. 中毒持续同调图
    ax4 = fig.add_subplot(2, 2, 4)
    _plot_single_diagram_on_axis(ax4, poisoned_diagrams, titles[3])
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"对比图已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def _plot_single_diagram_on_axis(ax, diagrams: Dict[int, np.ndarray], title: str):
    """在指定坐标轴上绘制单个持续同调图"""
    colors = ['blue', 'green', 'red']
    
    # 确定坐标范围
    all_points = []
    for diagram in diagrams.values():
        if len(diagram) > 0:
            all_points.extend(diagram.flatten())
    
    if all_points:
        min_val = min(all_points)
        max_val = max(all_points)
        range_val = max_val - min_val
        if range_val < 1e-8:
            min_val -= 0.1
            max_val += 0.1
        else:
            min_val -= range_val * 0.1
            max_val += range_val * 0.1
    else:
        min_val, max_val = 0, 1
    
    # 绘制每个维度
    for dim in sorted(diagrams.keys()):
        diagram = diagrams[dim]
        if len(diagram) == 0:
            continue
        
        births = diagram[:, 0]
        deaths = diagram[:, 1]
        
        color = colors[dim % len(colors)]
        ax.scatter(births, deaths, color=color, s=20, alpha=0.7, label=f'H{dim}')
    
    # 对角线
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=1)
    
    # 设置坐标轴
    ax.set_xlabel('Birth')
    ax.set_ylabel('Death')
    ax.set_title(title)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    ax.set_aspect('equal')


def plot_feature_histogram(features: np.ndarray,
                          title: str = "Feature Distribution",
                          bins: int = 50,
                          save_path: Optional[str] = None,
                          show: bool = True) -> plt.Figure:
    """
    绘制特征直方图
    
    参数:
        features: 特征向量或特征矩阵
        title: 图标题
        bins: 直方图箱数
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    # 如果是一维特征，直接绘制
    if features.ndim == 1:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(features, bins=bins, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Feature Value')
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    
    # 如果是二维特征矩阵，绘制每列的直方图
    elif features.ndim == 2:
        n_features = features.shape[1]
        n_cols = min(4, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for i in range(n_features):
            if i < len(axes):
                ax = axes[i]
                ax.hist(features[:, i], bins=bins, alpha=0.7, edgecolor='black')
                ax.set_title(f'Feature {i+1}')
                ax.grid(True, alpha=0.3)
        
        # 隐藏多余的子图
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(title, y=1.02)
        plt.tight_layout()
    
    else:
        raise ValueError(f"不支持的特征维度: {features.ndim}")
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray,
                  auc: float, title: str = "ROC Curve",
                  save_path: Optional[str] = None,
                  show: bool = True) -> plt.Figure:
    """
    绘制ROC曲线
    
    参数:
        fpr: 假正率
        tpr: 真正率
        auc: AUC值
        title: 图标题
        save_path: 保存路径
        show: 是否显示图像
        
    返回:
        fig: Matplotlib图形对象
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制ROC曲线
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC curve (AUC = {auc:.3f})')
    
    # 绘制对角线
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    # 设置坐标轴
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    ax.set_aspect('equal')
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    # 显示图像
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def test_visualization():
    """测试可视化工具"""
    print("测试可视化工具...")
    
    np.random.seed(42)
    
    # 生成测试数据
    n_points = 100
    
    # 点云
    points = np.random.randn(n_points, 3) * 0.5
    
    # 持续同调图
    diagrams = {
        0: np.array([[0.0, 0.1], [0.0, 0.2], [0.1, 0.3]]),
        1: np.array([[0.3, 0.6], [0.4, 0.7]]),
        2: np.array([[0.6, 1.2]])
    }
    
    # Persistence Image
    from ..defense.feature_vectorizer import FeatureVectorizer
    vectorizer = FeatureVectorizer(resolution=16)
    pi_image = vectorizer.convert(diagrams)
    
    # 重塑为图像（如果是拼接模式）
    if len(pi_image) == 16*16*3:
        pi_images = {
            0: pi_image[:16*16].reshape(16, 16),
            1: pi_image[16*16:2*16*16].reshape(16, 16),
            2: pi_image[2*16*16:].reshape(16, 16)
        }
    else:
        pi_images = {0: pi_image.reshape(16, 16)}
    
    print("\n1. 测试点云可视化:")
    plot_point_cloud(points, title="Test Point Cloud", show=False)
    print("   点云可视化完成")
    
    print("\n2. 测试持续同调图可视化:")
    plot_persistence_diagram(diagrams, title="Test Persistence Diagrams", show=False)
    print("   持续同调图可视化完成")
    
    print("\n3. 测试Persistence Image可视化:")
    plot_persistence_image(pi_images[0], title="Test Persistence Image (H0)", show=False)
    print("   Persistence Image可视化完成")
    
    print("\n4. 测试多个Persistence Images:")
    plot_multiple_persistence_images(pi_images, show=False)
    print("   多个Persistence Images可视化完成")
    
    print("\n5. 测试特征直方图:")
    features = np.random.randn(100, 10)
    plot_feature_histogram(features, title="Test Feature Histograms", show=False)
    print("   特征直方图可视化完成")
    
    print("\n6. 测试ROC曲线:")
    fpr = np.linspace(0, 1, 100)
    tpr = np.sqrt(fpr)  # 模拟ROC曲线
    auc = 0.85
    plot_roc_curve(fpr, tpr, auc, title="Test ROC Curve", show=False)
    print("   ROC曲线可视化完成")
    
    print("\n7. 测试对比图:")
    # 生成中毒点云（添加异常点）
    poisoned_points = points.copy()
    poisoned_points[:10] += np.array([2.0, 2.0, 2.0])  # 添加异常点
    
    # 简单的中毒持续同调图
    poisoned_diagrams = {
        0: np.array([[0.0, 0.1], [0.0, 0.2], [0.1, 0.3], [1.5, 2.0]]),  # 添加异常特征
        1: diagrams[1],
        2: diagrams[2]
    }
    
    plot_comparison(points, poisoned_points, diagrams, poisoned_diagrams,
                   titles=['Clean', 'Poisoned', 'Clean PD', 'Poisoned PD'],
                   show=False)
    print("   对比图可视化完成")
    
    return True


if __name__ == "__main__":
    test_visualization()
    print("\n可视化工具测试完成!")