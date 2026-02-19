

## 1. 项目概述

本项目旨在利用**拓扑数据分析（Topological Data Analysis, TDA）技术，特别是持续同调（Persistent Homology）**，设计一套针对 3D 点云后门攻击（Backdoor Attacks）的防御系统。

核心假设是：后门触发器（Trigger）的引入必然会破坏原始点云的拓扑结构（如增加异常的连通分量 $H_0$、环 $H_1$ 或空腔 $H_2$），这些特征在拓扑空间中具有显著性，且具有刚体变换不变性。

### 主要目标

1. **攻击模拟**：实现多种主流的点云后门攻击方法（如 PCBA, PointPBA, GeoBA 等）。
    
2. **防御实现**：构建基于 TDA 的异常检测流水线（Extraction -> Vectorization -> Detection）。
    
3. **评估验证**：在 ModelNet40 和 ScanObjectNN 数据集上验证防御效果（检测率 vs 攻击成功率）。
    

## 2. 环境依赖 (Requirements)

- **Python:** 3.8+（或者选择更合适的，这个可能版本过旧？）
    
- **Deep Learning:** PyTorch (用于加载数据集和攻击模型)
    
- **TDA Library:** `gudhi` (核心库，必须安装), `ripser` (备选)
    
- **Scientific Computing:** `numpy`, `scipy`, `scikit-learn`
    
- **Visualization:** `matplotlib`
    
- **Utility:** `tqdm` (进度条), `joblib` (并行计算)
    

## 3. 项目目录结构 (Directory Structure)

所有代码文件建议遵循以下结构，以保证模块化和可扩展性。

```
TDA-Point-Sentinel/
├── config.py                    # [全局配置] 所有超参数管理
├── main_attack.py               # [入口] 生成中毒数据集脚本
├── main_defense.py              # [入口] 运行 TDA 防御评估脚本
│
├── datasets/                    # [数据层]
│   ├── __init__.py
│   ├── modelnet_loader.py       # ModelNet40 数据加载器
│   └── scanobjectnn_loader.py   # ScanObjectNN 数据加载器
│
├── attacks/                     # [攻击层]
│   ├── __init__.py
│   ├── base_attack.py           # 攻击基类 (定义 inject 接口)
│   ├── pcba.py                  # PCBA 实现
│   ├── pointpba.py              # PointPBA 实现
│   ├── geoba.py                 # GeoBA 实现 (几何变换攻击)
│   └── srba.py                  # SRBA 实现
│
├── defense/                     # [防御层 - 核心]
│   ├── __init__.py
│   ├── topological_extractor.py # TDA 特征提取 (Gudhi Wrapper)
│   ├── feature_vectorizer.py    # 特征向量化 (Persistence Image)
│   └── anomaly_detector.py      # 异常检测器 (OC-SVM / IsolationForest)
│
└── utils/                       # [工具层]
    ├── __init__.py
    ├── point_cloud_ops.py       # FPS采样, 归一化等基础操作
    ├── visualize.py             # 画图工具 (点云, PD图, PI图)
    ├── cache_manager.py         # 缓存管理 (加速 TDA 重复计算)
    └── metrics.py               # 计算 ASR, RR, ACC 等指标
```

## 4. 模块详细规范

### 4.1 全局配置 (`config.py`)

必须包含以下参数类：

- **`PreprocessConfig`**: 采样点数 (建议 `N=512`)。
    
- **`TDAConfig`**:
    
    - `complex_type`: "alpha" (推荐, 3D极快) 或 "rips" (通用但慢)。
        
    - `max_dim`: 3 (必须为3以计算 $H_2$ death time)。
        
- **`VectorizeConfig`**:
    
    - `resolution`: 32 (PI 图像分辨率)。
        
    - `sigma`: 高斯核方差。
        
- **`DetectorConfig`**:
    
    - `model`: "ocsvm"。
        
    - `nu`: 异常比例估计。
        

### 4.2 攻击模块 (`attacks/`)

- **`BaseAttack` 类**:
    
    - `__init__(self, target_label, trigger_param)`
        
    - `inject(self, point_cloud)`: 输入 (N,3) -> 输出 (N+M, 3) 或 (N, 3)。
        
- **需求**: 每个攻击文件独立，便于单独测试。
    

### 4.3 防御模块 (`defense/`) - **最关键部分**

#### A. `topological_extractor.py`

- **功能**: 输入点云，输出 $H_0, H_1, H_2$ 的 Persistence Diagrams (PD)。
    
- **逻辑**:
    
    1. **FPS 降采样**: 调用 `utils.point_cloud_ops.farthest_point_sample` 将点云降至 512 点。
        
    2. **构建复形**: 使用 `gudhi.AlphaComplex` (优先) 或 `gudhi.RipsComplex`。
        
    3. **计算同调**: 调用 `.compute_persistence()`。
        
    4. **维度分离**: 分别返回 0, 1, 2 维度的 `(birth, death)` 数组列表。
        

#### B. `feature_vectorizer.py`

- **功能**: 输入 PD 列表，输出特征向量。
    
- **逻辑**: 实现 **Persistence Image (PI)** 算法。
    
    1. 坐标变换: $(b, d) \to (b, d-b)$。
        
    2. 加权: 生命周期越长权重越大。
        
    3. 高斯平滑: 映射到 $32 \times 32$ 网格。
        
    4. 拼接: 将 $H_0, H_1, H_2$ 的 PI 展平并拼接。
        

#### C. `anomaly_detector.py`

- **功能**: 训练和推理。
    
- **模型**: 封装 `sklearn.svm.OneClassSVM`。
    
- **接口**: `.fit(clean_vectors)`, `.detect(test_vectors)`。
    

### 4.4 工具模块 (`utils/`)

- **`visualize.py`**:
    
    - `plot_pcd(pc)`: 画 3D 点云。
        
    - `plot_pd(diagrams)`: 画 TDA 散点图。
        
    - `plot_pi(images)`: 画特征热力图。
        
    - **Debug 用途**: 当检测失败时，必须能画出上述三张图进行诊断。
        

## 5. 开发任务清单 (To-Do List for Agent)

请按照以下顺序执行代码编写：

### 阶段一：基础设施搭建

1. [ ] 创建目录结构。
    
2. [ ] 编写 `config.py`。
    
3. [ ] 编写 `utils/point_cloud_ops.py` (实现 FPS 和 Normalization)。
    
4. [ ] 编写 `datasets/` 加载器 (支持读取 ModelNet40 .h5 或 .off 文件)。
    

### 阶段二：TDA 核心实现

5. [ ] 编写 `defense/topological_extractor.py`。
    
    - _Check_: 确保使用了 `AlphaComplex`。
        
    - _Check_: 确保能处理空 $H_2$ 的情况。
        
6. [ ] 编写 `defense/feature_vectorizer.py`。
    
    - _Check_: 实现 PI 生成逻辑。
        
7. [ ] 编写 `utils/visualize.py` 并编写单元测试，验证能画出球体的空腔特征。
    

### 阶段三：攻击与检测闭环

8. [ ] 编写 `attacks/base_attack.py` 和一个简单的 `attacks/pcba.py` (加球攻击)。
    
9. [ ] 编写 `main_defense.py`：
    
    - 加载 Clean 数据 -> 提取特征 -> 训练 OCSVM。
        
    - 加载 Poison 数据 -> 提取特征 -> 测试检测率。
        
10. [ ] 输出评估报告 (Accuracy, False Positive Rate)。
    

## 6. 算法伪代码 (Reference)

```
# Main Flow
def main():
    # 1. 准备数据
    clean_loader = DataLoader(ModelNet40(split='train'), batch_size=1)
    test_loader = DataLoader(ModelNet40(split='test'), batch_size=1)
    
    # 2. 初始化模块
    extractor = TopologicalExtractor()
    vectorizer = FeatureVectorizer()
    detector = AnomalyDetector()
    
    # 3. 训练阶段 (仅用 Clean 数据)
    train_features = []
    for pc in clean_loader:
        # TDA 提取
        pds = extractor.process(pc)
        # 向量化
        vec = vectorizer.convert(pds)
        train_features.append(vec)
    
    detector.fit(train_features)
    
    # 4. 测试阶段 (混合 Clean 和 Backdoored)
    attacker = PCBA_Attack(target='airplane')
    
    for pc in test_loader:
        # 生成中毒样本
        poison_pc = attacker.inject(pc)
        
        # 提取特征并检测
        pds = extractor.process(poison_pc)
        vec = vectorizer.convert(pds)
        is_anomaly = detector.detect(vec)
        
        if is_anomaly == -1:
            print("Defense Successful: Backdoor Detected")
```


### 详细算法

#### 第一阶段：预处理与复形构造 (Preprocessing & Filtration)

**输入：** 原始点云 $P = \{x_1, \dots, x_N\} \subset \mathbb{R}^3$（例如 $N=1024$）。

1. **最远点采样 (FPS Downsampling):**
    
    - **目的：** 降低计算复杂度（$H_2$ 计算极其耗时），同时保留点云的骨架结构。FPS 对离群点（Outliers，即可能的触发器）也比较敏感，不容易将其滤除。
        
    - **操作：** 从 $P$ 中采样出 $M$ 个点（建议 $M=256$ 或 $512$），得到子集 $P' \subset P$。
        
2. **构造 Vietoris-Rips 复形过滤 (Vietoris-Rips Filtration):**
    
    - **定义：** 对于一系列递增的半径参数 $0 = \epsilon_0 < \epsilon_1 < \dots < \epsilon_k$，构造单纯复形序列 $\mathcal{K}_{\epsilon}$。
        
    - **规则：** 如果点集 $S \subset P'$ 中任意两点的欧氏距离 $d(x_i, x_j) \le \epsilon$，则 $S$ 构成一个单纯形（边、三角形、四面体等）。
        
    - **输出：** 一个包含点、边、面及更高维单纯形的过滤复形。
        

#### 第二阶段：全维度拓扑特征提取 (Topological Feature Extraction)

利用标准算法（如矩阵消减法）计算持续同调群 $PH_k(\mathcal{K})$。

- **$H_0$ (0-dim, Connected Components):**
    
    - **物理含义：** 连通分量。描述点的聚类情况。
        
    - **后门特征：** 触发器（Trigger）通常是一个独立的小团簇。在 $H_0$ 谱图中，这表现为若干个**“中等寿命”**的点（比噪声寿命长，但比整体形状寿命短）。
        
- **$H_1$ (1-dim, Loops/Tunnels):**
    
    - **物理含义：** 环、孔洞。
        
    - **后门特征：** 如果触发器是环形排列（为了抗旋转），或者触发器附着在物体表面形成了非自然的闭环，$H_1$ 图中会出现异常的长条（Bar）。
        
- **$H_2$ (2-dim, Voids/Cavities):**
    
    - **物理含义：** 空腔（类似气球内部的空心）。
        
    - **后门特征：** 3D 攻击中常见球形触发器（Sphere Trigger）。这是一个闭合曲面，会产生显著的 $H_2$ 特征。**这是点云特有的关键特征，图像数据中很少用到 $H_2$。**
        

**输出：** 三个持久化图（Persistence Diagrams, PD）：

$$D_k = \{(b_i, d_i)\} \quad \text{for } k \in \{0, 1, 2\}$$

其中 $b_i$ 是特征产生（birth）的时刻，$d_i$ 是特征消亡（death）的时刻。

#### 第三阶段：特征向量化 (Vectorization - Persistence Images)

PD 是无序的点集，无法直接输入机器学习模型。我们需要将其转化为**持久化图像（Persistence Images, PI）**。

1. **坐标变换：** 将 $(b, d)$ 变换为 $(b, \text{persistence})$，即 $(x, y) = (b, d-b)$。这样更直观地反映特征的“寿命”。
    
2. **加权处理：** 引入权重函数 $w(y)$。
    
    - **目的：** 消除靠近对角线的点（即 $d \approx b$ 的极短寿命特征），这些通常是采样噪声。
        
    - **公式：** $w(y) = \arctan(C \cdot y^{\alpha})$ （$C, \alpha$ 为超参数）。
        
3. **高斯平滑与网格化：**
    
    - 将每个特征点视为一个高斯分布 $N((x,y), \sigma)$。
        
    - 将平面划分为 $R \times R$ 的网格（例如 $32 \times 32$ 像素）。
        
    - 计算每个像素内的积分值，得到矩阵 $I_k \in \mathbb{R}^{R \times R}$。
        

**最终特征张量：** 将三个维度的 PI 拼接：

$$\mathbf{F} = \text{Concat}(I_0, I_1, I_2) \in \mathbb{R}^{32 \times 32 \times 3}$$

这就好比把点云的拓扑结构变成了一张“RGB图像”。

#### 第四阶段：异常检测 (Anomaly Detection)

这是推理阶段的核心。

1. **训练阶段 (Offline):**
    
    - 使用**干净验证集**（Clean Validation Set）生成特征 $\mathbf{F}_{\text{clean}}$。
        
    - 训练一个 **One-Class SVM (OC-SVM)** 或 **Isolation Forest**。
        
    - 目标：学习正常样本在拓扑特征空间中的分布边界 $\mathcal{B}$。
        
2. **推理阶段 (Online):**
    
    - 对于新输入的样本 $P_{\text{input}}$，计算其特征 $\mathbf{F}_{\text{input}}$。
        
    - 输入训练好的 OC-SVM。
        
    - **判定：**
        
        - 若 Score $> \tau$ (阈值)：**正常样本** $\rightarrow$ 送入分类网络。
            
        - 若 Score $\le \tau$：**疑似攻击** $\rightarrow$ 拒绝服务或报警。


## 重点！

如果有任何不确定或者文档冲突的地方，请告诉我，由我来做额外决定和信息补充，比如后门攻击一些具体算法不确定是怎么样实现的。