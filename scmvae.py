import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)

print(f"PyTorch版本: {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# ========== 1. 强约束的排序权重SCM模型 ==========
class SCM(nn.Module):

    def __init__(self, n_vars=5, hidden_dim=16):
        super().__init__()
        self.n_vars = n_vars

        # SCM参数维度
        self.n_order_weights = n_vars  # 排序权重
        self.n_edges = n_vars * (n_vars - 1) // 2  # 下三角边权重
        # 每个参数需要均值和方差，所以维度翻倍
        self.scm_dim = 2 * (self.n_order_weights + self.n_edges)

        print(f"模型配置:")
        print(f"  变量数: {n_vars}")
        print(f"  排序权重数: {self.n_order_weights}")
        print(f"  边权重数: {self.n_edges}")
        print(f"  输出维度: {self.scm_dim} = 2×({self.n_order_weights}+{self.n_edges})")

        # ========== 编码器 ==========
        # 简化编码器，避免过拟合
        self.encoder = nn.Sequential(
            nn.Linear(n_vars, hidden_dim),
            nn.Tanh(),  # 使用Tanh防止梯度消失/爆炸
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),  # 使用Tanh防止梯度消失/爆炸
            nn.Linear(hidden_dim, self.scm_dim)
        )

        # ========== 初始化索引映射 ==========
        self._init_indices()
        self.to(device)

    def _init_indices(self):
        """初始化下三角矩阵的索引映射"""
        self.edge_indices = []
        for i in range(self.n_vars):
            for j in range(i):
                self.edge_indices.append((i, j))

    def encode(self, x):
        """编码器：输出排序权重和边权重（重参数化版本）"""
        raw_output = self.encoder(x)

        # 分割参数：均值部分
        order_mu = raw_output[:, :self.n_order_weights]
        edge_mu = raw_output[:, self.n_order_weights:self.n_order_weights + self.n_edges]

        # 学习对数方差（确保正定性）
        order_logvar = raw_output[:, self.n_order_weights + self.n_edges:self.n_order_weights * 2 + self.n_edges]
        edge_logvar = raw_output[:, self.n_order_weights * 2 + self.n_edges:]

        # 重参数化技巧
        def reparameterize(mu, logvar):
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        order_weights = reparameterize(order_mu, order_logvar)
        edge_weights = reparameterize(edge_mu, edge_logvar)

        return order_weights, edge_weights, order_mu, order_logvar, edge_mu, edge_logvar

    def _build_dag_from_order(self, order_weights, edge_weights):
        if order_weights.dim() == 1:
            order_weights = order_weights.unsqueeze(0)
        if edge_weights.dim() == 1:
            edge_weights = edge_weights.unsqueeze(0)

        batch_size = order_weights.shape[0]
        n_vars = self.n_vars

        # 初始化DAG矩阵
        if batch_size == 1:
            dag = torch.zeros(n_vars, n_vars, device=order_weights.device)
            diff = 0
        else:
            dag = torch.zeros(batch_size, n_vars, n_vars, device=order_weights.device)
            diff = torch.zeros(batch_size)
        # 使用sigmoid处理边权重
        edge_probs = torch.sigmoid(edge_weights)

        # 根据排序权重决定边的方向
        for b in range(batch_size):
            current_dag = dag if batch_size == 1 else dag[b]
            current_order = order_weights[b]
            current_edges = edge_probs[b]

            # 对于每一对变量(i,j)，根据排序权重决定方向
            for idx, (i, j) in enumerate(self.edge_indices):
                if current_order[i] < current_order[j]:
                    # i在j之前，i→j
                    current_dag[i, j] = current_edges[idx]
                else:
                    # j在i之前，j→i
                    current_dag[j, i] = current_edges[idx]
        return dag

    def forward(self, x):
        # 编码（现在返回6个值）
        order_weights, edge_weights, order_mu, order_logvar, edge_mu, edge_logvar = self.encode(x)

        # 构建DAG
        dag_matrix = self._build_dag_from_order(order_weights, edge_weights)

        return {
            'dag_matrix': dag_matrix,
            'order_weights':order_weights,
            'edge_weights':edge_weights,
            'order_mu': order_mu,
            'order_logvar': order_logvar,
            'edge_mu': edge_mu,
            'edge_logvar': edge_logvar
        }

    def compute_loss(self, x, output_dict, lambda_order=2.0, lambda_dag=0.5, lambda_independence=0.1):
        dag_matrix = output_dict['dag_matrix']
        order_mu = output_dict['order_mu']
        order_logvar = output_dict['order_logvar']
        order_logvar = torch.clamp(order_logvar, min=-1, max=1)
        edge_mu = output_dict['edge_mu']
        edge_logvar = output_dict['edge_logvar']
        edge_logvar = torch.clamp(edge_logvar, min=-1, max=1)

        batch_size, n_vars = x.shape

        # 1. 排序损失
        order_weights = output_dict['order_weights']
        if order_weights.dim() == 2 and order_weights.shape[0] > 1:
            # 鼓励同一批次内的排序权重一致
            order_std = torch.std(order_weights, dim=0)
            order_stability_loss = torch.mean(order_std)
        else:
            order_stability_loss = 0.0

        #  排序区分度损失（修改版）
        if order_weights.dim() == 2:
            batch_size = order_weights.shape[0]

            # 1. 鼓励排序明确但不极端
            sorted_weights, _ = torch.sort(order_weights, dim=1)
            diffs = torch.diff(sorted_weights, dim=1)

            # 鼓励差值在合理范围 [0.1, 1.0]
            diff_too_small = F.relu(0.1 - diffs)
            diff_too_large = F.relu(diffs - 1.0)
            order_diff_loss = torch.mean(diff_too_small + diff_too_large) * 2.0

            # 2. 鼓励权重在合理范围
            weight_range_loss = torch.mean(F.relu(torch.abs(order_weights) - 3.0)) * 0.5

            # 3. 批次一致性
            if batch_size > 1:
                order_std = torch.std(order_weights, dim=0)
                order_stability_loss = torch.mean(order_std)
            else:
                order_stability_loss = 0.0

            order_loss = order_diff_loss + weight_range_loss + order_stability_loss
        else:
            order_loss = 0.0

        if dag_matrix.dim() == 2:
            dag_matrix = dag_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        dag_transposed = dag_matrix.transpose(1, 2)  # 交换第1和第2维

        # 计算预测: predicted = dag_transposed @ x
        predicted = torch.bmm(dag_transposed, x.unsqueeze(-1)).squeeze(-1)
        dag_fit_loss = F.mse_loss(predicted, x)

        # 3. ELBO损失计算（修正版）
        # -log p(x|z) ∝ 0.5 * Σ(x - recon_x)²
        kl_order = 0.5 * torch.mean(order_logvar.exp() + order_mu.pow(2) - 1 - order_logvar)
        kl_edge = 0.5 * torch.mean(edge_logvar.exp() + edge_mu.pow(2) - 1 - edge_logvar)
        kl_div = kl_order + kl_edge  # 现在已经是平均值

        # 负对数似然
        neg_log_likelihood = 0.5 * torch.mean((x - predicted) ** 2)  # 直接使用均值

        # ELBO损失
        elbo_loss = kl_div + neg_log_likelihood  # 两个都是均值，尺度一致

        # 4. 稀疏性损失
        sparse_loss = torch.mean(torch.abs(dag_matrix))

        # 5. 总损失
        total_loss = (lambda_dag * dag_fit_loss +  # DAG拟合
                      lambda_independence * 0.1 * sparse_loss +  # 稀疏性
                      lambda_order * order_loss + 0.001*elbo_loss)

        with torch.no_grad():
            edges_count = (dag_matrix > 0.1).sum().item() / max(batch_size, 1)

        return {
            'total': total_loss,
            'dag_fit': dag_fit_loss,
            'sparse': sparse_loss,
            'elbo': elbo_loss,
            'edges': edges_count
        }

    def get_scm(self, x, threshold):
        """获取最终的SCM矩阵"""
        self.eval()
        with torch.no_grad():
            output = self(x)
            dag_matrix = output['dag_matrix']
            order_weights = output['order_weights']

            # 计算平均值
            if dag_matrix.dim() == 3:
                avg_dag = dag_matrix.mean(dim=0).cpu().numpy()
                avg_order = order_weights.mean(dim=0).cpu().numpy()
            else:
                avg_dag = dag_matrix.cpu().numpy()
                avg_order = order_weights.cpu().numpy()

            # 应用阈值
            avg_dag_soft = np.where(avg_dag > threshold, avg_dag, 0.0)
            np.fill_diagonal(avg_dag_soft, 0)

            # 解析排序
            order = np.argsort(avg_order)
            self.train()
        return avg_dag_soft, avg_order, order


# ========== 2. 训练函数 ==========
def train_model(model, train_data, n_epochs=400, lr=0.0001, threshold=0.2, batch_size=32):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 使用学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30, verbose=True
    )

    n_samples = len(train_data)
    train_data = train_data.to(device)

    print(f"\n开始训练...")
    print(f"训练轮次: {n_epochs}")
    print(f"批大小: {batch_size}")
    print(f"学习率: {lr}")
    print(f"数据形状: {train_data.shape}")

    best_loss = float('inf')
    patience_counter = 0
    patience = 60
    best_model_state = None
    model.train()
    for epoch in range(n_epochs):
        indices = torch.randperm(n_samples, device=device)
        epoch_losses = {'total': 0.0, 'mse': 0.0, 'order': 0.0, 'dag_fit': 0.0, 'elbo': 0.0, 'edges': 0.0}
        n_batches = 0
        increasing_count = 0

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            batch_data = train_data[batch_indices]

            output = model(batch_data)

            # 动态调整权重：早期重排序约束，后期重DAG拟合
            if epoch < 100:
                # 第一阶段：非常强的排序约束，几乎不学习DAG
                lambda_order = 0.1 # 大大加强！
                lambda_dag = 0.01 # 几乎为0，让模型先学习排序
                lambda_independence = 0.01
            elif epoch < 200:
                # 第二阶段：平衡学习
                lambda_order = 0.1
                lambda_dag = 0.02
                lambda_independence = 0.02
            elif epoch < 300:
                # 第三阶段：加强DAG拟合
                lambda_order = 0.2
                lambda_dag = 0.05
                lambda_independence = 0.02
            else:
                # 第四阶段：微调
                lambda_order = 0.5
                lambda_dag = 0.1
                lambda_independence = 0.03

            losses = model.compute_loss(batch_data, output,
                                        lambda_order=lambda_order,
                                        lambda_dag=lambda_dag,
                                        lambda_independence=lambda_independence)

            optimizer.zero_grad()
            losses['total'].backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_losses['total'] += losses['total'].item()
            epoch_losses['dag_fit'] += losses['dag_fit'].item()
            epoch_losses['elbo'] += losses['elbo'].item()
            epoch_losses['edges'] += losses['edges']

            n_batches += 1

        avg_total = epoch_losses['total'] / n_batches
        scheduler.step(avg_total)

        # 早停检查
        if avg_total < best_loss - 1e-4:
            best_loss = avg_total
            patience_counter = 0
            # 保存最佳模型
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if epoch % 30 == 0 or epoch == n_epochs - 1:
            avg_order = epoch_losses['order'] / n_batches
            avg_edges = epoch_losses['edges'] / n_batches
            avg_dag_fit = epoch_losses['dag_fit'] / n_batches
            avg_elbo = epoch_losses['elbo'] / n_batches

            increasing_ratio = increasing_count / n_batches

            print(f"\n轮次 {epoch:4d}/{n_epochs}")
            print(f"  总损失: {avg_total:.4f} | DAG拟合: {avg_dag_fit:.4f}")
            print(f"  平均边数: {avg_edges:.1f}| ELBO损失: {avg_elbo:.4f}")

            model.eval()
            with torch.no_grad():
                test_batch = train_data[:min(5, len(train_data))]
                dag_matrix, order_weights, order = model.get_scm(test_batch,threshold)

                print(f"\n  当前排序权重: {order_weights}")
                print(f"  当前推断顺序: {order}")
                order_1based = [i + 1 for i in order]
                print(f"  因果顺序(1-based): {order_1based}")

                print(f"  当前SCM矩阵:")
                for i in range(model.n_vars):
                    row = [f"{dag_matrix[i, j]:.3f}" for j in range(model.n_vars)]
                    print(f"    {'  '.join(row)}")

                edges_found = False
                for i in range(model.n_vars):
                     for j in range(model.n_vars):
                        if i != j and dag_matrix[i, j] > 0.3:
                            edges_found = True
                            print(f"    X{i + 1}→X{j + 1}: {dag_matrix[i, j]:.3f}")
                if not edges_found:
                    print(f"    当前无显著边")
            model.train()

        if patience_counter >= patience:
            print(f"\n早停触发，轮次 {epoch}")
            break

    # 加载最佳模型
    if 'best_model_state' in locals():
        model.load_state_dict(best_model_state)
        print(f"\n加载最佳模型（损失: {best_loss:.4f})")

    return model


# ========== 3. 数据生成 ==========
def generate_true_dag_data(n_samples=800, n_vars=5, noise_level=0.3):
    np.random.seed(42)

    # 链式结构: X1 → X2 → X3 → X4 → X5
    true_scm = np.zeros((n_vars, n_vars))
    true_scm[0, 1] = 0.7  # X1 → X2
    true_scm[1, 2] = 0.6  # X2 → X3
    true_scm[2, 3] = 0.5  # X3 → X4
    true_scm[3, 4] = 0.5  # X4 → X5

    X = np.zeros((n_samples, n_vars))
    for t in range(n_samples):
        # 根节点
        X[t, 0] = np.random.randn()
        # 后续节点
        X[t, 1] = true_scm[0, 1] * X[t, 0] + noise_level * np.random.randn()
        X[t, 2] = true_scm[1, 2] * X[t, 1] + noise_level * np.random.randn()
        X[t, 3] = true_scm[2, 3] * X[t, 2] + noise_level * np.random.randn()
        X[t, 4] = true_scm[3, 4] * X[t, 3] + noise_level * np.random.randn()

    # 标准化
    X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    return torch.tensor(X_scaled, dtype=torch.float32), true_scm


# ========== 4. 主函数 ==========
def main():
    print("=" * 70)
    print("因果发现模型 - 5变量链式结构")
    print("=" * 70)
    print("核心策略:")
    print("  1. 添加ELBO损失（变分下界，重参数化）")
    print("  2. 弱化重构任务，强化因果学习")
    print("  3. 简化模型结构，避免过拟合")
    print("  4. 添加DAG直接拟合损失")
    print("  5. 从3变量扩展到5变量")
    print("=" * 70)

    n_vars = 5
    n_samples = 800
    hidden_dim = 24  # 稍微增加隐藏层维度以适应更多变量
    threshold = 0.2
    # 生成数据
    print(f"\n生成数据...")
    X_train, true_scm = generate_true_dag_data(n_samples=n_samples, n_vars=n_vars)
    X_train = X_train.to(device)

    print(f"数据形状: {X_train.shape}")
    print(f"真实因果结构 (链式):")
    print(f"  X1 → X2: 0.7")
    print(f"  X2 → X3: 0.6")
    print(f"  X3 → X4: 0.5")
    print(f"  X4 → X5: 0.5")
    print(f"理论因果顺序: [0, 1, 2, 3, 4] (X1→X2→X3→X4→X5)")

    # 创建模型
    print(f"\n创建模型...")
    model = SCM(
        n_vars=n_vars,
        hidden_dim=hidden_dim
    )

    # 训练
    print(f"\n训练模型...")
    model = train_model(model, X_train, n_epochs=400, lr=0.0001, threshold=threshold, batch_size=32)

    # 评估
    print(f"\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)
    model.eval()

    with torch.no_grad():
        test_batch = X_train[:200]
        dag_matrix, order_weights, order = model.get_scm(test_batch, threshold)

        print(f"\n最终排序权重:")
        for i in range(n_vars):
            print(f"  X{i + 1}: {order_weights[i]:.4f}")

        print(f"\n排序顺序 (权重从低到高): {np.argsort(order_weights)}")
        print(f"推断的因果顺序: {order}")

        order_1based = [i + 1 for i in order]
        print(f"因果顺序(1-based): {order_1based}")

        print(f"\n学习到的SCM矩阵 (阈值=threshold):")
        print("   " + " ".join([f"X{j + 1}" for j in range(n_vars)]))
        for i in range(n_vars):
            row = [f"{dag_matrix[i, j]:.3f}" for j in range(n_vars)]
            print(f"X{i + 1} {' '.join(row)}")

        print(f"\n检测到的显著边 (>threshold):")
        detected_edges = []
        true_edges = [(0, 1), (1, 2), (2, 3), (3, 4)]

        for i in range(n_vars):
            for j in range(n_vars):
                if i != j and dag_matrix[i, j] > 0.3:
                    detected_edges.append((i, j))
                    print(f"  X{i + 1}→X{j + 1}: {dag_matrix[i, j]:.3f}")

        if not detected_edges:
            print(f"  未检测到显著边")

        # 性能评估
        print(f"\n" + "-" * 40)
        print("性能评估:")
        print("-" * 40)

        tp = len([e for e in detected_edges if e in true_edges])
        fp = len([e for e in detected_edges if e not in true_edges])
        fn = len([e for e in true_edges if e not in detected_edges])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"  真实边数量: {len(true_edges)}")
        print(f"  检测边数量: {len(detected_edges)}")
        print(f"  正确检测 (TP): {tp}")
        print(f"  错误检测 (FP): {fp}")
        print(f"  未检测到 (FN): {fn}")
        print(f"  精确率: {precision:.3f}")
        print(f"  召回率: {recall:.3f}")
        print(f"  F1分数: {f1:.3f}")

        # 因果顺序分析
        print(f"\n" + "-" * 40)
        print("因果顺序分析:")
        print("-" * 40)

        expected_order = [0, 1, 2, 3, 4]
        reverse_order = [4, 3, 2, 1, 0]

        if np.array_equal(order, expected_order):
            print(f"  ✓ 完美学习到因果顺序: X1 → X2 → X3 → X4 → X5")
        elif np.array_equal(order, reverse_order):
            print(f"  ⚠ 学习到反向顺序: X5 → X4 → X3 → X2 → X1")
        else:
            print(f"  ? 学习到非标准顺序: {order_1based}")
            print(f"    期望顺序: [1, 2, 3, 4, 5]")

        # ========== 修正：删除错误的递增检查 ==========
        print(f"\n排序权重分析:")
        print(f"  排序权重值: {order_weights}")

        # 检查排序权重的区分度（方差）
        order_weights_var = np.var(order_weights)
        print(f"  排序权重方差: {order_weights_var:.6f}")

        # 检查排序是否唯一
        unique_values = len(np.unique(np.round(order_weights, 4)))
        print(f"  唯一值数量: {unique_values}/{n_vars}")

        # 检查无环性
        print(f"\n无环性检查:")
        dag_tensor = torch.tensor(dag_matrix, dtype=torch.float32)
        dag_pow = torch.matrix_power(dag_tensor, n_vars)
        max_value = torch.max(torch.abs(dag_pow)).item()

        if max_value < 1e-6:
            print(f"  ✓ 确认无环 (max(A^{n_vars}) = {max_value:.6f} < 1e-6)")
        else:
            print(f"  ⚠ 可能存在环 (max(A^{n_vars}) = {max_value:.6f})")

    print(f"\n" + "=" * 70)
    print("策略总结:")
    print("1. ✓ 扩展到5变量链式结构")
    print("2. ✓ 添加DAG直接拟合损失")
    print("3. ✓ 使用学习率调度和早停")
    print("4. ✓ 增加训练轮次和样本数")
    print("=" * 70)


if __name__ == "__main__":
    main()