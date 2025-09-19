import os
import torch
import random
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
import setproctitle
from collections import OrderedDict

# 获取项目根目录，以便导入其他模块
current_script = os.path.abspath(__file__)  # /home/zhongchuhan/credit_risk/moe/train.py
moe_dir = os.path.dirname(current_script)   # /home/zhongchuhan/credit_risk/moe
project_root = os.path.dirname(moe_dir)     # /home/zhongchuhan/credit_risk
sys.path.insert(0, project_root)
from models.fusion_model import CreditRiskPredictor
from utils.data_loader import prepare_dataloaders
from config import Config

# 设置 Matplotlib 绘图参数，提高图片清晰度，并支持中文显示
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False

# 设置进程标题，便于在服务器上监控任务
setproctitle.setproctitle('cpython')


def set_seed(seed=42):
    """设置所有随机种子，确保实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # 确保每次运行卷积算法相同，以保证训练结果的确定性
        torch.backends.cudnn.deterministic = True
        # 关闭 cuDNN 自动寻找最优算法，以保证确定性
        torch.backends.cudnn.benchmark = False


set_seed(42)


class EarlyStopping:
    """
    早停机制，用于在验证指标不再提升时停止训练，防止模型过拟合。

    Args:
        patience (int): 容忍多少个 epoch 验证指标没有提升。
        mode (str): 'max' (最大化指标，如 AUC) 或 'min' (最小化指标，如 Loss)。
        min_delta (float): 指标提升的最小阈值。
    """

    def __init__(self, patience=3, mode='max', min_delta=1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.num_bad = 0
        if mode == 'min':
            self._is_better = lambda cur, best: cur < best - min_delta
        else:  # 'max'
            self._is_better = lambda cur, best: cur > best + min_delta

    def step(self, current):
        """根据当前指标决定是否停止训练。"""
        if self.best is None:
            self.best = current
            return False
        if self._is_better(current, self.best):
            self.best = current
            self.num_bad = 0
            return False
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                return True
            return False


def train():
    """主训练函数，执行模型的完整训练和验证流程。"""
    config = Config()
    outputs = prepare_dataloaders(config)
    train_loader, val_loader = outputs[0], outputs[1]

    num_roles = len(getattr(config, 'role_columns', []) or [None])

    # 获取设备 ID 列表，用于 DataParallel
    device_ids = [0,1]

    # 确定主设备。在多 GPU 场景下，这将是 DataParallel 的主设备。
    if torch.cuda.device_count() > 0:
        main_device = torch.device(f'cuda:{device_ids[0]}')
    else:
        main_device = torch.device('cpu')

    # === 模型初始化与设备设置 ===
    # 这里只实例化模型，不立即将其移动到任何设备。
    model = CreditRiskPredictor(config)

    # 检查 GPU 数量，如果有多个，使用 DataParallel
    is_data_parallel = torch.cuda.device_count() > 1
    if is_data_parallel:
        # 关键点：将模型移动到 DataParallel 的主设备，这是其工作的要求
        model.to(main_device)
        # 使用 DataParallel 包装模型，并指定要使用的设备
        model = torch.nn.DataParallel(model, device_ids=device_ids)
    else:
        # 如果是单卡，将模型移动到 config.device
        model.to(config.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # === 损失函数 pos_weight 的设备设置 ===
    # 自动计算 pos_weight，用于处理类别不平衡问题
    train_labels = np.array([batch['labels'].item() for batch in train_loader.dataset])
    pos_count = (train_labels == 1).sum()
    neg_count = (train_labels == 0).sum()
    weight_value = neg_count / max(pos_count, 1)
    print(f"Auto-calculated pos_weight: {weight_value:.2f}")

    # 确保 pos_weight 张量与模型在同一个主设备上
    pos_weight = torch.tensor(weight_value, dtype=torch.float32).to(main_device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    early_stopper = EarlyStopping(patience=3, mode='max', min_delta=1e-4)

    best_auc = 0.0
    best_model_state = None
    train_losses = []
    val_aucs = []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0

        train_iterator = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{config.epochs} [Train]', position=0, leave=True)
        for batch_idx, batch in enumerate(train_iterator):
            try:
                # === 训练循环中的数据移动 ===
                # 确保所有输入张量都移动到 DataParallel 的主设备上
                if config.input_mode == 'struct_only':
                    input_ids_list, attention_mask_list = None, None
                elif num_roles == 1:
                    input_ids_list = [batch['input_ids'].to(main_device)]
                    attention_mask_list = [batch['attention_mask'].to(main_device)]
                else:
                    input_ids_list = [batch[f'input_ids{i + 1}'].to(main_device) for i in range(num_roles)]
                    attention_mask_list = [batch[f'attention_mask{i + 1}'].to(main_device) for i in range(num_roles)]

                structured_features = batch['structured_features'].to(main_device)
                labels = batch['labels'].to(main_device).float()

                outputs = model(input_ids_list, attention_mask_list, structured_features).squeeze()
                if outputs.shape != labels.shape:
                    raise ValueError(f"Output and label shape mismatch: output {outputs.shape}, label {labels.shape}")

                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                train_iterator.set_postfix(loss=total_loss / (batch_idx + 1))
            except Exception as e:
                print(f"Error in batch {batch_idx}: {str(e)}")
                continue

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        val_labels = []
        val_preds = []

        val_iterator = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{config.epochs} [Val]', position=0, leave=True)
        with torch.no_grad():
            for batch in val_iterator:
                # === 验证循环中的数据移动 ===
                # 同样，确保所有输入张量都移动到 DataParallel 的主设备上
                if config.input_mode == 'struct_only':
                    input_ids_list, attention_mask_list = None, None
                elif num_roles == 1:
                    input_ids_list = [batch['input_ids'].to(main_device)]
                    attention_mask_list = [batch['attention_mask'].to(main_device)]
                else:
                    input_ids_list = [batch[f'input_ids{i + 1}'].to(main_device) for i in range(num_roles)]
                    attention_mask_list = [batch[f'attention_mask{i + 1}'].to(main_device) for i in range(num_roles)]

                structured_features = batch['structured_features'].to(main_device)
                # 验证阶段，将标签移到 CPU 以便进行 numpy 计算
                labels = batch['labels'].cpu().numpy()

                outputs = model(input_ids_list, attention_mask_list, structured_features).squeeze()
                preds = torch.sigmoid(outputs).cpu().numpy()

                val_labels.extend(labels)
                val_preds.extend(preds)

        val_auc = roc_auc_score(val_labels, val_preds)
        val_aucs.append(val_auc)
        print(f'Epoch {epoch + 1}/{config.epochs} | Train Loss: {avg_train_loss:.4f} | Val AUC: {val_auc:.4f}')

        if val_auc > best_auc:
            best_auc = val_auc
            # 根据是否使用 DataParallel，保存正确的模型状态字典
            if is_data_parallel:
                # DataParallel 将模型包装在 .module 属性中
                best_model_state = model.module.state_dict().copy()
            else:
                best_model_state = model.state_dict().copy()

        if early_stopper.step(val_auc):
            print(f'Early stopping triggered at epoch {epoch + 1}')
            break

        # 清理未使用的缓存显存
        torch.cuda.empty_cache()

    if best_model_state is not None:
        os.makedirs(os.path.dirname(config.model_save_path), exist_ok=True)
        torch.save(best_model_state, config.model_save_path)
        print(f"Model saved at {config.model_save_path}")
    else:
        print("No model saved: best_model_state is None.")

    # 绘制并保存训练曲线图
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss', color='blue')
    plt.xlabel('Epoch');
    plt.ylabel('Loss');
    plt.title('Training Loss Curve');
    plt.legend();
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(val_aucs) + 1), val_aucs, label='Validation AUC', color='orange')
    plt.xlabel('Epoch');
    plt.ylabel('AUC');
    plt.title('Validation AUC Curve');
    plt.legend();
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_save_dir = "../data/result/train_curve"
    os.makedirs(plot_save_dir, exist_ok=True)
    plt.savefig(os.path.join(plot_save_dir, "training_plots.png"), bbox_inches='tight')
    plt.close()
    print("Training curves saved.")


if __name__ == '__main__':
    train()