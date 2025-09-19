import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


# ========= 通用文本编码器：兼容 BERT（encoder-only）与 Qwen/LLaMA（decoder-only） =========
class HFTextEncoder(nn.Module):
    """
    - 对 BERT/RoBERTa/DeBERTa 等 encoder-only：返回 [CLS]
    - 对 Qwen/LLaMA/Yi 等 decoder-only：对 last_hidden_state 做 attention_mask 掩码均值池化
    这样就能不改其他文件直接切到 Qwen。
    """
    def __init__(self, model_name, freeze_backbone=False, out_dim=512):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.model_type = getattr(self.backbone.config, "model_type", "").lower()
        hidden_size = int(getattr(self.backbone.config, "hidden_size"))  # e.g. BERT=768

        # === 投影层，将 hidden_size(768) 映射到 512，保证和原始实验一致 ===
        self.proj = nn.Linear(hidden_size, out_dim)
        self.out_dim = out_dim

        # 可选：冻结骨干，减少显存和训练时长（效果会略弱）
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        # encoder-only 模型取 [CLS]
        if "bert" in self.model_type or "roberta" in self.model_type or "deberta" in self.model_type:
            cls_emb = outputs.last_hidden_state[:, 0, :]   # [B, hidden_size]
        else:
            # decoder-only 模型取掩码平均
            hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1)
            cls_emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # === 返回投影后的 512 维向量 ===
        return self.proj(cls_emb)


class Expert(nn.Module):
    """Expert network: processes specific type of text feature"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        return self.fc(x)


class GatingNetwork(nn.Module):
    """Gating network: dynamically computes expert weights"""
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        weights = F.softmax(self.fc(x), dim=1)
        return weights


class CreditRiskPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # === 文本编码器 ===
        freeze_bert = getattr(config, 'freeze_bert', False)
        self.text_encoder = HFTextEncoder(config.bert_model_name, freeze_backbone=freeze_bert)
        self.text_dim = self.text_encoder.out_dim   # 512

        # === 动态角色数 ===
        self.num_roles = len(getattr(config, 'role_columns', []) or [None])

        # === 结构化分支 ===
        self.structured_mlp = nn.Sequential(
            nn.Linear(config.structured_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim)
        )

        # MoE 相关模块，只有在 moe_strategy 为 'gating' 时才使用
        if self.config.moe_strategy == 'gating':
            self.num_experts = config.num_experts
            self.experts = nn.ModuleList([
                Expert(self.text_dim, config.expert_hidden_dim) for _ in range(self.num_experts)
            ])
            self.gate = GatingNetwork(self.text_dim * self.num_roles, self.num_experts)
        # 注意力层，用于 Attention Pooling
        elif self.config.moe_strategy == 'attention':
            self.attention_weights_layer = nn.Linear(self.text_dim * self.num_roles,
                                                     self.num_roles)  # 注意这里，输出维度为 num_roles

        fusion_input_dim = self.text_dim + config.hidden_dim if config.input_mode == "both" \
            else self.text_dim if config.input_mode == "text_only" \
            else config.hidden_dim

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1)
        )

        # 记录 gating 权重
        self.expert_weights_store = defaultdict(list)
        self.recorded_weights = self.expert_weights_store

    def forward(self,
                input_ids_list,
                attention_mask_list,
                structured_features,
                record_weights=False,
                sample_type=None):

        # -------- 文本特征 --------
        if self.config.input_mode == "struct_only":
            text_feat = torch.zeros(structured_features.size(0), self.text_dim, device=structured_features.device)
        else:
            feats = [
                self.text_encoder(ids, mask)
                for ids, mask in zip(input_ids_list, attention_mask_list)
            ]
            if self.num_roles == 1:
                text_feat = feats[0]
            elif self.config.moe_strategy == "gating":
                # MoE 门控网络聚合（原始逻辑）
                text_concat = torch.cat(feats, dim=1)
                avg_text_feat = torch.stack(feats, dim=0).mean(0)
                expert_outputs = torch.stack([expert(avg_text_feat) for expert in self.experts], dim=1)
                gate_weights = self.gate(text_concat)
                text_feat = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)
                if record_weights:
                    self._record_weights(gate_weights, sample_type)

            elif self.config.moe_strategy == "average":
                # Average Pooling（对角色嵌入聚合）
                text_feat = torch.stack(feats, dim=0).mean(dim=0)
                if record_weights:
                    avg_weights = torch.ones(text_feat.size(0), self.num_roles,
                                             device=text_feat.device) / self.num_roles
                    self._record_weights(avg_weights, sample_type)

            elif self.config.moe_strategy == "max":
                # Max Pooling（对角色嵌入聚合）
                text_feat, _ = torch.stack(feats, dim=0).max(dim=0)
                if record_weights:
                    # 对于max pooling，我们记录最大值对应的索引作为一种“权重”
                    # 这需要更复杂的逻辑，为了简单起见，可以暂时不记录，或记录一个占位符
                    pass

            elif self.config.moe_strategy == "attention":
                # Attention Pooling（对角色嵌入聚合）
                text_concat = torch.cat(feats, dim=1)
                attention_weights = F.softmax(self.attention_weights_layer(text_concat), dim=1)
                text_feat = torch.sum(attention_weights.unsqueeze(-1) * torch.stack(feats, dim=1), dim=1)
                if record_weights:
                    self._record_weights(attention_weights, sample_type)

                # elif self.config.moe_strategy == "dropout":
                #     # 使用 dropout 随机屏蔽专家输出
                #     mask = (torch.rand(expert_outputs.size(1), device=expert_outputs.device) > 0.5).float()
                #     mask = mask.unsqueeze(0).unsqueeze(-1)  # [1, E, 1]
                #     masked_expert_outputs = expert_outputs * mask
                #     # 避免全屏蔽的情况
                #     if mask.sum() == 0:
                #         mask[0, torch.randint(0, expert_outputs.size(1), (1,)), 0] = 1
                #         masked_expert_outputs = expert_outputs * mask
                #     text_feat = masked_expert_outputs.mean(dim=1)
                #     # 记录 dropout 权重
                #     if record_weights:
                #         self._record_weights(mask, sample_type)

                else:
                    raise ValueError(f"Unknown moe_strategy: {self.config.moe_strategy}")

        # -------- 结构化特征 --------
        if self.config.input_mode == "text_only":
            combined = text_feat
        elif self.config.input_mode == "struct_only":
            struct_emb = self.structured_mlp(structured_features)
            combined = struct_emb
        else:  # both
            struct_emb = self.structured_mlp(structured_features)
            combined = torch.cat([text_feat, struct_emb], dim=1)

        outputs = self.fusion(combined)
        return outputs

    def _record_weights(self, gate_weights, sample_type):
        # 简化记录逻辑，确保即使没有传入 sample_type 也能记录
        if sample_type is None:
            # 使用一个默认类别来记录
            sample_type = 'all_samples'
            self.expert_weights_store[sample_type].extend(gate_weights.cpu().detach().numpy())
        elif isinstance(sample_type, list):
            weights = gate_weights.cpu().detach().numpy()
            # 获取当前子批次的实际大小
            current_batch_size = weights.shape[0]
            # 根据当前子批次大小切片 sample_type 列表
            sample_type_slice = sample_type[:current_batch_size]
            for i, stype in enumerate(sample_type_slice):
                if stype is not None:
                    self.expert_weights_store[stype].append(weights[i])
        # 单样本处理
        else:
            if sample_type is not None:
                self.expert_weights_store[sample_type].extend(gate_weights.cpu().detach().numpy())

    def print_weight_stats(self):
        for sample_type, weights_list in self.expert_weights_store.items():
            if not weights_list:
                continue
            weights = np.array(weights_list)
            avg_weights = weights.mean(axis=0)
            print(f"\nAverage gating weights for sample type '{sample_type}':")
            for i, avg in enumerate(avg_weights):
                print(f"Expert {i}: {avg:.4f}")
            print(f"Most active expert: Expert {np.argmax(avg_weights)}")

    def plot_weight_distribution(self, save_path):
        plt.figure(figsize=(12, 6))
        bar_width = 0.25
        sample_types = list(self.expert_weights_store.keys())

        for i, sample_type in enumerate(sample_types):
            weights_list = self.expert_weights_store[sample_type]
            if not weights_list:
                continue
            weights = np.array(weights_list)
            avg_weights = weights.mean(axis=0)
            plt.bar(
                np.arange(self.num_experts) + i * bar_width,
                avg_weights,
                width=bar_width,
                label=sample_type
            )

        plt.xlabel("Expert Index")
        plt.ylabel("Average Gating Weight")
        plt.title("Expert Weight Distribution by Sample Type")
        plt.xticks(
            np.arange(self.num_experts) + bar_width * (len(sample_types) - 1) / 2,
            [f"Expert {i}" for i in range(self.num_experts)]
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()