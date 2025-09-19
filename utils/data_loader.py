import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import sys
import os
# 获取项目根目录
current_script = os.path.abspath(__file__)  # /home/zhongchuhan/credit_risk/moe/train.py
moe_dir = os.path.dirname(current_script)   # /home/zhongchuhan/credit_risk/moe
project_root = os.path.dirname(moe_dir)     # /home/zhongchuhan/credit_risk
sys.path.insert(0, project_root)
from utils.woe_encoder import WOEEncoder


class CreditDataset(Dataset):
    def __init__(self, texts=None, structured_features=None, labels=None, tokenizer=None, max_length=512):
        """
        支持多种输入模式的多模态 Dataset（升级版）

        Args:
            texts: 列表，元素可为字符串（单文本）或元组（多角色文本），可为 None
            structured_features: 结构化特征数组
            labels: 标签数组
            tokenizer: HuggingFace tokenizer
            max_length: 文本最大长度
        """
        self.texts = texts
        self.structured_features = structured_features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 标记输入模式
        self.has_text = texts is not None
        self.has_structured = structured_features is not None

        if not (self.has_text or self.has_structured):
            raise ValueError("至少提供 texts 或 structured_features 之一")

        if self.has_text and tokenizer is None:
            raise ValueError("使用文本时必须提供 tokenizer")

    def __len__(self):
        if self.has_text:
            return len(self.texts)
        else:
            return len(self.structured_features)

    def _encode_text(self, text):
        """统一编码单个文本或文本元组"""
        if isinstance(text, str):
            # 单文本
            encoded = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_token_type_ids=False,
                return_tensors=None  # 返回 dict，非 tensor
            )
            return {
                'input_ids': torch.tensor(encoded['input_ids'], dtype=torch.long),
                'attention_mask': torch.tensor(encoded['attention_mask'], dtype=torch.long)
            }
        elif isinstance(text, (tuple, list)):
            # 多角色文本，如 (text1, text2, ..., textR)
            result = {}
            for i, t in enumerate(text):
                encoded = self.tokenizer(
                    t,
                    add_special_tokens=True,
                    max_length=self.max_length,
                    padding='max_length',
                    truncation=True,
                    return_attention_mask=True,
                    return_token_type_ids=False,
                    return_tensors=None
                )
                result[f'input_ids{i+1}'] = torch.tensor(encoded['input_ids'], dtype=torch.long)
                result[f'attention_mask{i+1}'] = torch.tensor(encoded['attention_mask'], dtype=torch.long)
            return result
        else:
            raise ValueError("文本格式不支持，应为 str 或 tuple/list")

    def __getitem__(self, idx):
        encoding = {}

        if self.has_text:
            text = self.texts[idx]
            encoded = self._encode_text(text)
            encoding.update(encoded)
        else:
            # 无文本时返回空 tensor（占位）
            encoding['input_ids'] = torch.empty(0, dtype=torch.long)
            encoding['attention_mask'] = torch.empty(0, dtype=torch.long)

        if self.has_structured:
            structured = torch.tensor(self.structured_features[idx], dtype=torch.float32)
        else:
            structured = torch.empty(0, dtype=torch.float32)

        label = torch.tensor(self.labels[idx], dtype=torch.float32) if self.labels is not None else torch.tensor(0.0)

        return {
            **encoding,
            'structured_features': structured,
            'labels': label
        }


def load_data(config):
    """加载并预处理数据（修正：先 split，再在 train 上 fit imputer，避免信息泄漏）"""
    df = pd.read_csv(config.data_path, encoding='utf-8')

    # 定义结构化列（不在这里做全表 impute）
    structured_cols = config.structured_columns

    # -----------------------
    # 1) 先分割数据集（分层抽样），避免用整个 df 的统计量做填充
    # -----------------------
    # train_df, test_df = train_test_split(
    #     df, test_size=0.3, random_state=42, stratify=df[config.label_column]
    # )
    # val_df, test_df = train_test_split(
    #     test_df, test_size=0.33, random_state=42, stratify=test_df[config.label_column]
    # )

    # # 先划分出 30% 作为 val+test
    train_df, val_test_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df[config.label_column]
    )
    #
    # 再在这 30% 里面，划一半做 val，一半做 test
    val_df, test_df = train_test_split(
        val_test_df, test_size=0.5, random_state=42, stratify=val_test_df[config.label_column]
    )

    # -----------------------
    # 2) 根据 train 的 dtype 确定数值/分类列（以 train 的 dtype 为准）
    # -----------------------
    numeric_cols = train_df[structured_cols].select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols = train_df[structured_cols].select_dtypes(include=['object']).columns.tolist()

    # -----------------------
    # 3) 在 train 上 fit，然后 transform 到 val/test（避免泄露）
    # -----------------------
    # 数值型：用 train 的中位数 fit，然后 transform train/val/test
    if len(numeric_cols) > 0:
        imputer_numeric = SimpleImputer(strategy='median')
        train_df.loc[:, numeric_cols] = imputer_numeric.fit_transform(train_df[numeric_cols])
        # 如果 val/test 某列完全不存在于它们（极少见），loc 会抛 KeyError，这里假设列全集在所有 split 中存在
        val_df.loc[:, numeric_cols] = imputer_numeric.transform(val_df[numeric_cols])
        test_df.loc[:, numeric_cols] = imputer_numeric.transform(test_df[numeric_cols])

    # 分类型：用 train 的常数 fit，然后 transform
    if len(categorical_cols) > 0:
        imputer_categorical = SimpleImputer(strategy='constant', fill_value='MISSING')
        train_df.loc[:, categorical_cols] = imputer_categorical.fit_transform(train_df[categorical_cols])
        val_df.loc[:, categorical_cols] = imputer_categorical.transform(val_df[categorical_cols])
        test_df.loc[:, categorical_cols] = imputer_categorical.transform(test_df[categorical_cols])

    return train_df, val_df, test_df



def prepare_dataloaders(config):
    """
    根据 config.input_mode 动态创建数据集
    支持: 'both', 'text_only', 'struct_only'
    """
    train_df, val_df, test_df = load_data(config)
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, use_fast=False)
    # tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, trust_remote_code=True)
    # 关键：设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to {tokenizer.eos_token}")


    # --- 处理结构化特征 ---
    woe_encoder = WOEEncoder()
    woe_encoder.fit(train_df[config.structured_columns], train_df[config.label_column])

    X_train_struct = woe_encoder.transform(train_df[config.structured_columns])
    X_val_struct = woe_encoder.transform(val_df[config.structured_columns])
    X_test_struct = woe_encoder.transform(test_df[config.structured_columns])

    # --- 构造文本输入 ---
    texts_train = texts_val = texts_test = None
    use_tokenizer = False

    if config.input_mode in ['both', 'text_only']:
        # 判断是否为多角色文本
        if hasattr(config, 'role_columns') and config.role_columns:
            # === 唯一必要改动：按 role_columns 长度动态打包 (t1, t2, ..., tR) ===
            texts_train = list(zip(*[train_df[c].astype(str) for c in config.role_columns]))
            texts_val   = list(zip(*[val_df[c].astype(str)   for c in config.role_columns]))
            texts_test  = list(zip(*[test_df[c].astype(str)  for c in config.role_columns]))
        else:
            # 单文本模式（保持不变）
            train_texts = train_df[config.text_column].astype(str).tolist()
            val_texts = val_df[config.text_column].astype(str).tolist()
            test_texts = test_df[config.text_column].astype(str).tolist()
            texts_train, texts_val, texts_test = train_texts, val_texts, test_texts

        use_tokenizer = True

    # --- 构造结构化特征 ---
    struct_train = struct_val = struct_test = None
    if config.input_mode in ['both', 'struct_only']:
        struct_train, struct_val, struct_test = X_train_struct, X_val_struct, X_test_struct

    # --- 创建 Dataset ---
    train_dataset = CreditDataset(
        texts=texts_train,
        structured_features=struct_train,
        labels=train_df[config.label_column].values,
        tokenizer=tokenizer if use_tokenizer else None,
        max_length=config.max_length
    )

    val_dataset = CreditDataset(
        texts=texts_val,
        structured_features=struct_val,
        labels=val_df[config.label_column].values,
        tokenizer=tokenizer if use_tokenizer else None,
        max_length=config.max_length
    )

    test_dataset = CreditDataset(
        texts=texts_test,
        structured_features=struct_test,
        labels=test_df[config.label_column].values,
        tokenizer=tokenizer if use_tokenizer else None,
        max_length=config.max_length
    )

    # --- 创建 DataLoader ---
    if config.use_weighted_sampler and config.input_mode != 'struct_only':
        class_counts = train_df[config.label_column].value_counts()
        weights = 1. / class_counts
        sample_weights = train_df[config.label_column].map(weights).values
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights))
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)

    val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)

    # --- 动态返回 ---
    if config.input_mode in ['both', 'text_only']:
        return train_loader, val_loader, test_loader, tokenizer
    else:
        return train_loader, val_loader, test_loader
