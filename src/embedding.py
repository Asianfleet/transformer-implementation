import torch
from torch import nn
import torch.nn.functional as F
import math

# Transformer 模型的嵌入层模块
# 包含词嵌入、位置编码和完整的Transformer嵌入实现

class TokenEmbedding(nn.Embedding):
    """
    词嵌入层，继承自PyTorch的nn.Embedding
    将词汇索引映射为密集向量表示
    
    参数:
        vocab_size: 词汇表大小
        d_model: 嵌入向量的维度
        device: 计算设备（CPU或GPU）
    """
    def __init__(self, vocab_size, d_model, device):
        # 调用父类构造函数，设置padding_idx=1表示索引1为填充标记
        super().__init__(vocab_size, d_model, padding_idx=1)
        # 将嵌入层移动到指定设备
        self.to(device)

class PositionalEmbedding(nn.Module):
    """
    位置编码层，使用正弦和余弦函数生成位置信息
    为序列中的每个位置生成唯一的编码向量
    
    参数:
        d_model: 嵌入向量的维度
        max_len: 最大序列长度
        device: 计算设备（CPU或GPU）
    """
    def __init__(self, d_model, max_len, device):
        super().__init__()
        # 初始化一个(max_len, d_model)的零矩阵作为位置编码
        self.encoding = torch.zeros(max_len, d_model, device=device)
        self.encoding.requires_grad = False # 位置编码不需要进行梯度反向传播
        
        # 创建位置索引 [0, 1, 2, ..., max_len-1]
        pos = torch.arange(0, max_len, device=device)
        pos = pos.float().unsqueeze(dim=1)  # 转换为列向量 (max_len, 1)
        
        # 创建维度索引，步长为2 [0, 2, 4, ..., d_model-2]
        _2i = torch.arange(0, d_model, step=2, device=device).float()
        
        # 使用正弦和余弦函数计算位置编码
        # 正弦函数用于偶数索引位置
        # 公式: PE(pos, 2i) = sin(pos / (10000^(2i/d_model)))
        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        
        # 余弦函数用于奇数索引位置  
        # 公式: PE(pos, 2i+1) = cos(pos / (10000^(2i/d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model))) 

    def forward(self, x):
        """
        前向传播，返回对应序列长度的位置编码
        
        参数:
            x: 输入张量，形状为(batch_size, seq_len)
        
        返回:
            位置编码张量，形状为(seq_len, d_model)
        """
        batch_size, seq_len = x.size()
        # 返回前seq_len个位置的位置编码
        return self.encoding[: seq_len, :]

class TransformerEmbedding(nn.Module):
    """
    Transformer的完整嵌入层，结合词嵌入和位置编码
    
    参数:
        vocab_size: 词汇表大小
        d_model: 嵌入向量的维度
        max_len: 最大序列长度
        drop_prob: dropout概率
        device: 计算设备
    """
    def __init__(self, vocab_size, d_model, max_len, drop_prob, device) -> None:
        super().__init__()
        # 词嵌入层
        self.token_emb = TokenEmbedding(vocab_size, d_model, device)
        # 位置编码层
        self.pos_emb = PositionalEmbedding(d_model, max_len, device)
        # dropout层，用于防止过拟合
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        """
        前向传播，计算词嵌入 + 位置编码，并应用dropout
        
        参数:
            x: 输入张量，形状为(batch_size, seq_len)，包含词汇索引
        
        返回:
            嵌入后的张量，形状为(batch_size, seq_len, d_model)
        """
        # 计算词嵌入: (batch_size, seq_len) -> (batch_size, seq_len, d_model)
        token_emb = self.token_emb(x)
        # 获取位置编码: (seq_len, d_model)
        pos_emb = self.pos_emb(x)
        
        # 词嵌入 + 位置编码，然后应用dropout
        return self.dropout(token_emb + pos_emb)