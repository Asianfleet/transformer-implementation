import torch
import torch.nn as nn
from torch.types import Tensor

class LayerNorm(nn.Module):
    """
    层归一化（Layer Normalization）实现
    
    层归一化是一种用于深度神经网络的正则化技术，与批归一化不同，
    它在每个样本的特征维度上进行归一化，而不是在批次维度上。
    
    数学公式：
        y = γ * (x - μ) / √(σ² + ε) + β
    
    其中：
        x: 输入张量
        μ: 特征维度的均值
        σ²: 特征维度的方差
        γ: 缩放参数（可学习）
        β: 偏移参数（可学习）
        ε: 防止除零的小常数
    
    特点：
        - 对批次大小不敏感，适合变长序列
        - 在Transformer架构中广泛使用
        - 稳定训练过程，加速收敛
    """
    
    def __init__(self, d_model, eps=1e-12) -> None:
        """
        初始化层归一化模块
        
        参数：
            d_model: int, 特征维度大小（隐藏层维度）
            eps: float, 防止除零的小常数，默认为1e-12
        """
        super().__init__()
        
        # 缩放参数γ，初始化为全1，形状为(d_model,)
        # 用于在归一化后重新缩放特征
        self.gamma = nn.Parameter(torch.ones(d_model))
        
        # 偏移参数β，初始化为全0，形状为(d_model,)
        # 用于在归一化后重新偏移特征
        self.beta = nn.Parameter(torch.zeros(d_model))
        
        # 防止方差计算时除零的小常数
        self.eps = eps

    def forward(self, x:Tensor):
        """
        前向传播计算
        
        参数：
            x: Tensor, 输入张量，形状为(batch_size, seq_len, d_model) 或其他包含特征维度的形状
        
        返回：
            Tensor: 归一化后的输出，形状与输入相同
        """
        # 计算最后一个维度（特征维度）的均值
        # keepdim=True保持维度以便广播
        mean = x.mean(-1, keepdim=True)
        
        # 计算最后一个维度（特征维度）的方差
        # unbiased=False使用有偏估计（除以n而不是n-1）
        # keepdim=True保持维度以便广播
        var = x.var(-1, unbiased=False, keepdim=True)
        
        # 标准化计算：(x - μ) / √(σ² + ε)
        # 减去均值，除以标准差（加上ε防止除零）
        out = (x - mean) / torch.sqrt(var + self.eps)
        
        # 应用缩放和偏移：γ * normalized + β
        # 恢复特征的表达能力和灵活性
        out = self.gamma*out + self.beta
        
        return out