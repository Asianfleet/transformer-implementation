import torch
from torch._C import OutOfMemoryError
from torch.types import Tensor
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, dropout: float=0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)  # 对神经元进行随机失活防止过拟合
        self.softmax = nn.Softmax(dim=-1)   # 将得分转换成概率分布，在最后一个维度进行

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, mask=None):
        """ 
        模型输入 X 维度: (batch_size, seq_len, d_model)
        - batch_size: 一次送入模型的句子个数
        - seq_len: 一个句子的token数
        - d_model: embedding 的维度
        Q 的维度: (batch_size, heads, seq_len_q, d_k)
        K 的维度: (batch_size, heads, seq_len_k, d_k)
        V 的维度: (batch_size, heads, seq_len_v, d_v)

        一般情况下 seq_len_q = seq_len_k = seq_len_v = seq_len, 但在 decoder 的
        交叉注意力部分, K 和 V 来自 encoder, 而 Q 来自 decoder, 此时就不一定相同了

        一般 d_k = d_v

        mask: 掩码
        """
        
        d_k = Q.size(-1)
        # scores 的维度: (batch_size, heads, seq_len_q, seq_len_k)
        # 除以根号 d_k: 缩放，让梯度更稳定
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(d_k)
        if mask is not None:
            # mask == 0 处的 score 将被设置为负无穷
            scores = scores.masked_fill(mask==0, float('-inf'))

        attn = self.softmax(scores)     # scores 中的负无穷会变成 0
        attn = self.dropout(attn)       # 随机失活神经元
        # out 的维度: (batch_size, heads, seq_len_q, d_v)
        out = torch.matmul(attn, V)     # 计算 attention(Q,K,V) 的值

        return out, attn

class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1) -> None:
        super().__init__()

        # d_model: embedding 的维度
        # n_heads: 注意力头的个数，一般为 8
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        # 线性层映射
        self.W_q = nn.Linear(d_model, d_model)  # 将输入映射到 Q 向量
        self.W_k = nn.Linear(d_model, d_model)  # 将输入映射到 K 向量
        self.W_v = nn.Linear(d_model, d_model)  # 将输入映射到 V 向量

        self.fc = nn.Linear(d_model, d_model)   # 拼接后融合不同头的信息

        self.attention = SelfAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_q: Tensor, x_k: Tensor, x_v: Tensor, mask=None):
        batch_size = x_q.size(0)  # 获取批次大小

        # q 的维度: (batch_size, seq_len, d_model)
        # Q 的维度: 
        # (batch_size, seq_len, d_model) 
        # -> (batch_size, seq_len, n_heads, d_model // n_heads)
        # -> (batch_size, n_heads, seq_len, d_model // n_heads)


        Q = self.W_q(x_q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2)
        K = self.W_k(x_k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2)
        V = self.W_v(x_v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2)
        
        
        # 计算注意力
        # out 的维度: (batch_size, heads, seq_len_q, d_v)
        # attn 的维度: (batch_size, heads, seq_len_q, seq_len_k)
        out, attn = self.attention(Q, K, V, mask)
        # 将各个头的注意力进行拼接
        # out 的维度: 
        # (batch_size, heads, seq_len_q, d_v) 
        # -> (batch_size, seq_len_q, heads, d_v)
        # -> (batch_size, seq_len_q, d_model)
        out = out.transpose(1,2).contiguous().view(batch_size, -1, self.n_heads*self.d_k)
        out = self.fc(out)          # 拼接后融合各个头的信息
        out = self.dropout(out)     # 随机失活神经元

        return out, attn