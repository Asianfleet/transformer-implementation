"""
Transformer 编码器和解码器层实现

本文件包含Transformer模型的核心组件：
- EncoderLayer: Transformer编码器层
- DecoderLayer: Transformer解码器层

每个层都包含多头注意力机制、前馈网络和残差连接。
"""

import torch.nn as nn
from attention import MultiheadAttention
from norm import LayerNorm
from ffn import PositionwiseFeedForward
from embedding import TransformerEmbedding

class EncoderLayer(nn.Module):
    """
    Transformer编码器层
    
    实现标准的Transformer编码器层结构，包含：
    - 多头自注意力机制
    - 残差连接和层归一化
    - 前馈神经网络
    - Dropout正则化
    
    Args:
        d_model (int): 模型维度
        ffn_hidden (int): 前馈网络隐藏层维度
        n_heads (int): 注意力头数量
        dropout (float, optional): Dropout概率，默认为0.1
    """
    def __init__(self, d_model, ffn_hidden, n_heads, dropout=0.1) -> None:
        super().__init__()

        # 自注意力机制
        self.attention = MultiheadAttention(d_model, n_heads, dropout)
        # 注意力后的层归一化
        self.norm_attn = LayerNorm(d_model)
        # 注意力后的Dropout
        self.dropout_attn = nn.Dropout(dropout)
        # 前馈神经网络
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, dropout)
        # 前馈网络后的层归一化
        self.norm_ffn = LayerNorm(d_model)
        # 前馈网络后的Dropout
        self.dropout_ffn = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        前向传播过程
        
        Args:
            x (Tensor): 输入张量，形状为 [batch_size, seq_len, d_model]
            mask (Tensor, optional): 注意力掩码，形状为 [batch_size, seq_len, seq_len]
            
        Returns:
            Tensor: 编码后的输出，形状为 [batch_size, seq_len, d_model]
        """
        # 保存原始输入用于残差连接
        _x = x
        # 自注意力计算
        x, _ = self.attention(x, x, x, mask)
        # 应用Dropout
        x = self.dropout_attn(x)
        # 残差连接 + 层归一化
        x = self.norm_attn(_x+x)

        # 保存当前状态用于残差连接
        _x = x
        # 前馈网络计算
        x = self.ffn(x)
        # 应用Dropout
        x = self.dropout_ffn(x)
        # 残差连接 + 层归一化
        x = self.norm_ffn(_x+x)

        return x

class DecoderLayer(nn.Module):
    """
    Transformer解码器层
    
    实现标准的Transformer解码器层结构，包含：
    - 掩码多头自注意力机制
    - 编码器-解码器交叉注意力机制
    - 残差连接和层归一化
    - 前馈神经网络
    - Dropout正则化
    
    Args:
        d_model (int): 模型维度
        ffn_hidden (int): 前馈网络隐藏层维度
        n_heads (int): 注意力头数量
        dropout (float, optional): Dropout概率，默认为0.1
    """
    def __init__(self, d_model, ffn_hidden, n_heads, dropout=0.1) -> None:
        super().__init__()

        # 带有掩码的自注意力机制
        self.attention = MultiheadAttention(d_model, n_heads, dropout)
        # 自注意力后的层归一化
        self.norm_attn = LayerNorm(d_model)
        # 自注意力后的Dropout
        self.dropout_attn = nn.Dropout(dropout)
        # 编码器-解码器交叉注意力机制
        self.cross_attention = MultiheadAttention(d_model, n_heads, dropout)
        # 交叉注意力后的层归一化
        self.norm_cs = LayerNorm(d_model)
        # 交叉注意力后的Dropout
        self.dropout_cs = nn.Dropout(dropout)
        # 前馈神经网络
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, dropout)
        # 前馈网络后的层归一化
        self.norm_ffn = LayerNorm(d_model)
        # 前馈网络后的Dropout
        self.dropout_ffn = nn.Dropout(dropout)

    def forward(self, decoder_input, encoder_output, decoder_mask=None, encoder_mask=None):
        """
        前向传播过程
        
        Args:
            decoder_input (Tensor): 解码器输入张量，形状为 [batch_size, tgt_seq_len, d_model]
            encoder_output (Tensor): 编码器输出张量，形状为 [batch_size, src_seq_len, d_model]
            decoder_mask (Tensor, optional): 解码器自注意力掩码，防止看到未来信息
            encoder_mask (Tensor, optional): 编码器-解码器交叉注意力掩码
            
        Returns:
            Tensor: 解码后的输出，形状为 [batch_size, tgt_seq_len, d_model]
        """
        
        # 第一层：掩码自注意力 + 残差连接
        # 保存输入用于残差连接
        residual = decoder_input
        # 掩码自注意力计算
        decoder_input, _ = self.attention(decoder_input, decoder_input, decoder_input, decoder_mask)
        # 应用Dropout
        decoder_input = self.dropout_attn(decoder_input)
        # 残差连接 + 层归一化
        decoder_input = self.norm_attn(residual+decoder_input)

        # 第二层：编码器-解码器交叉注意力 + 残差连接
        # 保存当前状态用于残差连接
        residual = decoder_input
        # 交叉注意力计算（查询来自解码器，键值来自编码器）
        decoder_input, _ = self.cross_attention(decoder_input, encoder_output, encoder_output, encoder_mask)
        # 应用Dropout
        decoder_input = self.dropout_cs(decoder_input)
        # 残差连接 + 层归一化
        decoder_input = self.norm_cs(residual+decoder_input)

        # 第三层：前馈网络 + 残差连接
        # 保存当前状态用于残差连接
        residual = decoder_input
        # 前馈网络计算
        decoder_input = self.ffn(decoder_input)
        # 应用Dropout
        decoder_input = self.dropout_ffn(decoder_input)
        # 残差连接 + 层归一化
        decoder_input = self.norm_ffn(residual+decoder_input)

        return decoder_input

class Encoder(nn.Module):
    def __init__(
        self, 
        vocab_size, 
        d_model, 
        n_heads, 
        num_layers, 
        ffn_hidden, 
        dropout=0.1, 
        max_len=5000, 
        device="cuda"
    ) -> None:
        super().__init__()

        self.embedding = TransformerEmbedding(vocab_size, d_model, max_len, dropout, device)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, ffn_hidden, n_heads, dropout) for i in range(num_layers)
        ])

    def forward(self, x, mask=None):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask)

        return x

class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size, 
        d_model, 
        n_heads, 
        num_layers, 
        ffn_hidden, 
        dropout=0.1, 
        max_len=5000, 
        device="cuda"
    ) -> None:
        super().__init__()

        self.embedding = TransformerEmbedding(vocab_size, d_model, max_len, dropout, device)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, ffn_hidden, n_heads, dropout) for i in range(num_layers)
        ])
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x_dec, x_enc, dec_mask=None, enc_mask=None):
        x_dec = self.embedding(x_dec)

        for layer in self.layers:
            x_dec = layer(x_dec, x_enc, dec_mask, enc_mask)

        return self.fc(x_dec)





    