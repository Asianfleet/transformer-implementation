import torch
import torch.nn as nn
from layer import Encoder, Decoder

class Transformer(nn.Module):
    def __init__(
        self, 
        src_vocab, 
        tgt_vocab, 
        d_model=512, 
        n_heads=8, 
        n_encoder=6, 
        n_decoder=6,
        ffn_hidden=2048,
        dropout=0.1,
        max_len=5000,
        device="cuda"
    ) -> None:
        super().__init__()

        self.encoder = Encoder(
            src_vocab, d_model, n_heads, n_encoder, ffn_hidden, dropout, max_len, device
        )
        self.decoder = Decoder(
            tgt_vocab, d_model, n_heads, n_decoder, ffn_hidden, dropout, max_len, device
        )

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, enc_mask=None):
        encoder_output = self.encoder(src, src_mask)
        decoder_output = self.decoder(tgt, encoder_output, tgt_mask, enc_mask)
        return decoder_output

def generate_mask(size):
    # torch.triu: 生成上三角矩阵（不含对角线）
    mask = torch.triu(torch.ones(size,size), diagonal=1).bool()
    return mask == 0

if __name__ == "__main__":

    src_vocab = 10000
    tgt_vocab = 10000

    model = Transformer(src_vocab, tgt_vocab)
    # 将模型移动到CUDA设备
    model = model.to("cuda")
    
    # 创建输入数据并移动到CUDA设备
    src = torch.randint(0, src_vocab, (32, 10)).to("cuda")
    tgt = torch.randint(0, tgt_vocab, (32, 20)).to("cuda")

    tgt_mask = generate_mask(tgt.size(1)).to(tgt.device)
    out = model(src, tgt, tgt_mask = tgt_mask)
    print(out.shape)