import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from collections import Counter
import spacy
from tqdm import tqdm
import os
import warnings

from src.transformer import Transformer, generate_mask

# 设置环境变量来禁用symlinks警告
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
# 过滤掉UserWarning
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. 超参数和设备设置 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# 为了在笔记本上运行，我们使用较小的参数
D_MODEL = 256          # 模型维度
N_HEADS = 8            # 多头注意力头数
N_ENCODER_LAYERS = 3   # 编码器层数
N_DECODER_LAYERS = 3   # 解码器层数
FFN_HIDDEN = 512       # 前馈网络隐藏层维度
DROPOUT = 0.1          # Dropout比例
MAX_LEN = 5000         # Positional Encoding的最大长度

BATCH_SIZE = 32
LEARNING_RATE = 0.0001
EPOCHS = 2
MODEL_SAVE_PATH = 'model/transformer_model.pt'

# --- 2. 数据准备 ---

# 加载spacy分词器
try:
    spacy_de = spacy.load('de_core_news_sm')
    spacy_en = spacy.load('en_core_web_sm')
except IOError:
    print("Spacy models not found. Downloading...")
    os.system("python -m spacy download de_core_news_sm")
    os.system("python -m spacy download en_core_web_sm")
    spacy_de = spacy.load('de_core_news_sm')
    spacy_en = spacy.load('en_core_web_sm')

def tokenize_de(text):
    return [tok.text for tok in spacy_de.tokenizer(text)]

def tokenize_en(text):
    return [tok.text for tok in spacy_en.tokenizer(text)]

# 定义特殊符号和索引
UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX = 0, 1, 2, 3
special_symbols = ['<unk>', '<pad>', '<bos>', '<eos>']

# 简单的词汇表类
class Vocab:
    def __init__(self, counter, min_freq=2, specials=None):
        self.min_freq = min_freq
        self.specials = specials if specials else []
        self.itos = self.specials.copy()
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        
        # 添加频率大于min_freq的词
        for token, freq in counter.items():
            if freq >= min_freq and token not in self.stoi:
                self.itos.append(token)
                self.stoi[token] = len(self.itos) - 1
    
    def __len__(self):
        return len(self.itos)
    
    def __getitem__(self, token):
        return self.stoi.get(token, UNK_IDX)

# 构建词汇表
def build_vocabulary(tokenizer, data_iter, language):
    counter = Counter()
    for data_sample in data_iter:
        tokens = tokenizer(data_sample[language])
        counter.update(tokens)
    
    vocab = Vocab(counter, min_freq=2, specials=special_symbols)
    return vocab

# --- 3. 数据处理和DataLoader ---

def data_process(raw_data, de_vocab, en_vocab, tok_de, tok_en):
    data = []
    for item in raw_data:
        de_tensor = torch.tensor(
            [BOS_IDX] + [de_vocab[token] for token in tok_de(item['de'])] + [EOS_IDX],
            dtype=torch.long
        )
        en_tensor = torch.tensor(
            [BOS_IDX] + [en_vocab[token] for token in tok_en(item['en'])] + [EOS_IDX],
            dtype=torch.long
        )
        data.append((de_tensor, en_tensor))
    return data

# Collate function to pad sequences
def collate_fn(batch):
    src_batch, tgt_batch = [], []
    for src_sample, tgt_sample in batch:
        src_batch.append(src_sample)
        tgt_batch.append(tgt_sample)

    src_batch = pad_sequence(src_batch, padding_value=PAD_IDX, batch_first=True)
    tgt_batch = pad_sequence(tgt_batch, padding_value=PAD_IDX, batch_first=True)
    return src_batch, tgt_batch

# --- 4. 训练和评估函数 ---

def train_epoch(model, optimizer, criterion, train_loader):
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_loader, desc='Training')

    for src, tgt in progress_bar:
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)

        # 准备解码器输入和目标
        # 完整序列: <bos>...<eos>
        # 解码器输入不含完整序列中的<eos>
        tgt_input = tgt[:, :-1]
        # 目标输出不含完整序列中的<bos>
        tgt_out = tgt[:, 1:]

        # 创建掩码
        src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
        tgt_mask = (tgt_input != PAD_IDX).unsqueeze(1).unsqueeze(2) # [B, 1, 1, T]
        
        seq_len = tgt_input.size(1)
        look_ahead_mask = generate_mask(seq_len).to(DEVICE) # [T, T]
        tgt_mask = tgt_mask & look_ahead_mask # [B, 1, T, T]

        # 前向传播
        optimizer.zero_grad()
        output = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask, enc_mask=src_mask)

        # 计算损失
        loss = criterion(output.reshape(-1, output.shape[-1]), tgt_out.reshape(-1))
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

        optimizer.step()
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(train_loader)

def evaluate(model, criterion, val_loader):
    model.eval()
    total_loss = 0
    progress_bar = tqdm(val_loader, desc='Evaluating')

    with torch.no_grad():
        for src, tgt in progress_bar:
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)

            tgt_input = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)
            tgt_mask = (tgt_input != PAD_IDX).unsqueeze(1).unsqueeze(2)
            seq_len = tgt_input.size(1)
            look_ahead_mask = generate_mask(seq_len).to(DEVICE)
            tgt_mask = tgt_mask & look_ahead_mask
            
            output = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask, enc_mask=src_mask)
            
            loss = criterion(output.reshape(-1, output.shape[-1]), tgt_out.reshape(-1))
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

    return total_loss / len(val_loader)


# --- 5. 主程序 ---
def main():
    # 加载数据集
    print("Loading dataset...")
    # 使用wmt14数据集的小样本（只取前10000条）
    dataset = load_dataset("wmt14", "de-en")
    
    # 转换数据格式并只取一小部分
    def format_wmt(examples):
        return {
            'en': examples['translation']['en'],
            'de': examples['translation']['de']
        }
    
    # 只使用训练集的一小部分
    train_data = dataset['train'].select(range(min(10000, len(dataset['train']))))
    train_data = train_data.map(format_wmt, remove_columns=['translation'])
    
    # 分割训练和验证集
    train_val_split = train_data.train_test_split(test_size=0.1, seed=42)
    train_data = train_val_split['train']
    val_data = train_val_split['test']
    print(f"Loaded wmt14 dataset: {len(train_data)} training samples, {len(val_data)} validation samples")

    # 构建词汇表
    print("Building vocabularies...")
    de_vocab = build_vocabulary(tokenize_de, train_data, 'de')
    en_vocab = build_vocabulary(tokenize_en, train_data, 'en')
    SRC_VOCAB_SIZE = len(de_vocab)
    TGT_VOCAB_SIZE = len(en_vocab)
    print(f"Source (de) vocab size: {SRC_VOCAB_SIZE}")
    print(f"Target (en) vocab size: {TGT_VOCAB_SIZE}")


    # 创建DataLoader
    print("Processing data and creating DataLoaders...")
    train_processed = data_process(train_data, de_vocab, en_vocab, tokenize_de, tokenize_en)
    val_processed = data_process(val_data, de_vocab, en_vocab, tokenize_de, tokenize_en)

    train_loader = DataLoader(train_processed, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_processed, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    
    # 初始化模型
    print("Initializing model...")
    model = Transformer(
        src_vocab=SRC_VOCAB_SIZE,
        tgt_vocab=TGT_VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_encoder=N_ENCODER_LAYERS,
        n_decoder=N_DECODER_LAYERS,
        ffn_hidden=FFN_HIDDEN,
        dropout=DROPOUT,
        max_len=MAX_LEN,
        device=DEVICE
    ).to(DEVICE)
    
    # 初始化参数
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    
    best_val_loss = float('inf')
    
    print("Starting training...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, optimizer, criterion, train_loader)
        val_loss = evaluate(model, criterion, val_loader)
        
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    main()
