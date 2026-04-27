import math

import torch
import torch.nn as nn

from data import BOS_IDX, PAD_IDX

EMBEDDING_LENGTH = 129      # ASCII + 特殊符号
OUTPUT_LENGTH = 10          # 输出序列长度, yyyy-mm-dd

class PositionalEncoding(nn.Module):
    """
    位置编码，让模型知道token在序列中的位置
    """
    def __init__(self, d_model: int, max_len:int=5000, dropout:float=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # pe: [max_len, d_models]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)     # [max_len, 1]
        # 偶数维度用sin， 奇数维度用cos
        # div_term = (1/10000)^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # unsqueeze(dim) 在指定维度插入一个大小为1的新维度，通常用于适配数据格式要求，与squeeze作用相反
        pe = pe.unsqueeze(1)        # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:x.size(1), 0, :].unsqueeze(0)
        # 在此处做正则化是为了让模型对某个词恰好在某个特定位置的组合不过于敏感，防止过拟合
        return self.dropout(x)

class AttentionModel(nn.Module):
    """
    纯注意力版 Seq2Seq 日期生成模型。
    编码器：嵌入 + 位置编码 + 自注意力 + 前馈
    解码器：嵌入 + 位置编码 + 因果自注意力 + 交叉注意力 + 前馈
    训练时并行一次性输出所有位置，推理时自回归逐词生成。
    """
    def __init__(self,
                 d_model: int=128,
                 nhead: int=2,
                 num_encoder_layers: int=2,
                 num_decoder_layers: int=2,
                 dim_feedforward: int=256,
                 dropout=0.1):
        super(AttentionModel, self).__init__()

        self.d_model = d_model

        # 输入与输出嵌入
        self.src_embedding = nn.Embedding(EMBEDDING_LENGTH, d_model, padding_idx=PAD_IDX)
        self.tgt_embedding = nn.Embedding(EMBEDDING_LENGTH, d_model, padding_idx=PAD_IDX)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        self.pos_decoder = PositionalEncoding(d_model, dropout=dropout)

        # 编码器，包含 自注意力+前馈全连接+残差+归一化
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        # 关闭 nested tensor 快路径，避免当前 PyTorch/CUDA 组合在推理时走到不稳定实现
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_encoder_layers,
            enable_nested_tensor=False,
        )

        # 解码器，包含 因果自注意力+交叉注意力+前馈+残差+归一化
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        # 输出映射
        self.output_layer = nn.Linear(d_model, EMBEDDING_LENGTH)
        # 预生成因果掩码，该方法即在类中创建一个名为causal_mask的常量
        # 它的值即大小为OUTPUT_LENGTH的方阵，其中上三角（不包括对角线）为-inf，其余值为0
        self.register_buffer('causal_mask', nn.Transformer.generate_square_subsequent_mask(OUTPUT_LENGTH))

    def encode(self, src: torch.Tensor):
        # 降低元嵌入向量(初始为1/d_model)与位置编码(约为0.5)的方差差距,避免词与词的语义差别成为噪声，淹没在位置信息波动中
        src_padding_mask = (src == PAD_IDX)

        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        memory = self.encoder(x, src_key_padding_mask=src_padding_mask)
        return memory, src_padding_mask

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_padding_mask) -> torch.Tensor:
        """
        训练时一次性解码整个目标序列
        :param src_padding_mask:
        :param tgt: 目标序列 [batch, tgt_len]
        :param memory: 编码器输出
        :return: 解码输出
        """
        # tgt: [src, seq_len, d_model]
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_decoder(x)

        tgt_mask = self.causal_mask[:tgt.size(1), :tgt.size(1)]

        output = self.decoder(x, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_padding_mask)

        return output

    def generate(self, src: torch.Tensor) -> torch.Tensor:
        memory, src_padding_mask = self.encode(src)
        batch = src.size(0)
        device = src.device

        # 从专门的起始符开始自回归生成
        ys = torch.full((batch, 1), BOS_IDX, dtype=torch.long, device=device)

        for _ in range(OUTPUT_LENGTH):
            decoder_output = self.decode(ys, memory, src_padding_mask)
            next_logits = self.output_layer(decoder_output[:, -1:, :])
            next_token = next_logits.argmax(-1)
            ys = torch.cat([ys, next_token], dim=1)

        return ys[:, 1:]

    def forward(self, src: torch.Tensor, tgt: torch.Tensor=None) -> torch.Tensor:
        """
        训练模式：tgt是完整的目标序列
        推理模式：tgt为None
        """
        if tgt is not None:
            memory, src_padding_mask = self.encode(src)
            decoder_output = self.decode(tgt, memory, src_padding_mask)
            logits = self.output_layer(decoder_output)
            return logits
        else:
            return self.generate(src)






















