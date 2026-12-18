import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableSubsampling8x(nn.Module):
    """Giảm chiều thời gian 8 lần kiểu FastConformer (10ms -> 80ms/frame) rất nhẹ VRAM."""

    def __init__(self, n_mels: int = 128, d_model: int = 512):
        super().__init__()
        ch = 256
        self.conv = nn.Sequential(
            nn.Conv2d(1, ch, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            # Depthwise + Pointwise stride 2 (x4)
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=1),
            nn.SiLU(),
            # Depthwise + Pointwise stride 2 (x8)
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=1),
            nn.SiLU(),
        )
        out_freq = ((n_mels + 1) // 2 + 1) // 2
        out_freq = (out_freq + 1) // 2
        self.out_proj = nn.Linear(ch * out_freq, d_model)

    def forward(self, mels: torch.Tensor, mel_lengths: torch.Tensor):
        # mels: (B, T, F) -> (B, 1, T, F)
        x = self.conv(mels.unsqueeze(1))
        b, c, t_sub, f_sub = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(b, t_sub, c * f_sub)
        x = self.out_proj(x)
        sub_lengths = ((mel_lengths + 1) // 2 + 1) // 2
        sub_lengths = (sub_lengths + 1) // 2
        return x, sub_lengths


class SyllabicSelfConditionedHead(nn.Module):
    """
    Nhánh phụ Cấu trúc Âm tiết Tiếng Việt gắn ở tầng giữa Encoder:
    Dự đoán Vần (Rhyme) trước -> dùng xác suất Vần + Âm học suy ra Âm đầu & Thanh điệu,
    đồng thời bơm ngược thông tin Vần vào các tầng Encoder phía sau.
    """

    def __init__(self, d_model: int, n_rhymes: int, n_onsets: int, n_tones: int = 7):
        super().__init__()
        # +1 slot cho blank token (id = 0) của CTC
        self.rhyme_head = nn.Linear(d_model, n_rhymes + 1)
        self.rhyme_cond_proj = nn.Linear(n_rhymes + 1, d_model, bias=False)

        self.onset_head = nn.Linear(d_model, n_onsets + 1)
        self.tone_head = nn.Linear(d_model, n_tones + 1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hidden: torch.Tensor):
        rhyme_logits = self.rhyme_head(hidden)
        rhyme_probs = F.softmax(rhyme_logits, dim=-1)

        # Điều kiện hóa biểu diễn âm học bằng phân phối Vần vừa nhận diện
        conditioned = self.norm(hidden + self.rhyme_cond_proj(rhyme_probs))
        onset_logits = self.onset_head(conditioned)
        tone_logits = self.tone_head(conditioned)

        return conditioned, {
            "rhyme_log_probs": F.log_softmax(rhyme_logits, dim=-1),
            "onset_log_probs": F.log_softmax(onset_logits, dim=-1),
            "tone_log_probs": F.log_softmax(tone_logits, dim=-1),
        }


class ChunkedConformerLayer(nn.Module):
    """Khối Conformer rút gọn dùng SDPA chuẩn và mặt nạ Chunk cố định tương thích XLA."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, conv_kernel: int = 15):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        self.conv_mod = nn.Sequential(
            nn.LayerNorm(d_model),
        )
        self.dw_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(
                d_model, d_model, kernel_size=conv_kernel,
                padding=conv_kernel // 2, groups=d_model
            ),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor):
        x = x + 0.5 * self.ff1(x)

        b, t, d = x.shape
        qkv = self.qkv(self.norm_attn(x)).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, t, d))

        conv_in = self.conv_mod(x).transpose(1, 2)
        x = x + self.dw_conv(conv_in).transpose(1, 2)

        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


def build_chunk_mask(
    seq_len: int, lengths: torch.Tensor, chunk_size: int = 32, left_chunks: int = 2
) -> torch.Tensor:
    """Tạo mặt nạ chunk có ngữ cảnh trái bằng phép toán tensor tĩnh (không dùng if/for động)."""
    device = lengths.device
    idx = torch.arange(seq_len, device=device)
    chunk_id = idx // chunk_size

    # Cho phép nhìn trong cùng chunk hiện tại và N chunk liền trước bên trái
    diff = chunk_id.unsqueeze(1) - chunk_id.unsqueeze(0)  # (T, T)
    chunk_valid = (diff >= 0) & (diff <= left_chunks)

    pad_valid = idx.unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    mask = (chunk_valid.unsqueeze(0) & pad_valid.unsqueeze(1)) | eye
    return mask.unsqueeze(1)  # (B, 1, T, T)


class ViModASRTrunk(nn.Module):
    def __init__(
        self,
        vocab_size: int = 9000,
        n_rhymes: int = 180,
        n_onsets: int = 25,
        n_tones: int = 7,
        d_model: int = 512,
        n_layers: int = 16,
        aux_layer_idx: int = 8,
    ):
        super().__init__()
        self.aux_layer_idx = aux_layer_idx
        self.subsample = DepthwiseSeparableSubsampling8x(n_mels=128, d_model=d_model)
        self.layers = nn.ModuleList([ChunkedConformerLayer(d_model) for _ in range(n_layers)])
        self.syllabic_aux = SyllabicSelfConditionedHead(d_model, n_rhymes, n_onsets, n_tones)
        self.main_ctc_head = nn.Linear(d_model, vocab_size)

    def forward(self, mels: torch.Tensor, mel_lengths: torch.Tensor):
        x, enc_lengths = self.subsample(mels, mel_lengths)
        attn_mask = build_chunk_mask(x.shape[1], enc_lengths)

        aux_outputs = None
        for idx, layer in enumerate(self.layers):
            x = layer(x, attn_mask)
            if idx + 1 == self.aux_layer_idx:
                x, aux_outputs = self.syllabic_aux(x)

        main_log_probs = F.log_softmax(self.main_ctc_head(x), dim=-1)
        return {
            "encoder_out": x,
            "encoder_lengths": enc_lengths,
            "main_log_probs": main_log_probs,
            "aux": aux_outputs,
        }