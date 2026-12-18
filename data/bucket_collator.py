import bisect
import torch

# Các mốc kích thước tĩnh (Static Buckets) tính theo số frame Mel (10ms/frame) và số token
MEL_FRAME_BUCKETS = [500, 1000, 1500, 2000]   # Tương ứng 5s, 10s, 15s, 20s
TOKEN_LEN_BUCKETS = [32, 64, 96, 128]


def snap_to_bucket(length: int, buckets: list[int]) -> int:
    idx = bisect.bisect_left(buckets, length)
    return buckets[idx] if idx < len(buckets) else buckets[-1]


class StaticBucketCollator:
    """Đệm batch về kích thước tĩnh cố định để tránh XLA recompilation trên TPU."""

    def __init__(self, n_mels: int = 128, pad_token_id: int = 0):
        self.n_mels = n_mels
        self.pad_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_mel_raw = max(item["mel"].shape[0] for item in batch)
        max_tok_raw = max(item["token_ids"].shape[0] for item in batch)

        target_mel_len = snap_to_bucket(max_mel_raw, MEL_FRAME_BUCKETS)
        target_tok_len = snap_to_bucket(max_tok_raw, TOKEN_LEN_BUCKETS)
        bsz = len(batch)

        mels = torch.zeros((bsz, target_mel_len, self.n_mels), dtype=torch.float32)
        mel_lengths = torch.zeros((bsz,), dtype=torch.long)

        # Nhãn cho đầu ra chính và 3 thành phần Âm tiết Việt (Âm đầu - Vần - Thanh)
        token_ids = torch.full((bsz, target_tok_len), self.pad_id, dtype=torch.long)
        onset_ids = torch.full((bsz, target_tok_len), self.pad_id, dtype=torch.long)
        rhyme_ids = torch.full((bsz, target_tok_len), self.pad_id, dtype=torch.long)
        tone_ids = torch.full((bsz, target_tok_len), self.pad_id, dtype=torch.long)
        target_lengths = torch.zeros((bsz,), dtype=torch.long)

        for i, item in enumerate(batch):
            m_len = min(item["mel"].shape[0], target_mel_len)
            t_len = min(item["token_ids"].shape[0], target_tok_len)

            mels[i, :m_len] = item["mel"][:m_len]
            mel_lengths[i] = m_len

            token_ids[i, :t_len] = item["token_ids"][:t_len]
            onset_ids[i, :t_len] = item["onset_ids"][:t_len]
            rhyme_ids[i, :t_len] = item["rhyme_ids"][:t_len]
            tone_ids[i, :t_len] = item["tone_ids"][:t_len]
            target_lengths[i] = t_len

        return {
            "mels": mels,
            "mel_lengths": mel_lengths,
            "token_ids": token_ids,
            "onset_ids": onset_ids,
            "rhyme_ids": rhyme_ids,
            "tone_ids": tone_ids,
            "target_lengths": target_lengths,
        }