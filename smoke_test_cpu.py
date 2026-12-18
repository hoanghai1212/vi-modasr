import torch
from torch.utils.data import DataLoader

from data.bucket_collator import StaticBucketCollator
from data.vi_syllable_parser import VietnameseSyllableTokenizer
from models.vi_trunk import ViModASRTrunk
from train_stateless import compute_multitask_ctc_loss


def main():
    tokenizer = VietnameseSyllableTokenizer()
    sentences = [
        "Căn cứ Khoản 2 Điều 15 Luật Đất đai",
        "Chính phủ ban hành Nghị định về deploy API",
        "Nghị quyết số 01 của Quốc hội khóa XV",
        "Khiếu nại hành chính được giải quyết theo quy định",
    ]

    dataset = []
    for i, sent in enumerate(sentences):
        encoded = tokenizer.encode(sent)
        dataset.append({
            "mel": torch.randn(420 + i * 180, 128),  # phủ nhiều bucket 500/1000
            "token_ids": torch.tensor(encoded["token_ids"], dtype=torch.long),
            "onset_ids": torch.tensor(encoded["onset_ids"], dtype=torch.long),
            "rhyme_ids": torch.tensor(encoded["rhyme_ids"], dtype=torch.long),
            "tone_ids": torch.tensor(encoded["tone_ids"], dtype=torch.long),
        })

    loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=StaticBucketCollator(n_mels=128, pad_token_id=0),
    )

    model = ViModASRTrunk(d_model=256, n_layers=4, aux_layer_idx=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    model.train()
    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad()
        outputs = model(batch["mels"], batch["mel_lengths"])
        loss = compute_multitask_ctc_loss(outputs, batch, aux_weight=0.3)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss), f"Loss không hữu hạn ở step {step}: {loss}"
        print(f"[OK] Step {step} | mel={tuple(batch['mels'].shape)} | loss={loss.item():.4f}")


if __name__ == "__main__":
    main()