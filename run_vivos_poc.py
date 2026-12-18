import argparse
import os
import time
import torch
import torchaudio
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from data.bucket_collator import StaticBucketCollator
from data.vi_syllable_parser import VietnameseSyllableTokenizer
from models.vi_trunk import ViModASRTrunk
from train_stateless import compute_multitask_ctc_loss, save_and_push_to_hub


class VivosMelDataset(Dataset):
    def __init__(self, hf_split, tokenizer: VietnameseSyllableTokenizer, target_sr: int = 16000):
        self.ds = hf_split
        self.tokenizer = tokenizer
        self.target_sr = target_sr
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr,
            n_fft=400,       # 25ms @ 16kHz
            hop_length=160,  # 10ms @ 16kHz -> khớp MEL_FRAME_BUCKETS
            n_mels=128,
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        row = self.ds[idx]
        audio = row["audio"]
        wav = torch.tensor(audio["array"], dtype=torch.float32)
        sr = int(audio["sampling_rate"])

        if wav.ndim > 1:
            wav = wav.mean(dim=0)
        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, self.target_sr).squeeze(0)

        # Log-Mel chuẩn hóa nhẹ theo mẫu
        mel = self.mel_transform(wav).transpose(0, 1)  # (T, 128)
        mel = torch.log(mel.clamp(min=1e-6))
        mel = (mel - mel.mean()) / (mel.std() + 1e-5)

        text = row.get("sentence") or row.get("text") or ""
        enc = self.tokenizer.encode(text)

        return {
            "mel": mel,
            "token_ids": torch.tensor(enc["token_ids"], dtype=torch.long),
            "onset_ids": torch.tensor(enc["onset_ids"], dtype=torch.long),
            "rhyme_ids": torch.tensor(enc["rhyme_ids"], dtype=torch.long),
            "tone_ids": torch.tensor(enc["tone_ids"], dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", default="artifacts/vocab_vivos.json")
    parser.add_argument("--hf-repo", default="")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--save-every-min", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = chạy hết 1 epoch")
    args = parser.parse_args()

    accelerator = Accelerator(gradient_accumulation_steps=2)
    tokenizer = VietnameseSyllableTokenizer.load_vocab(args.vocab, freeze_after_load=True)

    raw_ds = load_dataset("vivos", split="train")
    dataset = VivosMelDataset(raw_ds, tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=StaticBucketCollator(n_mels=128, pad_token_id=0),
    )

    model = ViModASRTrunk(
        vocab_size=len(tokenizer.syl_to_id),
        n_rhymes=len(tokenizer.rhyme_to_id) - 1,
        n_onsets=len(tokenizer.onset_to_id) - 1,
        n_tones=7,
        d_model=512,
        n_layers=16,
        aux_layer_idx=8,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    model.train()
    running_loss = torch.zeros(1, device=accelerator.device)
    last_save = time.time()
    step = 0

    for batch in loader:
        with accelerator.accumulate(model):
            outputs = model(batch["mels"], batch["mel_lengths"])
            loss = compute_multitask_ctc_loss(outputs, batch, aux_weight=args.aux_weight)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            step += 1
            running_loss += loss.detach()
            if step % 25 == 0:
                avg = accelerator.gather(running_loss).mean().item() / 25
                accelerator.print(f"Step {step} | loss={avg:.4f}")
                running_loss.zero_()

            if args.hf_repo and (time.time() - last_save) / 60.0 >= args.save_every_min:
                save_and_push_to_hub(accelerator, args.hf_repo, "./ckpt_vivos", step)
                last_save = time.time()

            if args.max_steps and step >= args.max_steps:
                break

    if args.hf_repo:
        save_and_push_to_hub(accelerator, args.hf_repo, "./ckpt_vivos", step)
    accelerator.print(f"Done 1 epoch PoC at step {step}.")


if __name__ == "__main__":
    main()