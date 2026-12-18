import os
import time
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from huggingface_hub import HfApi, snapshot_download


def compute_multitask_ctc_loss(outputs: dict, batch: dict, aux_weight: float = 0.3) -> torch.Tensor:
    enc_lens = outputs["encoder_lengths"]
    tgt_lens = batch["target_lengths"]

    # Hàm F.ctc_loss yêu cầu định dạng (T, B, C)
    loss_main = F.ctc_loss(
        outputs["main_log_probs"].transpose(0, 1),
        batch["token_ids"], enc_lens, tgt_lens, blank=0, zero_infinity=True
    )

    aux = outputs["aux"]
    loss_rhyme = F.ctc_loss(
        aux["rhyme_log_probs"].transpose(0, 1),
        batch["rhyme_ids"], enc_lens, tgt_lens, blank=0, zero_infinity=True
    )
    loss_onset = F.ctc_loss(
        aux["onset_log_probs"].transpose(0, 1),
        batch["onset_ids"], enc_lens, tgt_lens, blank=0, zero_infinity=True
    )
    loss_tone = F.ctc_loss(
        aux["tone_log_probs"].transpose(0, 1),
        batch["tone_ids"], enc_lens, tgt_lens, blank=0, zero_infinity=True
    )

    loss_syllabic = (loss_rhyme + loss_onset + loss_tone) / 3.0
    return (1.0 - aux_weight) * loss_main + aux_weight * loss_syllabic


def maybe_resume_from_hub(accelerator: Accelerator, hf_repo_id: str, local_ckpt_dir: str) -> int:
    """Kéo checkpoint gần nhất từ Hugging Face Hub về khi mở phiên Kaggle/TPU mới."""
    if accelerator.is_main_process:
        try:
            snapshot_download(repo_id=hf_repo_id, local_dir=local_ckpt_dir, repo_type="model")
        except Exception as e:
            accelerator.print(f"Chưa có checkpoint trên Hub hoặc kho mới tạo: {e}")
    accelerator.wait_for_everyone()

    state_path = os.path.join(local_ckpt_dir, "latest_state")
    step_file = os.path.join(local_ckpt_dir, "step.txt")
    if os.path.exists(state_path) and os.path.exists(step_file):
        accelerator.load_state(state_path)
        with open(step_file, "r", encoding="utf-8") as f:
            last_step = int(f.read().strip())
        accelerator.print(f"Đã nối tiếp thành công từ bước {last_step}")
        return last_step
    return 0


def save_and_push_to_hub(
    accelerator: Accelerator, hf_repo_id: str, local_ckpt_dir: str, global_step: int
):
    """Lưu trọn bộ trạng thái (Model + Optimizer + Scheduler) và đẩy lên Hub."""
    accelerator.wait_for_everyone()
    state_path = os.path.join(local_ckpt_dir, "latest_state")
    accelerator.save_state(state_path)

    if accelerator.is_main_process:
        with open(os.path.join(local_ckpt_dir, "step.txt"), "w", encoding="utf-8") as f:
            f.write(str(global_step))
        api = HfApi()
        api.upload_folder(
            folder_path=local_ckpt_dir,
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message=f"Auto-checkpoint step {global_step}",
        )
    accelerator.wait_for_everyone()


def train_loop(model, dataloader, hf_repo_id: str, save_every_minutes: float = 35.0):
    # Truyền mixed_precision="fp16" trên Kaggle T4, hoặc "bf16" trên Google TPU qua CLI
    accelerator = Accelerator(gradient_accumulation_steps=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-4, total_steps=50_000, pct_start=0.1
    )

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    ckpt_dir = "./ckpt_cache"
    os.makedirs(ckpt_dir, exist_ok=True)
    global_step = maybe_resume_from_hub(accelerator, hf_repo_id, ckpt_dir)

    model.train()
    # Giữ biến cộng dồn trên thiết bị, tránh gọi .item() mỗi bước gây nghẽn XLA
    running_loss = torch.zeros(1, device=accelerator.device)
    last_save_time = time.time()
    log_every = 50

    for batch in dataloader:
        with accelerator.accumulate(model):
            outputs = model(batch["mels"], batch["mel_lengths"])
            loss = compute_multitask_ctc_loss(outputs, batch)
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            global_step += 1
            running_loss += loss.detach()

            if global_step % log_every == 0:
                avg_loss = accelerator.gather(running_loss).mean().item() / log_every
                accelerator.print(f"Step {global_step} | Loss: {avg_loss:.4f}")
                running_loss.zero_()

            elapsed_min = (time.time() - last_save_time) / 60.0
            if elapsed_min >= save_every_minutes:
                save_and_push_to_hub(accelerator, hf_repo_id, ckpt_dir, global_step)
                last_save_time = time.time()