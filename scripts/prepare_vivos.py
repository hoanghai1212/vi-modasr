# scripts/prepare_vivos.py
import argparse
import tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from data.vi_syllable_parser import VietnameseSyllableTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dl-dir", default="/tmp/vivos_dl")
    parser.add_argument("--out-dir", default="/tmp/vivos_extracted")
    parser.add_argument("--vocab-out", default="artifacts/vocab_vivos.json")
    parser.add_argument("--vocab-size", type=int, default=9000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    train_prompts = out_dir / "vivos" / "train" / "prompts.txt"

    if not train_prompts.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        tar_path = Path(
            hf_hub_download(
                repo_id="vivos",
                filename="data/vivos.tar.gz",
                repo_type="dataset",
                local_dir=args.dl_dir,
            )
        )
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(out_dir, filter="data")
        print(f"Đã tải và giải nén VIVOS vào {out_dir}")
    else:
        print(f"VIVOS đã có sẵn tại {out_dir}, bỏ qua bước tải.")

    vocab_path = Path(args.vocab_out)
    if vocab_path.exists():
        print(f"Đã có sẵn {vocab_path}, giữ nguyên bảng ID cố định.")
        return

    tok = VietnameseSyllableTokenizer(vocab_size=args.vocab_size)
    lines_seen = 0
    for line in train_prompts.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            tok.encode(parts[1])
            lines_seen += 1

    tok.freeze()
    tok.save_vocab(vocab_path)
    print(
        f"Đã tạo {vocab_path} | lines={lines_seen} | syl={len(tok.syl_to_id)} "
        f"| onset={len(tok.onset_to_id)} | rhyme={len(tok.rhyme_to_id)}"
    )


if __name__ == "__main__":
    main()