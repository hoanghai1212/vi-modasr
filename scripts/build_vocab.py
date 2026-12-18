import argparse
from datasets import load_dataset
from data.vi_syllable_parser import VietnameseSyllableTokenizer

CANDIDATE_REPOS = [
    "AILAB-VNU/vivos",
    "huu29/vivos",
    "vivos",
]


def load_vivos_split(dataset_arg: str, split: str):
    repos = [dataset_arg] if dataset_arg != "vivos" else CANDIDATE_REPOS
    last_err = None
    for repo in repos:
        try:
            return load_dataset(repo, split=split)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Không tải được VIVOS từ {repos}: {last_err}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="vivos")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default="artifacts/vocab_vivos.json")
    parser.add_argument("--vocab-size", type=int, default=9000)
    args = parser.parse_args()

    ds = load_vivos_split(args.dataset, args.split)
    tok = VietnameseSyllableTokenizer(vocab_size=args.vocab_size)

    for row in ds:
        text = row.get("sentence") or row.get("text") or row.get("transcription") or ""
        tok.encode(text)

    tok.freeze()
    tok.save_vocab(args.out)
    print(
        f"Saved {args.out} | syl={len(tok.syl_to_id)} "
        f"| onset={len(tok.onset_to_id)} | rhyme={len(tok.rhyme_to_id)}"
    )


if __name__ == "__main__":
    main()