import re
import json
import unicodedata
from pathlib import Path
from dataclasses import dataclass

# Bảng ánh xạ nguyên âm có dấu -> (nguyên âm gốc, tone_id)
# tone_id: 0 = reserved/blank, 1 = ngang, 2 = sắc, 3 = huyền, 4 = hỏi, 5 = ngã, 6 = nặng
_TONE_MAP: dict[str, tuple[str, int]] = {
    "a": ("a", 1), "á": ("a", 2), "à": ("a", 3), "ả": ("a", 4), "ã": ("a", 5), "ạ": ("a", 6),
    "ă": ("ă", 1), "ắ": ("ă", 2), "ằ": ("ă", 3), "ẳ": ("ă", 4), "ẵ": ("ă", 5), "ặ": ("ă", 6),
    "â": ("â", 1), "ấ": ("â", 2), "ầ": ("â", 3), "ẩ": ("â", 4), "ẫ": ("â", 5), "ậ": ("â", 6),
    "e": ("e", 1), "é": ("e", 2), "è": ("e", 3), "ẻ": ("e", 4), "ẽ": ("e", 5), "ẹ": ("e", 6),
    "ê": ("ê", 1), "ế": ("ê", 2), "ề": ("ê", 3), "ể": ("ê", 4), "ễ": ("ê", 5), "ệ": ("ê", 6),
    "i": ("i", 1), "í": ("i", 2), "ì": ("i", 3), "ỉ": ("i", 4), "ĩ": ("i", 5), "ị": ("i", 6),
    "o": ("o", 1), "ó": ("o", 2), "ò": ("o", 3), "ỏ": ("o", 4), "õ": ("o", 5), "ọ": ("o", 6),
    "ô": ("ô", 1), "ố": ("ô", 2), "ồ": ("ô", 3), "ổ": ("ô", 4), "ỗ": ("ô", 5), "ộ": ("ô", 6),
    "ơ": ("ơ", 1), "ớ": ("ơ", 2), "ờ": ("ơ", 3), "ở": ("ơ", 4), "ỡ": ("ơ", 5), "ợ": ("ơ", 6),
    "u": ("u", 1), "ú": ("u", 2), "ù": ("u", 3), "ủ": ("u", 4), "ũ": ("u", 5), "ụ": ("u", 6),
    "ư": ("ư", 1), "ứ": ("ư", 2), "ừ": ("ư", 3), "ử": ("ư", 4), "ữ": ("ư", 5), "ự": ("ư", 6),
    "y": ("y", 1), "ý": ("y", 2), "ỳ": ("y", 3), "ỷ": ("y", 4), "ỹ": ("y", 5), "ỵ": ("y", 6),
}

_ONSETS = [
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
]

_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+", re.UNICODE)


@dataclass
class ParsedSyllable:
    raw: str
    onset: str
    rhyme: str
    tone: int
    is_vi_syllable: bool


def split_vi_syllable(token: str) -> ParsedSyllable:
    text = unicodedata.normalize("NFC", token.strip().lower())
    if not text:
        return ParsedSyllable(token, "<EMPTY>", "<EMPTY>", 0, False)

    # Xử lý trường hợp đặc biệt "gi" khi đứng trước nguyên âm (vd: gì, giữ, gia)
    tone = 1
    chars: list[str] = []
    for ch in text:
        if ch in _TONE_MAP:
            base, t = _TONE_MAP[ch]
            if t != 1:
                tone = t
            chars.append(base)
        else:
            chars.append(ch)
    plain = "".join(chars)

    onset = ""
    rest = plain
    if plain.startswith("gi") and len(plain) > 2 and plain[2] in _TONE_MAP:
        onset = "gi"
        rest = plain[2:]
    elif plain == "gi":
        onset = "gi"
        rest = "i"
    else:
        for cand in _ONSETS:
            if plain.startswith(cand) and len(plain) > len(cand):
                onset = cand
                rest = plain[len(cand):]
                break

    # Kiểm tra thô xem phần còn lại có phải vần tiếng Việt hợp lệ không
    has_vowel = any(c in "aăâeêioôơuưy" for c in rest)
    is_vi = bool(rest) and has_vowel and re.fullmatch(r"[aăâeêioôơuưy]{1,3}[ptckmn]?[gh]?", rest) is not None
    if not is_vi:
        return ParsedSyllable(token, "<UNK>", plain, 0, False)

    return ParsedSyllable(token, onset or "<ZERO>", rest, tone, True)


class VietnameseSyllableTokenizer:
    """
    Tokenizer lai tối giản cho PoC:
    - vocab_size mặc định 9000 (0 = blank/pad, 1 = unk, 2.. = syllable/fallback token).
    - onset/rhyme/tone dùng vocab riêng cho nhánh phụ CTC (0 = blank).
    """

    def __init__(self, vocab_size: int = 9000, n_onsets: int = 25, n_rhymes: int = 180):
        self.vocab_size = vocab_size
        self.n_onsets = n_onsets
        self.n_rhymes = n_rhymes
        self.syl_to_id: dict[str, int] = {"<BLANK>": 0, "<UNK>": 1}
        self.onset_to_id: dict[str, int] = {"<BLANK>": 0, "<ZERO>": 1, "<UNK>": 2}
        self.rhyme_to_id: dict[str, int] = {"<BLANK>": 0, "<UNK>": 1}

    def _get_id(self, table: dict[str, int], key: str, cap: int) -> int:
        if key in table:
            return table[key]
        if len(table) < cap:
            table[key] = len(table)
            return table[key]
        return 1  # <UNK>

    def encode(self, text: str) -> dict[str, list[int]]:
        tokens = _WORD_RE.findall(unicodedata.normalize("NFC", text))
        token_ids: list[int] = []
        onset_ids: list[int] = []
        rhyme_ids: list[int] = []
        tone_ids: list[int] = []

        for tok in tokens:
            parsed = split_vi_syllable(tok)
            syl_key = f"{parsed.onset}|{parsed.rhyme}|{parsed.tone}" if parsed.is_vi_syllable else f"RAW:{parsed.rhyme}"
            token_ids.append(self._get_id(self.syl_to_id, syl_key, self.vocab_size))

            if parsed.is_vi_syllable:
                onset_ids.append(self._get_id(self.onset_to_id, parsed.onset, self.n_onsets + 1))
                rhyme_ids.append(self._get_id(self.rhyme_to_id, parsed.rhyme, self.n_rhymes + 1))
                tone_ids.append(parsed.tone)
            else:
                onset_ids.append(2)  # <UNK>
                rhyme_ids.append(1)  # <UNK>
                tone_ids.append(1)  # fallback ngang để tránh 0 (blank) trong CTC target

        return {
            "token_ids": token_ids,
            "onset_ids": onset_ids,
            "rhyme_ids": rhyme_ids,
            "tone_ids": tone_ids,
        }

    def freeze(self) -> None:
        """Khóa bảng từ vựng: từ vựng mới ngoài vocab sẽ rơi về <UNK>."""
        self.vocab_size = len(self.syl_to_id)
        self.n_onsets = max(0, len(self.onset_to_id) - 1)
        self.n_rhymes = max(0, len(self.rhyme_to_id) - 1)

    def save_vocab(self, path: str | Path) -> None:
        payload = {
            "vocab_size": self.vocab_size,
            "n_onsets": self.n_onsets,
            "n_rhymes": self.n_rhymes,
            "syl_to_id": self.syl_to_id,
            "onset_to_id": self.onset_to_id,
            "rhyme_to_id": self.rhyme_to_id,
        }
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_vocab(cls, path: str | Path, freeze_after_load: bool = True) -> "VietnameseSyllableTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(
            vocab_size=int(data["vocab_size"]),
            n_onsets=int(data["n_onsets"]),
            n_rhymes=int(data["n_rhymes"]),
        )
        tok.syl_to_id = {k: int(v) for k, v in data["syl_to_id"].items()}
        tok.onset_to_id = {k: int(v) for k, v in data["onset_to_id"].items()}
        tok.rhyme_to_id = {k: int(v) for k, v in data["rhyme_to_id"].items()}
        if freeze_after_load:
            tok.freeze()
        return tok