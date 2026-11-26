"""A BPE tokenizer built from OUR training functions only (no external data; the rules forbid it).

Compared with CodeBERT's tokenizer it (1) keeps operators like `->`, `&&`, `<=` whole, and (2) uses far fewer tokens per function, so almost nothing
is cut off by the 512 limit (0.08% of validation functions vs about 10% for CodeBERT).
"""
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

# identifiers | numbers | comment markers | multi-char operators | single symbols
TOKEN_PATTERN = (r"[A-Za-z_][A-Za-z0-9_]*|[0-9][A-Za-z0-9_.]*|//|/\*|\*/|->|\+\+|--|<<=|>>=|<=|>=|==|!=|&&|\|\||<<|>>"
                 r"|[+\-*/%&|^]=|::|\"|'|[^\sA-Za-z0-9_]")


# Private-use characters that stand for layout in whitespace-aware mode.
LEADING_NEWLINE, BLANK_LINE = "\ue000", "\ue001"


def train_tokenizer(functions, vocab_size=16000, whitespace=False):
    """whitespace=True keeps two layout facts as tokens: a newline at the very start, and blank lines.

    These are formatting artifacts of how the dataset was assembled (e.g. functions that start with a
    newline are never SATD-positive), not properties of the code. They are OFF by default so the
    effect can be measured and reported separately.
    """
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    pattern = TOKEN_PATTERN
    if whitespace:
        tok.normalizer = normalizers.Sequence([
            normalizers.Replace(Regex(r"\A[ \t]*\n"), LEADING_NEWLINE),
            normalizers.Replace(Regex(r"\n[ \t]*\n\s*"), BLANK_LINE)])
        pattern = f"[{LEADING_NEWLINE}{BLANK_LINE}]|" + TOKEN_PATTERN
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(pattern), "removed", invert=True)
    alphabet = [chr(i) for i in range(33, 127)] + ([LEADING_NEWLINE, BLANK_LINE] if whitespace else [])
    tok.train_from_iterator(functions, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["[PAD]", "[UNK]"], initial_alphabet=alphabet, show_progress=False))
    return to_hf(tok)


def to_hf(tok):
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   model_max_length=512, padding_side="right")

