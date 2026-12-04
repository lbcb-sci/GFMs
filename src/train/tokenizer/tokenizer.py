import re
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast, AutoTokenizer


_UNK = '<UNK>'; _PAD = '<PAD>'; _CLS = '<CLS>'; _SEP = '<SEP>'; _MASK = '<MASK>'
_SPECIAL_TOKENS = [_UNK, _PAD, _CLS, _SEP, _MASK]

_ALLOWED_TEXT = r"[^a-zA-Z0-9\s.,;:!?\"'()\-–—/\\&%$€@#\[\]{}<>]+"
_ALLOWED_DNA = r"[^ACGTN]+"

# Vocabulary size of every BPE tokenizer, set to match the Nucleotide Transformer 6-mer tokenizer exactly:
# 4096 6-mers + 5 single letters (A, C, G, T, N) + 6 special tokens = 4107.
VOCAB_SIZE = 4107


def train_bpe_tokenizer(iterator, vocab_size: int = VOCAB_SIZE) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(BPE(unk_token=_UNK))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=_SPECIAL_TOKENS,
    )

    tokenizer.train_from_iterator(iterator(), trainer=trainer)

    # Prepend <CLS> to every sequence, exactly like the NT 6-mer tokenizer (which adds <cls> and nothing else),
    # so BPE and k-mer models see the same framing.
    tokenizer.post_processor = TemplateProcessing(
        single=f'{_CLS} $A',
        pair=f'{_CLS} $A {_SEP} $B',
        special_tokens=[(_CLS, tokenizer.token_to_id(_CLS)), (_SEP, tokenizer.token_to_id(_SEP))],
    )

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token=_UNK,
        pad_token=_PAD,
        cls_token=_CLS,
        sep_token=_SEP,
        mask_token=_MASK,
    )

    return fast_tokenizer


def load_6mer_tokenizer():
    '''Load the 6-mer tokenizer of Nucleotide Transformer (4,107 tokens, prepends <cls>).
    Uses a local copy in PATHS['tokenizers']/nt_6mer if present, otherwise downloads it once and saves that copy,
    so training does not depend on network access.'''
    from src.utils.paths import PATHS
    local = PATHS['tokenizers'] / 'nt_6mer'
    if local.exists():
        return AutoTokenizer.from_pretrained(local, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained('InstaDeepAI/nucleotide-transformer-2.5b-multi-species')
    tokenizer.save_pretrained(local)
    return tokenizer


def clean_text(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(_ALLOWED_TEXT, " ", s)
    return s.strip()


def clean_dna(s: str) -> str:
    s = re.sub(_ALLOWED_DNA, "N", s)
    return s.strip()


def make_iterator_text(dataset: Dataset):
    def iterator():
        for example in dataset:
            text = example["text"]
            if not isinstance(text, str): continue
            text = clean_text(text)
            if text.strip(): yield text

    return iterator


def make_iterator_dna(dataset: Dataset):
    def iterator():
        for example in dataset:
            text = example["text"]
            if not isinstance(text, str): continue
            text = clean_dna(text)
            if text.strip(): yield text

    return iterator
