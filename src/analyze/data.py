import torch
from pathlib import Path
from datasets import Dataset, load_dataset, load_from_disk, concatenate_datasets
from transformers import PreTrainedTokenizer

from src.utils.paths import PATHS


class DeviceWrapper(Dataset):
    '''Dummy wrapper to move stuff to cuda if needed.'''

    def __init__(self, base, device='cuda'):
        self.base = base
        self.device = device

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in item.items()}


def get_dataset(path: str, name: str, n: int, cache_dir: str = None) -> Dataset:
    # we index from the end to get unseen-during-training samples
    dataset = load_dataset(path, name, split=f'train[-{n}:]', cache_dir=cache_dir)
    return dataset


def get_test_split(n: int, path: Path) -> Dataset:
    dataset_full = load_from_disk(path)
    dataset_size = len(dataset_full)
    return dataset_full.select(range(dataset_size-n, dataset_size)) 


def get_dataset_wiki(n: int, preprocessed: bool = True):
    if preprocessed:
        # OBSOLETE: last n packed 1024-word chunks, replaced by the matched wikipedia test split.
        # path = PATHS['wiki_dataset']
        # dataset_test = get_test_split(n, path)
        dataset_test = get_dataset_wiki_matched_test(n)
    else:
        cache_dir = PATHS['cache_dir']
        dataset_test = get_dataset('wikimedia/wikipedia', name='20231101.en', n=n)
    return dataset_test


def get_text_dataset(n: int, preprocessed: bool = True):
    if preprocessed:
        path = PATHS['og2_dataset']
        dataset_test = get_test_split(n, path)
    else:
        cache_dir = PATHS['cache_dir']
        dataset_test = get_dataset('mrochk/opengenome-clean', name=None, n=n, cache_dir=cache_dir)
    return dataset_test

def get_dataset_opengenome(n: int):
    path = PATHS['og2_dataset']
    return get_test_split(n, path)


def get_dataset_ensembl(n: int):
    path = PATHS['ensembl_dataset']
    return get_test_split(n, path)


def get_dataset_ncrna(n: int):
    path = PATHS['ncrna_dataset']
    return get_test_split(n, path)


def get_dataset_cds(n: int):
    path = PATHS['cds_dataset']
    return get_test_split(n, path)


def get_dataset_dna(n: int):
    '''New dna data has an explicit test split, so evaluate on the first n samples of it.'''
    from src.train.data import load_split, take_first
    return take_first(load_split(PATHS['dna_dataset'], 'test'), n, 'test')


# analysis type -> ensembl dataset name (src.train.data.ENSEMBL_DATASETS)
_ENSEMBL_TYPES = {'DNA': 'dna', 'cDNA': 'cdna', 'CDS': 'cds', 'ncRNA': 'ncrna'}


def get_dataset_ensembl_test(data: str, n: int):
    '''First n samples of the held-out test split (unseen genera) of ensembl-{data}.'''
    from src.train.data import get_ensembl_dir, load_split, take_first
    return take_first(load_split(get_ensembl_dir(data) / 'arrow', 'test'), n, 'test')


def get_dataset_wiki_matched_test(n: int):
    '''First n samples of the held-out test split (unseen articles) of the length-matched wikipedia data.'''
    from src.train.data import load_split, take_first
    return take_first(load_split(Path(PATHS['wiki_matched_dir']) / 'arrow', 'test'), n, 'test')


def get_dna_dataset(type: str, n: int):
    if type == 'OG2':
        return get_dataset_opengenome(n)
    elif type in _ENSEMBL_TYPES:
        return get_dataset_ensembl_test(_ENSEMBL_TYPES[type], n)
    # OBSOLETE: old ensembl datasets, replaced by the re-split ensembl test splits above.
    # elif type == 'cDNA':
    #     return get_dataset_ensembl(n)
    # elif type == 'ncRNA':
    #     return get_dataset_ncrna(n)
    # elif type == 'CDS':
    #     return get_dataset_cds(n)
    # elif type == 'DNA':
    #     return get_dataset_dna(n)
    else:
        raise ValueError(f'unknown DNA dataset type: {type}')


# def get_wikipedia(n: int) -> Dataset:
#     return get_dataset('wikimedia/wikipedia', name='20231101.en', n=n)


# def get_opengenome(n: int) -> Dataset:
#     # workaround to get a single dataset
#     ds = concatenate_datasets(list(load_dataset('mrochk/opengenome-clean').values()))
#     return Dataset.from_dict({'text': ds['text'][:n]})


def mlm_preprocess(batch, tokenizer: PreTrainedTokenizer, mask_prob: float):
    texts = batch['text']
    tokenized = tokenizer(texts, truncation=True, padding='max_length', max_length=512, return_tensors='pt')
    input_ids = tokenized['input_ids']

    mask_labels = input_ids.clone()

    rand = torch.rand(input_ids.shape, device=input_ids.device)
    # never mask special tokens (<pad>, and <cls> which the NT k-mer tokenizer and the new BPE tokenizers prepend):
    # a masked <cls> is trivially predictable and would bias loss/entropy, as in training (HF collator skips them too)
    special = torch.isin(input_ids, torch.tensor(tokenizer.all_special_ids, device=input_ids.device))
    mask_arr = (rand < mask_prob) & ~special

    tokenized['input_ids'][mask_arr] = tokenizer.mask_token_id
    mask_labels[~mask_arr] = -100
    tokenized['labels'] = mask_labels

    return tokenized


def get_train_sample(data: str, type: str, n: int):
    '''First n samples of the data a model was trained on (used to measure token frequencies).
    Mirrors the training data sources in src/train/train.py.'''
    from src.train.data import get_ensembl_dir, load_split, take_first
    if data == 'text':
        return take_first(load_split(Path(PATHS['wiki_matched_dir']) / 'arrow', 'train'), n, 'train')
    if type == 'OG2':
        dataset = load_from_disk(PATHS['og2_dataset'])
        return dataset.select(range(min(n, len(dataset))))
    if type in _ENSEMBL_TYPES:
        return take_first(load_split(get_ensembl_dir(_ENSEMBL_TYPES[type]) / 'arrow', 'train'), n, 'train')
    raise ValueError(f'unknown dataset type: {type}')
