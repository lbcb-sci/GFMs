from pathlib import Path
from datasets import load_dataset, load_from_disk

from src.utils.paths import PATHS


def get_dataset(dataset: str, name: str, cache_dir: str, train_size: int, eval_size: int):
    split_train = f'train[:{train_size}]'
    split_eval  = f'train[{train_size}:{train_size + eval_size}]'

    dataset_train = load_dataset(dataset, name, split=split_train, cache_dir=cache_dir)
    dataset_eval  = load_dataset(dataset, name, split=split_eval, cache_dir=cache_dir)

    return dataset_train, dataset_eval


def get_train_eval_split(train_size: int, eval_size: int, path: Path):
    dataset_full = load_from_disk(path)
    if train_size + eval_size > len(dataset_full):
        raise ValueError(f' train_size + eval_size must be <= {len(dataset_full)}')
    dataset_train = dataset_full.select(range(train_size))
    dataset_eval  = dataset_full.select(range(train_size, train_size + eval_size))
    return dataset_train, dataset_eval


def choose_longest_seqs(dataset_train, dataset_eval, train_size, eval_size):
    dataset_train = dataset_train.map(lambda x: {'length': len(x['text'])})
    dataset_train = dataset_train.sort('length', reverse=True).select(range(train_size))
    dataset_train = dataset_train.remove_columns('length')

    dataset_eval = dataset_eval.map(lambda x: {'length': len(x['text'])})
    dataset_eval = dataset_eval.sort('length', reverse=True).select(range(eval_size))
    dataset_eval = dataset_eval.remove_columns('length')

    return dataset_train, dataset_eval


def get_dataset_wiki(train_size: int, eval_size: int, preprocessed: bool = True, choose_longest: bool = True):
    if preprocessed:
        path = PATHS['wiki_dataset']
        dataset_train, dataset_eval = get_train_eval_split(train_size, eval_size, path)
    else:
        cache_dir = PATHS['cache_dir']
        dataset_train, dataset_eval = get_dataset('wikimedia/wikipedia', '20231101.en', cache_dir, 3*train_size, 3*eval_size)
        if choose_longest:
            dataset_train, dataset_eval = choose_longest_seqs(dataset_train, dataset_eval, train_size, eval_size)
    return dataset_train, dataset_eval


def get_dataset_opengenome(train_size: int, eval_size: int):
    path = PATHS['og2_dataset']
    return get_train_eval_split(train_size, eval_size, path)


def get_dataset_ensembl_old(train_size: int, eval_size: int):
    path = PATHS['ensembl_dataset']
    return get_train_eval_split(train_size, eval_size, path)


def get_dataset_ncrna_old(train_size: int, eval_size: int):
    path = PATHS['ncrna_dataset']
    return get_train_eval_split(train_size, eval_size, path)


def get_dataset_cds_old(train_size: int, eval_size: int):
    path = PATHS['cds_dataset']
    return get_train_eval_split(train_size, eval_size, path)


_SPLIT_ALIASES = {
    'train':      ('train',),
    'validation': ('validation', 'valid', 'val', 'eval', 'dev'),
    'test':       ('test',),
}


def normalize_columns(dataset):
    '''New dna/ncrna/cdna/cds data stores sequences under "sequence"; downstream code expects "text".'''
    if 'text' not in dataset.column_names and 'sequence' in dataset.column_names:
        dataset = dataset.rename_column('sequence', 'text')
    return dataset


def load_split(path: Path, split: str):
    '''Load one split from a dataset dir with explicit splits. Works both for a DatasetDict
    saved with save_to_disk and for a dir holding one saved Dataset per split.'''
    path = Path(path)
    for name in _SPLIT_ALIASES[split]:
        if (path / name).exists():
            return normalize_columns(load_from_disk(path / name))
    dataset = load_from_disk(path)
    for name in _SPLIT_ALIASES[split]:
        if name in dataset:
            return normalize_columns(dataset[name])
    raise ValueError(f' could not find a {split} split in {path} (tried {_SPLIT_ALIASES[split]})')


def take_first(dataset, n: int | None, split: str):
    '''First n samples of a split, or the whole split if n is None.'''
    if n is None:
        return dataset
    if n > len(dataset):
        raise ValueError(f' requested {n} {split} samples, but split has only {len(dataset)}')
    return dataset.select(range(n))


def get_presplit_dataset(path: Path, train_size: int | None = None, eval_size: int | None = None):
    '''For data that ships its own train/validation/test splits; training uses train + validation.
    By default the full splits are used; pass train_size / eval_size to take only the first n samples.'''
    dataset_train = take_first(load_split(path, 'train'), train_size, 'train')
    dataset_eval  = take_first(load_split(path, 'validation'), eval_size, 'validation')
    return dataset_train, dataset_eval


# OBSOLETE: superseded by get_dataset_ensembl below; no longer called anywhere. Kept for reference.
def get_dataset_dna(train_size: int | None = None, eval_size: int | None = None):
    return get_presplit_dataset(PATHS['dna_dataset'], train_size, eval_size)


# OBSOLETE: superseded by get_dataset_ensembl below; no longer called anywhere. Kept for reference.
def get_dataset_ncrna(train_size: int | None = None, eval_size: int | None = None):
    return get_presplit_dataset(PATHS['ncrna_dataset'], train_size, eval_size)


# OBSOLETE: superseded by get_dataset_ensembl below; no longer called anywhere. Kept for reference.
def get_dataset_cdna(train_size: int | None = None, eval_size: int | None = None):
    return get_presplit_dataset(PATHS['cdna_dataset'], train_size, eval_size)


# OBSOLETE: superseded by get_dataset_ensembl below; no longer called anywhere. Kept for reference.
def get_dataset_cds(train_size: int | None = None, eval_size: int | None = None):
    return get_presplit_dataset(PATHS['cds_dataset'], train_size, eval_size)


# ---- ensembl data (dna / cdna / cds / ncrna), re-split from Maxime's data by scripts/resplit_maxime.py ----
# Layout: PATHS['ensembl_dir'] / f'ensembl-{data}' / {arrow/{train,validation,test}, bpe_tokenizer/}
# Columns: sequence, species, id, length ("sequence" is renamed to "text" in load_split).

ENSEMBL_DATASETS = ('dna', 'cdna', 'cds', 'ncrna')


def get_ensembl_dir(data: str, root: Path | None = None) -> Path:
    '''Dir of ensembl-{data}. Default root is PATHS['ensembl_dir']; pass PATHS['maxime_dir'] for Maxime's original split.'''
    assert data in ENSEMBL_DATASETS, f' unknown ensembl dataset {data}, must be one of {ENSEMBL_DATASETS}'
    return Path(root or PATHS['ensembl_dir']) / f'ensembl-{data}'


def get_dataset_ensembl(data: str, train_size: int | None = None, eval_size: int | None = None):
    '''Train + validation splits of ensembl-{data}. Full splits by default.'''
    return get_presplit_dataset(get_ensembl_dir(data) / 'arrow', train_size, eval_size)


def get_tokenizer_path_ensembl(data: str) -> Path:
    '''BPE tokenizer (vocab 4096) trained on the train split of ensembl-{data}.'''
    return get_ensembl_dir(data) / 'bpe_tokenizer'


# ---- wikipedia matched to the ensembl DNA data (scripts/preprocess_wiki_matched.py) ----
# Layout: PATHS['wiki_matched_dir'] / {arrow/{train,validation,test}, bpe_tokenizer/}
# Columns: text, title, id, length (tokens). Token lengths and split sizes follow the ensembl DNA data.

def get_dataset_wiki_matched(train_size: int | None = None, eval_size: int | None = None):
    '''Train + validation splits of the length-matched wikipedia data. Full splits by default.'''
    return get_presplit_dataset(Path(PATHS['wiki_matched_dir']) / 'arrow', train_size, eval_size)


def get_tokenizer_path_wiki_matched() -> Path:
    '''Text BPE tokenizer (vocab 4096) trained on the train-split articles of the matched wikipedia data.'''
    return Path(PATHS['wiki_matched_dir']) / 'bpe_tokenizer'
