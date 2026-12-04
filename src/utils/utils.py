import logging
from datetime import datetime
from pathlib import Path

from src.utils.paths import PATHS


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    return logger


def get_root_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def get_savedir_path() -> Path:
    path = PATHS['savedir']
    path.mkdir(exist_ok=True)
    return path


def get_runs_path() -> Path:
    path = get_savedir_path() / 'runs'
    path.mkdir(exist_ok=True)
    return path


def get_run_path(run_key: str, description: str = None) -> Path:
    time_start = datetime.now().strftime('%y-%m-%d_%H%M%S')
    description = f'_{description}' if description else ''
    run_path = get_runs_path() / f'{time_start}_{run_key}{description}'
    run_path.mkdir(exist_ok=False)
    return run_path


def get_plots_path() -> Path:
    data_dir = get_savedir_path() / 'plots'
    data_dir.mkdir(exist_ok=True)
    return data_dir


def get_plot_stem(description: str = None) -> str:
    timestamp = datetime.now().strftime('%y-%m-%d_%H%M%S')
    return f'{timestamp}_{description}' if description else timestamp


def get_cache_path() -> Path:
    data_dir = get_savedir_path() / 'cache'
    data_dir.mkdir(exist_ok=True)
    return data_dir


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# (domain, tokenizer, type) of every model the analyses compare; type picks the dataset, colors and labels.
# OG2 is no longer part of the analysed set (v2 models, from 2026-11-24); add ('dna', 'bpe'|'kmer', 'OG2') to use it.
DATA_TOKENIZER_PAIRS = [
    ('text', 'bpe', 'wiki'),
    ('dna', 'bpe',  'DNA'),    # ensembl-dna (genomic)
    ('dna', 'kmer', 'DNA'),
    ('dna', 'bpe',  'ncRNA'),
    ('dna', 'kmer', 'ncRNA'),
    ('dna', 'bpe',  'cDNA'),
    ('dna', 'kmer', 'cDNA'),
    ('dna', 'bpe',  'CDS'),
    ('dna', 'kmer', 'CDS'),
]

# analysis type -> dataset name used in model names (same as the training run names, e.g. cdna_kmer)
_DATASET_OF_TYPE = {'wiki': 'wiki', 'OG2': 'og2', 'DNA': 'dna', 'cDNA': 'cdna', 'CDS': 'cds', 'ncRNA': 'ncrna'}

def run_key(data: str, tok: str, type: str) -> str:
    '''Model name <dataset>_<tokenizer>, e.g. wiki_bpe, dna_kmer, cdna_bpe: the same as the training run names,
    used for result keys, --pairs and the analysis model folders.'''
    return f'{_DATASET_OF_TYPE.get(type, type)}_{tok}' if type else f'{data}_{tok}'

def create_results_dict() -> dict:
    return {run_key(data, tok, type): {} for data, tok, type in DATA_TOKENIZER_PAIRS}

def select_pairs(keys: list[str] | None) -> None:
    '''Restrict DATA_TOKENIZER_PAIRS (in place, so every module that imported it sees the change)
    to the given run keys, e.g. ['text_bpe_wiki', 'dna_bpe_DNA']. None keeps all pairs.'''
    if keys is None:
        return
    all_keys = [run_key(*p) for p in DATA_TOKENIZER_PAIRS]
    unknown = set(keys) - set(all_keys)
    if unknown:
        raise ValueError(f' unknown run keys {sorted(unknown)}, must be among {all_keys}')
    DATA_TOKENIZER_PAIRS[:] = [p for p in DATA_TOKENIZER_PAIRS if run_key(*p) in keys]
