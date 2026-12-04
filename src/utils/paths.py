from pathlib import Path

_scratch = Path('scratch')
_data    = Path('data')

PATHS = {
    # 'text_bpe_tokenizer':  _scratch / 'bpe_text_tokenizer',
    # 'dna_bpe_tokenizer':   _scratch / 'bpe_dna_tokenizer',
    # 'dna_lcp_tokenizer':   _scratch / 'lcp_dna_tokenizer',
    'tokenizers':          _scratch / 'tokenizers',
    'checkpoints':         _scratch / 'checkpoints',
    'analyze':             _scratch / 'analyze',
    'savedir':             _scratch,
    'og2_dataset':         _data / 'opengenome2_subset/preprocessed_12M_uppercase',
    'wiki_dataset':        _data / 'wikipedia_packed',
    'ensembl_dataset':     _scratch / 'ensembl_cdna_chunks_4096',
    'ncrna_dataset':       _scratch / 'ensembl_ncRNA_3072',
    'cds_dataset':         _scratch / 'ensembl_cds',
    # new 'dna' data: dir with train/validation/test splits (DatasetDict.save_to_disk, or one subdir per split)
    'dna_dataset':         None,  # TODO: set path
    # ensembl data used for training/analysis: one dir per dataset (ensembl-{dna,cdna,cds,ncrna}), each with
    # arrow/ (train/validation/test) and bpe_tokenizer/. Built by scripts/resplit_maxime.py from Maxime's data:
    # one assembly per species, whole genera held out, own tokenizers (see docs/maxime_data_worklog.md, section 9)
    'ensembl_dir':         _scratch / 'data/lovro',
    # Maxime's original data, same layout (its split leaks, see worklog section 5); source for resplit_maxime.py
    'maxime_dir':          _scratch / 'data/maxime',
    # wikipedia matched to the ensembl DNA data (token lengths + split sizes), built by scripts/preprocess_wiki_matched.py;
    # same layout: arrow/ (train/validation/test) and bpe_tokenizer/
    'wiki_matched_dir':    _scratch / 'data/wiki',
    'cache_dir':           _data,
    'username':            'user',
}

try:
    from src.utils.paths_local import PATHS as _local
    PATHS = {**PATHS, **_local}
except ImportError:
    pass
