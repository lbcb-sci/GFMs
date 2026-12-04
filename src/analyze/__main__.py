import argparse
from pathlib import Path
from pprint import pprint
from transformers import BertConfig, BertForMaskedLM, AutoTokenizer

import src.analyze as analyze
from src.analyze.plotting import *
import torch
from src.utils import get_logger, count_parameters, DATA_TOKENIZER_PAIRS, get_plot_stem, get_cache_path, run_key, select_pairs
from src.utils.paths import PATHS


def main() -> None:
    args = parse_args()
    print(args)

    logger = get_logger('<analyze>'); args.logger = logger
    stem = get_plot_stem(args.description)

    logger.info(f' args: {args}')
    logger.info(f' running on device {args.device}')

    select_pairs(args.pairs)
    logger.info(f' analyzing pairs: {[run_key(*p) for p in DATA_TOKENIZER_PAIRS]}')

    # paths = get_huggingface_paths(args.N)
    paths = get_local_paths(args.N, shuffle=False, base=args.models_dir)
    pprint(paths)

    tokenizers = load_tokenizers(paths)
    models = load_models(paths, args.device)

    check_models(models, args.logger)

    match args.type:

        case 'static':
            results = run_or_load('static', lambda: analyze.word_embeddings(models, logger), args, logger)
            pprint(results)
            print_results(results)

        case 'fisher':
            results = run_or_load('fisher', lambda: analyze.fisher(models, tokenizers, args), args, logger)
            pprint(results)
            plot_fisher(results, stem)

        case 'distribution':
            results = run_or_load('distribution', lambda: analyze.distributions(models, tokenizers, args), args, logger)
            pprint(results)
            plot_distributions(results, stem)

        # case 'attention':
        #     results = run_or_load('attention', lambda: analyze.attention(models, tokenizers, args), args, logger)
        #     pprint(results)
        #     plot_attention(results, stem)

        # case 'activations':
        #     results = run_or_load('activations', lambda: analyze.activations(models, tokenizers, args), args, logger)
        #     pprint(results)
        #     print_results(results)

        case 'stability':
            results = run_or_load('stability', lambda: analyze.token_stability(models, tokenizers, args), args, logger)
            print_results(results)
            plot_stability_by_frequency(results, stem)

        case 'embeddings':
            results = run_or_load('embeddings', lambda: analyze.embeddings(models, tokenizers, args), args, logger)
            pprint(results)
            print_results(results)


def run_or_load(name: str, compute_fn, args, logger) -> dict:
    desc = args.description or 'default'
    cache_file = get_cache_path() / f'{name}_{desc}.pt'

    if args.cache and cache_file.exists():
        logger.info(f' loading cached {name} results from {cache_file}')
        return torch.load(cache_file, weights_only=False)

    logger.info(f' running {name} analysis...')
    results = compute_fn()
    logger.info(f' {name} analysis done.\n')

    if args.cache:
        torch.save(results, cache_file)
        logger.info(f' {name} results cached to {cache_file}')

    return results

def parse_args():
    parser = argparse.ArgumentParser(description='Analyze the trained models.')

    parser.add_argument('--type', type=str, required=True, choices=['static', 'distribution', 'fisher', 'embeddings', 'stability'],
                        help='type of analysis to perform')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--description', type=str, required=False, default=None,
                        help='optional description to add to the run path')
    parser.add_argument('--cache', action='store_true',
                        help='load fisher results from cache if available, save otherwise')
    parser.add_argument('-N', type=int, default=5, help='number of models per dataset/tokenizer to analyze')
    parser.add_argument('--pairs', type=str, nargs='+', default=None,
                        help='models to analyze, e.g. wiki_bpe dna_bpe cdna_kmer (default: all in DATA_TOKENIZER_PAIRS)')
    parser.add_argument('--models-dir', type=Path, default=None,
                        help='dir holding <model>/<seed>/ folders (default: PATHS["analyze"]/models; '
                             'PATHS["analyze"]/models_init for the untrained models)')

    return parser.parse_args()


# def get_huggingface_paths(N: int) -> dict:
#     username = PATHS['username']
#     result = {}

#     for data, tok, type in DATA_TOKENIZER_PAIRS:
#         key = run_key(data, tok, type)
#         result[key] = [f'{username}/bert-90M-{data}-{tok}-{idx}' for idx in range(1, N + 1)]

#     return result


def get_local_paths(N: int, shuffle: bool, base: Path | None = None) -> dict:
    '''First N model folders (sorted by seed) of each model: <base>/<model name>/<seed>, e.g. models/cdna_kmer/3.
    Default base is PATHS['analyze']/models, filled by scripts/link_models.py (models_init for untrained models).
    Seed folders need not be contiguous. (shuffle is unused, kept for the call signature.)'''
    base = Path(base or Path(PATHS['analyze']) / 'models')
    result = {}

    for data, tok, type in DATA_TOKENIZER_PAIRS:
        key = run_key(data, tok, type)
        model_dir = base / key
        seeds = sorted((p for p in model_dir.glob('*') if p.name.isdigit()), key=lambda p: int(p.name))
        if len(seeds) < N:
            raise FileNotFoundError(f' {key}: need {N} models in {model_dir}, found {len(seeds)} ({[p.name for p in seeds]}); '
                                    f'lower -N or restrict with --pairs')
        result[key] = seeds[:N]

    return result


def print_results(results: dict) -> None:
    for key, metrics in results.items():
        print(key)
        print('-' * 20)
        for metric, value in metrics.items():
            if hasattr(value, 'shape') and getattr(value, 'ndim', 0) > 0:
                continue  # per-token arrays are kept in the results/cache, not printed
            print(f'{metric}\t\t{value}')


def load_tokenizers(paths: dict) -> dict:
    result = {}
    for data, tok, type in DATA_TOKENIZER_PAIRS:
        key = run_key(data, tok, type)
        result[key] = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths[key]]
    return result


def load_models(paths: dict, device) -> dict:
    models = {}
    for data, tok, type in DATA_TOKENIZER_PAIRS:
        key = run_key(data, tok, type)
        models[key] = []
        for path in paths[key]:
            config = BertConfig.from_pretrained(path)
            config.output_attentions = True
            config.output_hidden_states = True
            model = BertForMaskedLM.from_pretrained(path, config=config, device_map='cpu').eval()
            models[key].append(model)
    return models


def check_models(models: dict, logger) -> None:
    for key, model_list in models.items():
        for model in model_list:
            logger.info(f' [{key}] model [{model.name_or_path}] has {count_parameters(model):,} parameters')


# def plot_attention(results, stem: str = ''):
#     text    = results['text_bpe_wiki']['mimatrix']
#     dna_bpe = results['dna_bpe_OG2']['mimatrix']
#     dna_kmer = results['dna_kmer_OG2']['mimatrix']
#     plot_attention_scores(text, dna_bpe, dna_kmer, stem)

#     text    = results['text_bpe_wiki']['entropies']
#     dna_bpe = results['dna_bpe_OG2']['entropies']
#     dna_kmer = results['dna_kmer_OG2']['entropies']
#     plot_attention_entropies(text, dna_bpe, dna_kmer, stem)

#     text     = results['text_bpe_wiki']['mimatrix_full']
#     dna_bpe  = results['dna_bpe_OG2']['mimatrix_full']
#     dna_kmer = results['dna_kmer_OG2']['mimatrix_full']
#     plot_mi_matrix_full(text, dna_bpe, dna_kmer, 5, 12, stem=stem)


def plot_fisher(results, stem: str = ''):
    plot_fisher_information(results, stem)
    plot_full_fisher_information(results, stem)


def plot_distributions(results, stem: str = ''):
    plot_kl_divergence(results, stem)
    plot_jensen_shannon(results, stem)
    plot_average_distribution(results, stem)
    plot_entropy(results, stem)


if __name__ == '__main__': main()
