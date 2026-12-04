'''
Frequency-controlled stability of static (input) token embeddings across seeds.

Every model has its own BPE vocabulary, and how stable a token's embedding is depends strongly on how often the token
was seen in training (rare tokens get noisy embeddings in any model). Averaging over the whole vocabulary, as the
`static` analysis does, therefore mixes data effects with tokenizer effects. Here stability is kept per token
(top-k neighbor overlap across seed pairs) and paired with that token's frequency in the model's training data, so
datasets can be compared within the same frequency bin.
'''

import numpy as np
import torch

from src.analyze import metrics as m
from src.analyze.data import get_train_sample
from src.analyze.static.static import extract_word_embeddings
from src.utils import DATA_TOKENIZER_PAIRS, create_results_dict, run_key

K_VALUES = [10, 50]
FREQ_SAMPLE = 20_000        # training sequences used to count token frequencies
BIN_EDGES = np.array([0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1.0])  # relative token frequency (share of all tokens)


def token_frequencies(tokenizer, dataset, column: str = 'text') -> np.ndarray:
    '''Relative frequency of every vocabulary id in a sample of the training data (special tokens excluded).'''
    if column not in dataset.column_names and 'sequence' in dataset.column_names:
        column = 'sequence'
    texts = list(dataset[column])
    counts = np.zeros(len(tokenizer), dtype=np.int64)
    for start in range(0, len(texts), 1000):
        ids = tokenizer(texts[start:start + 1000], add_special_tokens=False)['input_ids']
        counts += np.bincount(np.concatenate([np.asarray(x, dtype=np.int64) for x in ids]), minlength=len(counts))[:len(counts)]
    counts[tokenizer.all_special_ids] = 0
    return counts / max(counts.sum(), 1)


def binned(stability: np.ndarray, freq: np.ndarray) -> dict:
    '''Mean / std / count of per-token stability in each relative-frequency bin (tokens never seen are excluded).'''
    out = {}
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        sel = (freq > lo) & (freq <= hi)
        out[f'({lo:g}, {hi:g}]'] = {
            'n_tokens': int(sel.sum()),
            'mean': float(stability[sel].mean()) if sel.any() else float('nan'),
            'std':  float(stability[sel].std())  if sel.any() else float('nan'),
        }
    return out


def token_stability(all_models: dict, tokenizers: dict, args) -> dict:
    logger = args.logger
    results = create_results_dict()

    for data, tok, type in DATA_TOKENIZER_PAIRS:
        key = run_key(data, tok, type)
        models, tokenizer = all_models[key], tokenizers[key][0]

        logger.info(f' [{key}] counting token frequencies on {FREQ_SAMPLE} training samples...')
        freq = token_frequencies(tokenizer, get_train_sample(data, type, FREQ_SAMPLE))

        embeddings = extract_word_embeddings(models).to(args.device)
        cosims = torch.stack([m.cosine_similarity(E, E) for E in embeddings], dim=0)

        V = min(cosims.shape[1], len(freq))
        freq = freq[:V]
        results[key]['freq'] = freq
        results[key]['n_unseen'] = int((freq == 0).sum())
        for k in K_VALUES:
            logger.info(f' [{key}] per-token top-{k} overlap...')
            stab = m.topk_overlap_per_token(cosims[:, :V, :V], k=k).cpu().numpy()
            results[key][f'per_token_top_{k}'] = stab
            results[key][f'binned_top_{k}'] = binned(stab, freq)
            seen = freq > 0
            # Spearman correlation between frequency and stability over seen tokens
            r = np.corrcoef(np.argsort(np.argsort(freq[seen])), np.argsort(np.argsort(stab[seen])))[0, 1]
            results[key][f'freq_stability_spearman_top_{k}'] = float(r)

        del cosims, embeddings
        torch.cuda.empty_cache() if args.device == 'cuda' else None

    return results
