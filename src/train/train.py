import wandb
import numpy
import torch
import random
from pathlib import Path
from datetime import datetime
from datasets import Dataset
from transformers import BertForMaskedLM, BertConfig, PreTrainedTokenizerFast
from transformers import DataCollatorForLanguageModeling, Trainer, set_seed
from transformers.trainer_utils import get_last_checkpoint

from datasets import load_from_disk

from .tokenizer import train_bpe_tokenizer, load_6mer_tokenizer, make_iterator_text, make_iterator_dna, clean_text, clean_dna, VOCAB_SIZE
from src.utils import count_parameters, get_run_path, get_training_args, run_key
from src.utils.paths import PATHS
from .data import get_dataset_wiki, get_dataset_opengenome
# from .data import get_dataset_cdna, get_dataset_ncrna, get_dataset_cds, get_dataset_dna  # OBSOLETE, replaced by the ensembl data in PATHS['ensembl_dir']
from .data import ENSEMBL_DATASETS, get_ensembl_dir, get_dataset_ensembl, get_tokenizer_path_ensembl
from .data import get_dataset_wiki_matched, get_tokenizer_path_wiki_matched
from .callback import FisherCallback, ThroughputCallback


def train(type: str, **args) -> None:
    is_text = type == 'text'

    logger = args['logger']
    tokenizer_name = args['tokenizer_name']

    if is_text and tokenizer_name != 'bpe': 
        logger.fatal(' for text only bpe tokenizer is supported')
        exit(1)

    train_size = args['train_size']
    eval_size  = args['eval_size']

    bertconfig = args['bertconfig']
    vocab_size = VOCAB_SIZE  # matches the NT 6-mer tokenizer exactly (4107 incl. special tokens)

    logger.info(' getting tokenizer...')

    if is_text:
        assert tokenizer_name == 'bpe', ' for text only bpe tokenizer is supported'
        assert args['data'] == 'wiki', ' for text only wiki dataset is supported'

        # OBSOLETE: packed 1024-word wikipedia chunks + tokenizer trained on the fly, replaced by the matched wikipedia below.
        # preprocessed_path = PATHS['wiki_dataset']
        # logger.info(f' loading preprocessed text dataset from {preprocessed_path}')
        # dataset_train, dataset_eval = get_dataset_wiki(train_size, eval_size, preprocessed=True)
        #
        # tokenizer_path = PATHS['tokenizers']
        # tokenizer_name = run_key(type, tokenizer_name, args['data'])  # e.g. text_bpe_wiki
        # text_bpe_path = tokenizer_path / tokenizer_name
        # if text_bpe_path.exists():
        #     logger.info(f' loading text bpe tokenizer from {text_bpe_path}')
        #     tokenizer = PreTrainedTokenizerFast.from_pretrained(text_bpe_path)
        # else:
        #     logger.info(' training text bpe tokenizer...')
        #     tokenizer = train_bpe_tokenizer(make_iterator_text(dataset_train), vocab_size=vocab_size)
        #     tokenizer.save_pretrained(text_bpe_path)
        #     logger.info(f' saved text bpe tokenizer to {text_bpe_path}')

        # wikipedia matched to the ensembl DNA data (token lengths + split sizes); ships its own BPE tokenizer
        preprocessed_path = PATHS['wiki_matched_dir']
        logger.info(f' loading matched wikipedia dataset from {preprocessed_path}')
        dataset_train, dataset_eval = get_dataset_wiki_matched()  # full train/validation splits
        text_bpe_path = get_tokenizer_path_wiki_matched()
        logger.info(f' loading text bpe tokenizer from {text_bpe_path}')
        tokenizer = PreTrainedTokenizerFast.from_pretrained(text_bpe_path)

        tokenizer.model_max_length = args['max_length']
        bertconfig.vocab_size      = tokenizer.vocab_size
        bertconfig.pad_token_id    = tokenizer.pad_token_id
        bertconfig.bos_token_id    = getattr(tokenizer, 'bos_token_id', None)
        bertconfig.eos_token_id    = getattr(tokenizer, 'eos_token_id', None)

        logger.info(f' getting tokenizer done, vocab size = {tokenizer.vocab_size}')
        logger.info(f' first 20 tokens: {list(tokenizer.get_vocab().keys())[:20]}')
        logger.info(f' preprocessing dataset with tokenizer...')

        def preprocess(batch):
            cleaned = [clean_text(t) for t in batch["text"]]
            return tokenizer(cleaned, truncation=True, max_length=args["max_length"], padding=False)

        # drop all raw columns (text + metadata like title/id/length) so only tokenizer outputs remain
        train_encoded = dataset_train.map(preprocess, batched=True, remove_columns=dataset_train.column_names)
        eval_encoded  = dataset_eval.map( preprocess, batched=True, remove_columns=dataset_eval.column_names)

        logger.info(f' shortest tokenized training example has {min([len(s) for s in train_encoded["input_ids"]])} tokens')
        logger.info(f' shortest tokenized evaluation example has {min([len(s) for s in eval_encoded["input_ids"]])} tokens\n')

    else:
        assert args['data'] in ['og2', 'ncrna', 'cdna', 'cds', 'dna'], ' for dna dataset must be one of og2, ncrna, cdna, cds, dna'

        if args['data'] == 'og2':
            preprocessed_path = PATHS['og2_dataset']
            logger.info(f' loading preprocessed DNA dataset from {preprocessed_path}')
            dataset_train, dataset_eval = get_dataset_opengenome(train_size, eval_size)
        # OBSOLETE: per-dataset branches for the old ncrna/cdna/cds/dna data, replaced by the ensembl branch below.
        # elif args['data'] == 'ncrna':
        #      preprocessed_path = PATHS['ncrna_dataset']
        #      logger.info(f' loading preprocessed DNA dataset from {preprocessed_path}')
        #      dataset_train, dataset_eval = get_dataset_ncrna()  # full train/validation splits
        # elif args['data'] == 'cdna':
        #     preprocessed_path = PATHS['ensembl_dataset']
        #     logger.info(f' loading preprocessed DNA dataset from {preprocessed_path}')
        #     dataset_train, dataset_eval = get_dataset_cdna()  # full train/validation splits
        # elif args['data'] == 'cds':
        #     preprocessed_path = PATHS['cds_dataset']
        #     logger.info(f' loading preprocessed DNA dataset from {preprocessed_path}')
        #     dataset_train, dataset_eval = get_dataset_cds()  # full train/validation splits
        # elif args['data'] == 'dna':
        #     preprocessed_path = PATHS['dna_dataset']
        #     logger.info(f' loading preprocessed DNA dataset from {preprocessed_path}')
        #     dataset_train, dataset_eval = get_dataset_dna()  # full train/validation splits
        elif args['data'] in ENSEMBL_DATASETS:
            preprocessed_path = get_ensembl_dir(args['data']) / 'arrow'
            logger.info(f' loading ensembl DNA dataset from {preprocessed_path}')
            dataset_train, dataset_eval = get_dataset_ensembl(args['data'])  # full train/validation splits

        if tokenizer_name == 'bpe' and args['data'] in ENSEMBL_DATASETS:
            # the ensembl data ships its own BPE tokenizer (trained on its train split), use it instead of training one
            ensembl_bpe_path = get_tokenizer_path_ensembl(args['data'])
            logger.info(f' loading ensembl DNA bpe tokenizer from {ensembl_bpe_path}')
            tokenizer = PreTrainedTokenizerFast.from_pretrained(ensembl_bpe_path)

        elif tokenizer_name == 'bpe':
            tokenizer_path = PATHS['tokenizers']
            tokenizer_name = run_key(type, tokenizer_name, args['data'])  # e.g. dna_bpe_og2, dna_bpe_ncrna, dna_bpe_cdna
            dna_bpe_path = tokenizer_path / tokenizer_name
            if dna_bpe_path.exists():
                logger.info(f' loading DNA bpe tokenizer from {dna_bpe_path}')
                tokenizer = PreTrainedTokenizerFast.from_pretrained(dna_bpe_path)
            else:
                logger.info(' training DNA bpe tokenizer...')
                tokenizer = train_bpe_tokenizer(make_iterator_dna(dataset_train), vocab_size=vocab_size)
                tokenizer.save_pretrained(dna_bpe_path)
                logger.info(f' saved DNA bpe tokenizer to {dna_bpe_path}')

        else:
            kmer = args['kmer']
            if kmer != 6:
                logger.fatal(' training on dna with kmer tokenizer is only implemented for 6-mers')
                exit(1)

            logger.info(f' loading {kmer}-mer tokenizer...')
            tokenizer = load_6mer_tokenizer()

        tokenizer.model_max_length = args['max_length']
        bertconfig.vocab_size      = tokenizer.vocab_size
        bertconfig.pad_token_id    = tokenizer.pad_token_id
        bertconfig.bos_token_id    = getattr(tokenizer, 'bos_token_id', None)
        bertconfig.eos_token_id    = getattr(tokenizer, 'eos_token_id', None)

        logger.info(f' getting tokenizer done, vocab size = {tokenizer.vocab_size}')
        logger.info(f' first 20 tokens: {list(tokenizer.get_vocab().keys())[:20]}')
        logger.info(f' preprocessing dataset with tokenizer...')

        def preprocess(batch):
            cleaned = [clean_dna(t) for t in batch["text"]]
            return tokenizer(cleaned, truncation=True, max_length=args["max_length"], padding=False)

        # drop all raw columns (text + any metadata like ids/coords) so only tokenizer outputs remain
        train_encoded = dataset_train.map(preprocess, batched=True, remove_columns=dataset_train.column_names)
        eval_encoded  = dataset_eval.map(preprocess, batched=True, remove_columns=dataset_eval.column_names)

    logger.info(' preprocessing dataset done.')
    logger.info(' calling main train function...')

    args.pop('bertconfig')

    return _train(bertconfig, tokenizer, train_encoded, eval_encoded, type, **args)


def _train(
    bertconfig: BertConfig, 
    tokenizer, 
    train_dataset: Dataset, 
    eval_dataset: Dataset, 
    prefix: str, 
    **args,
) -> None:

    '''Core train function.'''

    logger = args['logger']
    logger.info(f' model config: {bertconfig}')
    N = args['N']
    run = f"{args['data']}_{args['tokenizer_name']}"  # <dataset>_<tokenizer>, e.g. wiki_bpe, cdna_kmer, dna_bpe
    resume_dir = args.get('resume_dir')
    if resume_dir:  # continue an interrupted run in its existing run dir
        save_path = Path(resume_dir)
        assert save_path.is_dir(), f'--resume-dir {save_path} does not exist'
        logger.info(f' resuming run {save_path}')
    else:
        save_path = get_run_path(run_key=run, description=args.get('description'))

    # last_ckpt = get_last_("")
    # print(f'Resumingf from:', last_ckpt)

    seeds = args.get('seeds') or list(range(1, N + 1))  # --seeds on the command line, else 1..N
    logger.info(f' training seeds {seeds}')
    for seed in seeds:  # train one model per seed
        # making sure model gets different initialization every time!
        set_seed(seed); random.seed(seed); numpy.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

        time_start = datetime.now().strftime('%y-%m-%d_%H-%M-%S')
        logger.info(f' training of model with seed {seed} started at {time_start}')

        collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, 
            mlm=True, 
            mlm_probability=0.15,
        )

        training_args = get_training_args(
            run_name=f'{str(save_path).split('/')[-1]}/{seed}', 
            seed=seed, 
            **args,
        )

        model = BertForMaskedLM(bertconfig)

        nparams = count_parameters(model)
        args['n_params'] = nparams
        logger.info(f' model has {nparams:,} parameters')

        keys = ['bert.embeddings', 'bert.encoder', 'cls']

        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=[FisherCallback(keys=keys, batch_size=args['batch_size']), ThroughputCallback(max_length=args['max_length'])]
        )

        output_init = save_path / str(seed) / 'init'
        output_trained = save_path / str(seed) / 'trained'

        last_ckpt = get_last_checkpoint(training_args.output_dir) if resume_dir else None
        if resume_dir and last_ckpt is None:
            logger.fatal(f' --resume-dir given but no checkpoint found in {training_args.output_dir}')
            exit(1)

        if last_ckpt is None:  # fresh run; a resumed run keeps its original init
            trainer.save_model(output_dir=output_init)
            with open(output_init / 'configuration.txt', 'w') as c: c.write(str(args))
            logger.info(f' saved initialized model at {output_init}')

        logger.info(f' starting the training of model #{seed}' + (f' from {last_ckpt}' if last_ckpt else '') + '...')
        trainer.train(resume_from_checkpoint=last_ckpt)

        logger.info(f' model #{seed} trained')

        trainer.save_model(output_dir=output_trained)
        with open(output_trained / 'configuration.txt', 'w') as c: c.write(str(args))
        logger.info(f' saved trained model at {output_trained}')

        time_end = datetime.now().strftime('%y-%m-%d_%H-%M-%S')
        logger.info(f' training of model with seed {seed} started at {time_start} and ended at {time_end}')

        wandb.finish()
