# Code adapted from https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py

import numpy as np
import random
import torch
from datasets import load_dataset



# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

# Load and process wikitext2 dataset
def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    # Load train and test datasets
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    # Encode datasets
    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


# Load and process c4 dataset
def get_c4(nsamples, seed, seqlen, tokenizer):
    random.seed(seed)

    train_stream = load_dataset(
        'allenai/c4',
        'en',
        split='train',
        streaming=True
    )

    val_stream = load_dataset(
        'allenai/c4',
        'en',
        split='validation',
        streaming=True
    )

    # ------------------------
    # Build training samples
    # ------------------------
    trainloader = []
    buffer = ""

    for example in train_stream:
        text = example['text'].strip()
        if len(text) < 50:
            continue

        buffer += " " + text

        # tokenize buffer
        enc = tokenizer(buffer, return_tensors='pt')
        input_ids = enc.input_ids

        # keep extracting chunks
        while input_ids.shape[1] >= seqlen and len(trainloader) < nsamples:
            inp = input_ids[:, :seqlen]
            tar = inp.clone()
            tar[:, :-1] = -100

            trainloader.append((inp, tar))

            input_ids = input_ids[:, seqlen:]
            buffer = tokenizer.decode(input_ids[0], skip_special_tokens=True)

        if len(trainloader) >= nsamples:
            break

    # ------------------------
    # Build validation set
    # ------------------------
    val_texts = []
    for i, example in enumerate(val_stream):
        text = example['text'].strip()
        if len(text) > 0:
            val_texts.append(text)
        if len(val_texts) >= 1100:
            break

    valenc = tokenizer(" ".join(val_texts), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc

# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if "c4" in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)