"""
Transformer-only STSB comparison.

Evaluates the following for each specified Transformer model on STSB dev/test:
- Dev Pearson (r)
- Test Pearson (r)
- Test Spearman (rho)
- Test RMSE

Supported model types:
- SentenceTransformer models (e.g., sentence-transformers/all-MiniLM-L6-v2)
- HuggingFace encoder models via AutoModel (BERT, RoBERTa, DistilBERT, etc.)
- T5/Flan-T5 (encoder output pooled)

Run (from the PlagNet directory):
    python .\compare_models.py \
        --models "sentence-transformers/all-MiniLM-L6-v2" "sentence-transformers/all-mpnet-base-v2" \
                         "sentence-transformers/all-distilroberta-v1" "bert-base-uncased" "roberta-base" \
                         "distilbert-base-uncased" "google/flan-t5-base"
"""

from __future__ import annotations
import os as _os
_os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
_os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoTokenizer, AutoModel, T5Tokenizer, T5Model


def normalize_scores(df: pd.DataFrame) -> pd.DataFrame:
    if df['score'].max() > 1.01:
        df['score'] = df['score'] / df['score'].max()
    df['score'] = df['score'].clip(0, 1)
    return df


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _encode_hf(sentences: List[str], model_name: str, device: str) -> np.ndarray:
    # T5 family needs encoder access; others use AutoModel
    if model_name.startswith('google/flan-t5') or model_name.startswith('t5-'):
        tokenizer = T5Tokenizer.from_pretrained(model_name)
        model = T5Model.from_pretrained(model_name).to(device)
        model.eval()
        with torch.no_grad():
            enc = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt').to(device)
            outputs = model.encoder(**enc)
            last_hidden = outputs.last_hidden_state
            pooled = _mean_pool(last_hidden, enc['attention_mask'])
            return pooled.detach().cpu().numpy()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()
        with torch.no_grad():
            enc = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt').to(device)
            outputs = model(**enc)
            last_hidden = outputs.last_hidden_state
            pooled = _mean_pool(last_hidden, enc['attention_mask'])
            return pooled.detach().cpu().numpy()


def eval_transformer(model_name: str, dev_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, float]:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    is_st = model_name.startswith('sentence-transformers/')

    def encode_all(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        uniq = pd.unique(df[['sentence1', 'sentence2']].values.ravel())
        emb_map: Dict[str, np.ndarray] = {}
        if is_st:
            st = SentenceTransformer(model_name)
            embs = st.encode(uniq.tolist(), show_progress_bar=False, convert_to_numpy=True)
            for s, v in zip(uniq, embs):
                emb_map[s] = v
        else:
            batch = 256
            vals = []
            for i in range(0, len(uniq), batch):
                chunk = uniq[i:i+batch].tolist()
                vals.append(_encode_hf(chunk, model_name, device))
            full = np.vstack(vals)
            for s, v in zip(uniq, full):
                emb_map[s] = v
        y = df['score'].to_numpy(dtype=np.float64)
        sims = []
        for _, row in df.iterrows():
            e1 = emb_map[row['sentence1']]
            e2 = emb_map[row['sentence2']]
            cos = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9))
            sims.append(max(0.0, cos))
        return np.array(sims, dtype=np.float64), y

    dev_pred, dev_y = encode_all(dev_df)
    test_pred, test_y = encode_all(test_df)

    dev_pear = pearsonr(dev_y, dev_pred)[0]
    test_pear = pearsonr(test_y, test_pred)[0]
    test_spear = spearmanr(test_y, test_pred)[0]
    test_rmse = float(np.sqrt(mean_squared_error(test_y, test_pred)))
    return {
        'dev_pearson': float(dev_pear),
        'test_pearson': float(test_pear),
        'test_spearman': float(test_spear),
        'test_rmse': test_rmse,
    }


def main():
    parser = argparse.ArgumentParser(description='Compare Transformer models on STSB dev/test.')
    parser.add_argument('--models', nargs='*', default=[
        'sentence-transformers/all-MiniLM-L6-v2',
        'sentence-transformers/all-mpnet-base-v2',
        'sentence-transformers/all-distilroberta-v1',
        'bert-base-uncased',
        'roberta-base',
        'distilbert-base-uncased',
        'google/flan-t5-base',
    ])
    args = parser.parse_args()

    print('[*] Loading STSB...')
    ds = load_dataset('sentence-transformers/stsb')
    dev_df = normalize_scores(pd.DataFrame(ds['validation']))
    test_df = normalize_scores(pd.DataFrame(ds['test']))

    results: List[Tuple[str, Dict[str, float]]] = []
    for name in args.models:
        try:
            print('[*] Evaluating:', name)
            m = eval_transformer(name, dev_df, test_df)
            results.append((name, m))
        except Exception as e:
            print(f'[!] Failed: {name}: {e}')

    print('\nSummary (Dev Pearson, Test Pearson, Test Spearman, Test RMSE):')
    for name, m in results:
        print(f'- {name:40s}  Dev r={m["dev_pearson"]:.3f} | Test r={m["test_pearson"]:.3f} | Test ρ={m["test_spearman"]:.3f} | Test RMSE={m["test_rmse"]:.3f}')


if __name__ == '__main__':
    main()
