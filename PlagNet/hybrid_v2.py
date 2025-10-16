"""Hybrid Similarity Pipeline (Stage 1 pruning + Stage 2 feature fusion)

Summary:
We first prune cheaply to find candidate sentence pairs using TF-IDF cosine, lemma Jaccard,
and a lightweight WordNet match ratio to retain high-recall candidates. For those, we compute
richer signals: multiple WordNet-based statistics (path & WUP similarity aggregates),
sentence embedding cosine + interaction features, TF-IDF cosine, lexical overlap,
character & fuzzy scores, POS histogram similarity, negation / antonym flags, and more.
A small supervised model (LightGBM / XGBoost / LogisticRegression fallback) learns to
combine these heterogeneous signals to predict a graded similarity score (STS style).

Dataset: sentence-transformers/stsb (columns: sentence1, sentence2, score in [0,1]).
Added flags:
  --use-official-splits : use provided train/validation/test instead of random split
  --eval-test           : after training, evaluate on test split (requires official splits)
"""

from __future__ import annotations
import os as _os  # early import for env flags
_os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
_os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TF INFO/WARNING/ERROR below FATAL
import os
import math
import argparse
import json
import random
import statistics
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from functools import lru_cache

# Dataset loader
try:
    from datasets import load_dataset
except ImportError:
    raise ImportError("Please install 'datasets' (pip install datasets)")

# NLP libs
import nltk
from nltk.corpus import wordnet as wn, stopwords
from nltk import pos_tag, word_tokenize

# Ensuring required NLTK data
for pkg in ["punkt", "averaged_perceptron_tagger", "wordnet", "stopwords"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

STOPWORDS = set(stopwords.words('english'))

# spaCy (optional for lemmatization)
try:
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
    except OSError:
        _NLP = None  # User can install model manually
except ImportError:
    _NLP = None

# Sentence embeddings
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("Please install sentence-transformers (pip install sentence-transformers)")

# Vectorization & ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split, KFold

# Optional gradient boosting
_HAS_LGBM = False
_HAS_XGB = False
try:
    import lightgbm as lgb
    _HAS_LGBM = True
except Exception:
    pass
try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    pass

# Optional fuzzy similarity
try:
    from Levenshtein import ratio as levenshtein_ratio
except Exception:
    levenshtein_ratio = None

NEGATION_WORDS = {"not", "no", "never", "none", "n't", "cannot", "neither", "nor"}

@dataclass
class CandidateThresholds:
    tfidf: float = 0.3
    jaccard: float = 0.2
    wordnet_match: float = 0.1

# ------------------ Utility & Preprocessing ------------------

def tokenize(text: str) -> List[str]:
    return [t for t in word_tokenize(text.lower()) if t.isalnum()]

def lemmatize(tokens: List[str]) -> List[str]:
    if _NLP:
        doc = _NLP(" ".join(tokens))
        return [tok.lemma_.lower() for tok in doc if tok.lemma_]
    # Fallback: crude lemma = token itself
    return tokens

POS_MAP = {
    'J': wn.ADJ,
    'N': wn.NOUN,
    'V': wn.VERB,
    'R': wn.ADV
}

@lru_cache(maxsize=100000)
def wordnet_synsets(token: str, tag: str):
    wn_pos = POS_MAP.get(tag[0])
    if wn_pos:
        return wn.synsets(token, pos=wn_pos)
    return []

# ------------------ WordNet Feature Functions ------------------

def wordnet_match_stats(tokens1: List[str], tokens2: List[str], pos_tags1, pos_tags2) -> Dict[str, float]:
    syn_map1 = {}
    for (w, tag) in pos_tags1:
        if w in STOPWORDS: continue
        syns = wordnet_synsets(w, tag)
        if syns:
            syn_map1[w] = syns
    syn_map2 = {}
    for (w, tag) in pos_tags2:
        if w in STOPWORDS: continue
        syns = wordnet_synsets(w, tag)
        if syns:
            syn_map2[w] = syns

    if not syn_map1 or not syn_map2:
        return {
            'sim_wordnet_max_avg': 0.0,
            'sim_wordnet_coverage': 0.0,
            'wup_similarity_max': 0.0,
            'wup_similarity_avg': 0.0,
            'top_k_noun_matches': 0.0,
            'top_k_verb_matches': 0.0,
            'antonym_flag': 0.0
        }

    best_sims = []
    wup_sims = []
    noun_matches = 0
    verb_matches = 0
    antonym_flag = 0

    for w1, syns1 in syn_map1.items():
        local_best = 0.0
        local_wup_best = 0.0
        for w2, syns2 in syn_map2.items():
            for s1 in syns1:
                for s2 in syns2:
                    try:
                        ps = s1.path_similarity(s2)
                        if ps and ps > local_best:
                            local_best = ps
                        ws = s1.wup_similarity(s2)
                        if ws and ws > local_wup_best:
                            local_wup_best = ws
                        # antonyms check
                        if not antonym_flag:
                            for lemma in s1.lemmas():
                                for ant in lemma.antonyms():
                                    if ant.name().lower() == w2:
                                        antonym_flag = 1
                                        break
                                if antonym_flag:
                                    break
                    except Exception:
                        continue
        if local_best > 0:
            best_sims.append(local_best)
        if local_wup_best > 0:
            wup_sims.append(local_wup_best)
        # POS-based match counts
        for (tok, tag) in pos_tags1:
            if tok == w1 and tag.startswith('N') and local_best > 0.6:
                noun_matches += 1
            if tok == w1 and tag.startswith('V') and local_best > 0.6:
                verb_matches += 1

    coverage = len(best_sims) / max(1, len(syn_map1))
    return {
        'sim_wordnet_max_avg': float(np.mean(best_sims)) if best_sims else 0.0,
        'sim_wordnet_coverage': coverage,
        'wup_similarity_max': float(np.max(wup_sims)) if wup_sims else 0.0,
        'wup_similarity_avg': float(np.mean(wup_sims)) if wup_sims else 0.0,
        'top_k_noun_matches': float(noun_matches),
        'top_k_verb_matches': float(verb_matches),
        'antonym_flag': float(antonym_flag)
    }

# ------------------ Surface / Lexical Features ------------------

def lexical_overlap_features(lemmas1: List[str], lemmas2: List[str], tfidf_vec1, tfidf_vec2, feature_names: List[str]) -> Dict[str, float]:
    set1 = set([l for l in lemmas1 if l not in STOPWORDS])
    set2 = set([l for l in lemmas2 if l not in STOPWORDS])
    inter = set1 & set2
    union = set1 | set2
    jaccard = len(inter) / len(union) if union else 0.0

    # word count ratio
    ratio = len(set1) / len(set2) if len(set2) > 0 else 0.0
    if ratio > 1:
        ratio = 1 / ratio  # keeping in (0,1]

    # TF-IDF cosine (vectors are sparse)
    tfidf_cos = float(cosine_similarity(tfidf_vec1, tfidf_vec2)[0][0])

    # top-k overlap (k=5)
    k = 5
    # Extract top tfidf indices per doc
    def topk(vec, k):
        row = vec.toarray()[0]
        idxs = np.argsort(row)[-k:]
        return {feature_names[i] for i in idxs if row[i] > 0}
    top1 = topk(tfidf_vec1, k)
    top2 = topk(tfidf_vec2, k)
    topk_overlap = len(top1 & top2)

    return {
        'jaccard_lemma': jaccard,
        'word_count_ratio': ratio,
        'tfidf_cosine': tfidf_cos,
        'tfidf_topk_overlap': float(topk_overlap),
        'common_lemma_count': float(len(inter))
    }

# POS histogram similarity

def pos_histogram_similarity(pos_tags1, pos_tags2) -> float:
    def hist(tags):
        d = {}
        total = 0
        for _, t in tags:
            key = t[0]
            d[key] = d.get(key, 0) + 1
            total += 1
        return {k: v / total for k, v in d.items()} if total else {}
    h1 = hist(pos_tags1)
    h2 = hist(pos_tags2)
    if not h1 or not h2:
        return 0.0
    keys = set(h1) | set(h2)
    num = 0.0
    den1 = 0.0
    den2 = 0.0
    for k in keys:
        v1 = h1.get(k, 0.0)
        v2 = h2.get(k, 0.0)
        num += v1 * v2
        den1 += v1 * v1
        den2 += v2 * v2
    if den1 == 0 or den2 == 0:
        return 0.0
    return num / math.sqrt(den1 * den2)

# Negation & simple char similarity

def negation_flag(s1: str, s2: str) -> float:
    toks = set(tokenize(s1) + tokenize(s2))
    return 1.0 if toks & NEGATION_WORDS else 0.0

def char_similarity(s1: str, s2: str) -> float:
    if levenshtein_ratio:
        return float(levenshtein_ratio(s1, s2))
    # fallback: normalized length difference inverse
    return 1.0 - (abs(len(s1) - len(s2)) / max(1, max(len(s1), len(s2))))

# Embedding interaction features

def embedding_interactions(vec1: np.ndarray, vec2: np.ndarray) -> Dict[str, float]:
    diff = np.abs(vec1 - vec2)
    prod = vec1 * vec2
    return {
        'emb_diff_mean': float(diff.mean()),
        'emb_diff_max': float(diff.max()),
        'emb_prod_mean': float(prod.mean()),
        'emb_prod_max': float(prod.max())
    }

# ------------------ Candidate Generation (Stage 1) ------------------

def generate_candidates(df: pd.DataFrame, _: Any, vectorizer: TfidfVectorizer, thresholds: CandidateThresholds) -> pd.DataFrame:
    """Filter rows by cheap OR-based pruning tests.
    Since STS already gives explicit pairs, we only decide whether to keep them.
    Returns a DataFrame subset preserving original order.
    """
    kept_indices = []
    passed_flags = []
    for idx, row in df.iterrows():
        s1 = row['sentence1']
        s2 = row['sentence2']
        toks1 = tokenize(s1)
        toks2 = tokenize(s2)
        lem1 = set(lemmatize(toks1)) - STOPWORDS
        lem2 = set(lemmatize(toks2)) - STOPWORDS
        jacc = len(lem1 & lem2) / len(lem1 | lem2) if (lem1 | lem2) else 0.0
        tf1 = vectorizer.transform([s1])
        tf2 = vectorizer.transform([s2])
        tfidf_cos = float(cosine_similarity(tf1, tf2)[0][0])
        # coarse wordnet lemma overlap ratio (only counting lemmas that have at least one synset)
        wn_total = 0
        wn_overlap = 0
        for w in lem1:
            syns = wn.synsets(w)
            if not syns:
                continue
            wn_total += 1
            if w in lem2:
                wn_overlap += 1
        wn_match = wn_overlap / wn_total if wn_total else 0.0
        passed = (tfidf_cos >= thresholds.tfidf) or (jacc >= thresholds.jaccard) or (wn_match >= thresholds.wordnet_match)
        if passed:
            kept_indices.append(idx)
            passed_flags.append(True)
    pruned = df.loc[kept_indices].copy()
    pruned['cheap_pass'] = passed_flags
    return pruned

# ------------------ Full Feature Assembly (Stage 2) ------------------

def build_features(df: pd.DataFrame, vectorizer: TfidfVectorizer, embed_model: SentenceTransformer) -> pd.DataFrame:
    feature_rows = []
    feature_names = vectorizer.get_feature_names_out()
    sentences_cache = {}
    embeddings_cache = {}
    for idx, row in df.iterrows():
        s1 = row['sentence1']
        s2 = row['sentence2']
        score = row.get('score', None)
        # tokenize & POS
        toks1 = tokenize(s1)
        toks2 = tokenize(s2)
        pos1 = pos_tag(toks1)
        pos2 = pos_tag(toks2)
        lemmas1 = lemmatize(toks1)
        lemmas2 = lemmatize(toks2)
        tf1 = vectorizer.transform([s1])
        tf2 = vectorizer.transform([s2])
        # WordNet features
        wn_feats = wordnet_match_stats(toks1, toks2, pos1, pos2)
        # Lexical features
        lex_feats = lexical_overlap_features(lemmas1, lemmas2, tf1, tf2, feature_names)
        pos_hist_sim = pos_histogram_similarity(pos1, pos2)
        neg_flag = negation_flag(s1, s2)
        char_sim = char_similarity(s1, s2)
        # length / stopword ratio diff
        sw_ratio1 = sum(t in STOPWORDS for t in toks1) / max(1, len(toks1))
        sw_ratio2 = sum(t in STOPWORDS for t in toks2) / max(1, len(toks2))
        stopword_ratio_diff = abs(sw_ratio1 - sw_ratio2)
        sent_len_diff = abs(len(toks1) - len(toks2))

        # Embeddings (cache per sentence)
        if s1 not in embeddings_cache:
            embeddings_cache[s1] = embed_model.encode(s1, show_progress_bar=False, convert_to_numpy=True)
        if s2 not in embeddings_cache:
            embeddings_cache[s2] = embed_model.encode(s2, show_progress_bar=False, convert_to_numpy=True)
        e1 = embeddings_cache[s1]
        e2 = embeddings_cache[s2]
        emb_cos = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9))
        emb_feats = embedding_interactions(e1, e2)

        row_feats = {
            'emb_cosine': emb_cos,
            'pos_hist_sim': pos_hist_sim,
            'negation_flag': neg_flag,
            'char_similarity': char_sim,
            'stopword_ratio_diff': stopword_ratio_diff,
            'sentence_length_diff': float(sent_len_diff)
        }
        row_feats.update(wn_feats)
        row_feats.update(lex_feats)
        row_feats.update(emb_feats)
        if score is not None:
            row_feats['label'] = float(score)
        feature_rows.append(row_feats)
    return pd.DataFrame(feature_rows)

# ------------------ Model Training ------------------

def train_model(features: pd.DataFrame, use_gbm: bool = True, seed: int = 42):
    # keeping DataFrame to preserve feature names for model wrappers that use them
    X = features.drop(columns=['label'])
    y = features['label'].values
    model = None
    if use_gbm and _HAS_LGBM:
        model = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            verbose=-1
        )
        model.fit(X, y)
        return model, 'lightgbm'
    if use_gbm and _HAS_XGB:
        model = xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective='reg:squarederror',
            random_state=seed,
            verbosity=0
        )
        model.fit(X, y)
        return model, 'xgboost'
    # fallback
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(X, y > 0.5)  # classification fallback
    return model, 'logreg_cls'

# Evaluation

def evaluate_model(model, features: pd.DataFrame, model_type: str):
    X = features.drop(columns=['label'])
    y = features['label'].values
    if model_type == 'logreg_cls':
        preds_prob = model.predict_proba(X)[:,1]
        preds = preds_prob  # using probability as score
    else:
        preds = model.predict(X)
    try:
        pear = pearsonr(y, preds)[0]
    except Exception:
        pear = float('nan')
    try:
        spear = spearmanr(y, preds)[0]
    except Exception:
        spear = float('nan')
    rmse = math.sqrt(mean_squared_error(y, preds))
    return {'pearson': pear, 'spearman': spear, 'rmse': rmse}

# ------------------ Main Runner ------------------

def main():
    parser = argparse.ArgumentParser(description='Hybrid STS Feature Fusion Pipeline')
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2', help='SentenceTransformer model name')
    parser.add_argument('--limit', type=int, default=2000, help='Limit number of training samples (applies to train only unless using official splits)')
    parser.add_argument('--dev-size', type=float, default=0.2, help='Dev split fraction when not using official splits')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-gbm', action='store_true', help='Disable gradient boosting models')
    parser.add_argument('--stage1-tfidf', type=float, default=0.3)
    parser.add_argument('--stage1-jaccard', type=float, default=0.2)
    parser.add_argument('--stage1-wn', type=float, default=0.1)
    parser.add_argument('--use-official-splits', action='store_true', help='Use dataset validation as dev and test as final evaluation set')
    parser.add_argument('--eval-test', action='store_true', help='Evaluate on test split (only meaningful with --use-official-splits)')
    parser.add_argument('--save-dir', type=str, default='', help='If set, saves trained model, vectorizer, and manifest to this directory')
    parser.add_argument('--save-embed-model', action='store_true', help='Also save SentenceTransformer weights locally (otherwise only name is stored)')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print('[*] Loading dataset...')
    ds = load_dataset('sentence-transformers/stsb')

    train_raw = pd.DataFrame(ds['train'])
    val_raw = pd.DataFrame(ds['validation']) if 'validation' in ds else None
    test_raw = pd.DataFrame(ds['test']) if 'test' in ds else None

    # Score validation / normalization to [0,1]
    def normalize_scores(df: pd.DataFrame):
        if df['score'].max() > 1.01:  
            df['score'] = df['score'] / df['score'].max()
        df['score'] = df['score'].clip(0,1)
        return df
    train_raw = normalize_scores(train_raw)
    if val_raw is not None:
        val_raw = normalize_scores(val_raw)
    if test_raw is not None:
        test_raw = normalize_scores(test_raw)

    if args.use_official_splits:
        if args.limit and args.limit < len(train_raw):
            train_part = train_raw.sample(args.limit, random_state=args.seed)
        else:
            train_part = train_raw
        dev_part = val_raw if val_raw is not None else train_part.sample(frac=args.dev_size, random_state=args.seed)
    else:
        # custom split
        base = train_raw
        if args.limit and args.limit < len(base):
            base = base.sample(args.limit, random_state=args.seed)
        from sklearn.model_selection import train_test_split
        train_part, dev_part = train_test_split(base, test_size=args.dev_size, random_state=args.seed)

    print(f'    Train size: {len(train_part)}, Dev size: {len(dev_part)}')

    print('[*] Fitting TF-IDF vectorizer on train sentences...')
    vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1,2))
    vectorizer.fit(train_part['sentence1'].tolist() + train_part['sentence2'].tolist())

    thresholds = CandidateThresholds(args.stage1_tfidf, args.stage1_jaccard, args.stage1_wn)
    print('[*] Stage 1 pruning (train)...')
    pruned_train = generate_candidates(train_part, None, vectorizer, thresholds)
    print('[*] Stage 1 pruning (dev)...')
    pruned_dev = generate_candidates(dev_part, None, vectorizer, thresholds)
    recall_train = len(pruned_train) / len(train_part) if len(train_part) else 0
    recall_dev = len(pruned_dev) / len(dev_part) if len(dev_part) else 0
    print(f'    Retained {len(pruned_train)}/{len(train_part)} train pairs (pseudo-recall={recall_train:.3f})')
    print(f'    Retained {len(pruned_dev)}/{len(dev_part)} dev pairs (pseudo-recall={recall_dev:.3f})')

    print('[*] Loading embedding model...')
    embed_model = SentenceTransformer(args.model)

    print('[*] Building features (train)...')
    feat_train = build_features(pruned_train, vectorizer, embed_model)
    print('[*] Building features (dev)...')
    feat_dev = build_features(pruned_dev, vectorizer, embed_model)

    print('[*] Training model...')
    model, model_type = train_model(feat_train, use_gbm=not args.no_gbm, seed=args.seed)
    print(f'    Model type: {model_type}')

    print('[*] Evaluating (train)...')
    metrics_train = evaluate_model(model, feat_train, model_type)
    print('[TRAIN]', metrics_train)
    print('[*] Evaluating (dev)...')
    metrics_dev = evaluate_model(model, feat_dev, model_type)
    print('[DEV]  ', metrics_dev)

    # ---------- Optional: Saving artifacts for later inference ----------
    if args.save_dir:
        save_path = Path(args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save supervised model (joblib)
        model_file = save_path / 'supervised_model.joblib'
        joblib.dump(model, model_file)

        # Save TF-IDF vectorizer (joblib)
        vec_file = save_path / 'tfidf_vectorizer.joblib'
        joblib.dump(vectorizer, vec_file)

        # (Optional) save SentenceTransformer weights
        st_name = args.model
        if args.save_embed_model:
            st_dir = save_path / 'sentence_transformer'
            st_dir.mkdir(exist_ok=True)
            try:
                embed_model.save(str(st_dir))
            except Exception as e:
                print(f"[!] Warning: failed to save SentenceTransformer weights: {e}")

        # Save thresholds, feature columns, and metadata
        feature_cols = [c for c in feat_train.columns if c != 'label']
        manifest = {
            'model_type': model_type,
            'sentence_transformer': st_name,
            'saved_sentence_transformer': bool(args.save_embed_model),
            'stage1_thresholds': {
                'tfidf': float(args.stage1_tfidf),
                'jaccard': float(args.stage1_jaccard),
                'wordnet_match': float(args.stage1_wn)
            },
            'feature_columns': feature_cols,
            'notes': 'Artifacts produced by hybrid_v2.py; reload vectorizer and model, then rebuild features identically before predict.'
        }
        with open(save_path / 'manifest.json', 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2)

        print(f"[*] Artifacts saved to: {save_path}")

    if args.eval_test and args.use_official_splits and test_raw is not None:
        print('[*] Stage 1 pruning (test)...')
        pruned_test = generate_candidates(test_raw, None, vectorizer, thresholds)
        print('[*] Building features (test)...')
        feat_test = build_features(pruned_test, vectorizer, embed_model)
        print('[*] Evaluating (test)...')
        metrics_test = evaluate_model(model, feat_test, model_type)
        print('[TEST] ', metrics_test)

    if model_type == 'lightgbm':
        imp = model.feature_importances_
        cols = [c for c in feat_train.columns if c != 'label']
        top_idx = np.argsort(imp)[-15:][::-1]
        print('\nTop Feature Importances:')
        for i in top_idx:
            print(f'  {cols[i]}: {imp[i]}')

    print('Done.')

if __name__ == '__main__':
    main()
