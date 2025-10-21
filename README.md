# Hybrid-STS-Approach

python hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --stage1-tfidf 0 --stage1-jaccard 0 --stage1-wn 0 --save-dir ".\artifacts_CompleteDataset_Without_Pruning" --save-embed-model --limit 0

python hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --stage1-tfidf 0 --stage1-jaccard 0 --stage1-wn 0 --save-dir ".\artifacts_CompleteDataset_Without_Pruning" --save-embed-model --limit 0

python hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --save-dir ".\artifacts_CompleteDataset" --save-embed-model --limit 0

python hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --stage1-tfidf 0 --stage1-jaccard 0 --stage1-wn 0 --save-dir ".\artifacts_CompleteDataset_Without_Pruning" --save-embed-model --limit 0

python .\hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --stage1-tfidf 0 --stage1-jaccard 0 --stage1-wn 0  --save-dir ".\artifacts_without_Pruning" --save-embed-model

python .\hybrid_v2.py --use-official-splits --eval-test --model "sentence-transformers/all-MiniLM-L6-v2" --save-dir ".\artifacts" --save-embed-model

python hybrid_v2.py --model sentence-transformers/all-MiniLM-L6-v2 --limit 300 --use-official-splits --eval-test --stage1-tfidf 0.25 --stage1-jaccard 0.18 --stage1-wn 0.08

