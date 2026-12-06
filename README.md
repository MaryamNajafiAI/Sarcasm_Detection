# MarSan at SemEval-2022 Task 6: iSarcasm detection with T5 and sequence learners

[![Paper](https://img.shields.io/badge/ACL%20Anthology-2022.semeval--1.137-176B70?style=flat-square)](https://aclanthology.org/2022.semeval-1.137/)
[![SemEval-2022 Task 6](https://img.shields.io/badge/SemEval--2022-Task%206%20iSarcasmEval-555?style=flat-square)](https://aclanthology.org/2022.semeval-1.111/)
[![Python 3.8](https://img.shields.io/badge/python-3.8-555?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

Code for our system in SemEval-2022 Task 6, **iSarcasmEval**: detecting *intended* sarcasm in English
and Arabic tweets, where the labels come from the authors of the tweets themselves.

| Subtask | Question |
|---|---|
| A | Is the tweet sarcastic? (English and Arabic) |
| B | Which kinds of ironic speech does it contain: sarcasm, irony, satire, understatement, overstatement, rhetorical question? (English) |
| C | Given a sarcastic tweet and a non-sarcastic rephrase of it, which one is sarcastic? (English and Arabic) |

## Approach

```mermaid
flowchart LR
    T[Tweet] --> E[T5 encoder]
    E --> X[Transformer encoder layer]
    X --> L[BiLSTM]
    L --> A[Attention]
    A --> P[Max-pool]
    P --> O[Output layer per subtask]
```

- One architecture serves all three subtasks; only the output layer changes.
- The transformer layer and BiLSTM read the T5 representations in both directions, and attention
  focuses on the tokens that carry the sarcasm.
- A class-weighted loss handles the imbalance between sarcastic and non-sarcastic tweets; Subtask B
  uses one binary head per category.

## Data

| Folder (`data/SemEval/`) | Train | Dev | Test |
|---|---|---|---|
| `Task_A_EN` | 3,121 | 347 | 1,400 |
| `Task_A_AR` | 2,481 | 373 | 1,400 |
| `Task_B` | 2,601 | 867 | 1,400 |
| `Task_C_EN` | 1,300 | 434 | 200 |
| `Task_C_AR` | – | – | 200 |

The data is not part of this repository: it belongs to the iSarcasmEval organisers and is shared under
their terms. Get the SemEval-2022 Task 6 data from [iSarcasmEval](https://github.com/iabufarha/iSarcasmEval)
and save each subtask as `data/SemEval/<folder>/train_data.csv`, `dev_data.csv` and `test_data.csv`;
the dev sets above were held out from the released training data.

The experiments with T5 pre-fine-tuning (`src/models/pretrain_t5.py`) also used public sarcasm corpora,
each under its own licence: the
[News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)
(`data/Kaggle/`), [ArSarcasm](https://github.com/iabufarha/ArSarcasm) (`data/ARSarcasm_ACL/`), iSarcasm
(Oprea and Magdy, ACL 2020; `data/iSarcasmTweet/`) and a sarcastic-tweet corpus from Kaggle
(`data/SarcasmTweetKaggle/`).

## Setup and training

```bash
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/trainer_task_a_sarcasm_detection.py      # Subtask A, English
```

Defaults: `t5-large` (any Hugging Face id or local directory via `--lm_model_path`), data from
`data/SemEval/Task_A_EN`, validation on its dev split, maximum length 100, learning rate 2e-5, early
stopping on validation loss. Every option is in
[`src/configuration/config.py`](src/configuration/config.py).

Subtask A is the maintained path. The Subtask B and C trainers and the inference scripts come from
the competition runs and refer to a few modules by their older names.

## Citation

```bibtex
@inproceedings{najafi-tavan-2022-marsan,
  title     = {{M}ar{S}an at {S}em{E}val-2022 Task 6: i{S}arcasm Detection via {T}5 and Sequence Learners},
  author    = {Najafi, Maryam and Tavan, Ehsan},
  booktitle = {Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)},
  year      = {2022},
  address   = {Seattle, United States},
  publisher = {Association for Computational Linguistics},
  pages     = {978--986},
  doi       = {10.18653/v1/2022.semeval-1.137}
}
```

## License

MIT. Team MarSan: [Maryam Najafi](https://github.com/MaryamNajafiAI) and [Ehsan Tavan](https://github.com/Ehsan-Tavan).
