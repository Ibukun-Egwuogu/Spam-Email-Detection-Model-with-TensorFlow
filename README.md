# Spam Email Detection with TensorFlow

A deep learning classifier that labels emails as spam or ham, built with an embedding layer and an LSTM so the model reads word order rather than word presence alone.

## Overview

Spam messages are unsolicited emails sent in bulk. Classifying them automatically keeps an inbox clear without manual sorting.

This project takes a labelled corpus of email text, balances it, cleans it down to the words that carry signal, converts it into padded numeric sequences, and trains a recurrent neural network to classify it. The model reaches 98.50 per cent accuracy on held out data.

## Dataset

A labelled spam and ham email corpus of 5,171 messages across four columns. The classes are imbalanced in favour of ham, so the majority class is randomly downsampled to match the spam count before training, producing a balanced corpus.

## Pipeline

**Balancing.** The ham class is downsampled to the size of the spam class with a fixed random state. Simple, and viable here because the minority class is large enough to train on. The cost is that a sizeable portion of the ham text is discarded.

**Text cleaning.** Three steps in sequence: removing the subject marker that prefixes every message and therefore carries no discriminating information, stripping punctuation, and removing English stopwords. Each step discards information deliberately, reducing the vocabulary to the words that actually separate the classes.

**Visual inspection.** Word clouds generated separately for each class, giving a direct visual read on how the two vocabularies differ.

**Tokenisation and padding.** The data is split before the tokeniser is fitted, so the test vocabulary cannot influence the word index. The tokeniser finds 39,840 distinct words. Sequences are padded and truncated to a fixed length of 100 tokens.

## Model

| Layer | Output shape | Parameters |
| --- | --- | --- |
| Embedding | (None, 100, 32) | 1,274,912 |
| LSTM (16 units) | (None, 16) | 3,136 |
| Dense (32, relu) | (None, 32) | 544 |
| Dense (1, sigmoid) | (None, 1) | 33 |

Total: 1,278,625 trainable parameters, 4.88 MB.

The embedding layer learns a 32 dimensional vector per word, with zero masking enabled so padding is ignored rather than treated as real tokens. The LSTM reads those vectors in sequence, which is what allows the model to respond to word order. Compiled with binary crossentropy and the Adam optimiser.

## Training and Results

Trained for a maximum of 20 epochs at batch size 32, with two callbacks. `EarlyStopping` monitors validation accuracy with a patience of three and restores the best weights. `ReduceLROnPlateau` halves the learning rate when validation loss stalls.

Training stopped at epoch 8. The best validation accuracy was reached at epoch 5 and those weights were restored, so the retained model is the epoch 5 version.

| Metric | Value |
| --- | --- |
| Accuracy on held out data | 98.50 per cent |
| Loss on held out data | 0.0745 |
| Training accuracy, retained model | 99.92 per cent |

The gap of roughly 1.4 percentage points between training and held out performance indicates mild overfitting, which is exactly what the early stopping callback exists to contain.

## Repository Structure

```
.
├── Spam Email Detection model with TensorFlow by Egwuogu Ibukun.ipynb                  # the full pipeline, eight steps
├── Spam Email Detection Machine Learning Model by Egwuogu Ibukun Documentation.docx    # technical write up of each decision
├── Spam_ham_dataset.csv                                                                # the labelled email corpus
└── README.md
```

## Running the Notebook

```bash
pip install pandas numpy tensorflow scikit-learn nltk wordcloud matplotlib seaborn jupyter
jupyter notebook "Spam Email Detection model with TensorFlow by Egwuogu Ibukun.ipynb"
```

The notebook downloads the NLTK stopwords corpus on first run. Keep `Spam_ham_dataset.csv` in the same directory as the notebook, since it is read with a relative path.

Installing TensorFlow into a dedicated virtual environment is strongly recommended. A broken numpy installation in a base environment will surface as a misleading TensorFlow import error.

## A Note on the Evaluation

The held out set is passed to `fit` as the validation data. The same 20 per cent therefore serves both as the validation set used by early stopping to select an epoch and as the test set for the final evaluation, which is why the reported test accuracy matches the epoch 5 validation accuracy exactly.

The figure is therefore best read as a validation score rather than a fully held out test score. A three way split would produce a cleaner number, most likely still high. This is documented rather than silently corrected because the reported accuracy should be understood for what it measures.

## Author

**Ibukun Egwuogu**

Data analyst and Power BI developer working in Python, SQL and Power BI.
