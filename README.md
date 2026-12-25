
# Emojify — Emoji Prediction from Text using Deep Learning

An NLP project that predicts an appropriate emoji for a given sentence using pretrained GloVe word embeddings and neural networks.

This project implements two approaches from the Deep Learning Specialization by DeepLearning.AI:

- **Emojify V1:** Average Word Embeddings + Softmax Classifier
- **Emojify V2:** Pretrained GloVe Embeddings + LSTM Network

---

## 1. Project Overview

The objective is to predict one of five emojis based on the meaning of an input sentence.

| Class | Emoji |
|---|---|
| 0 | ❤️ |
| 1 | ⚾ |
| 2 | 😃 |
| 3 | 😞 |
| 4 | 🍴 |

### Example Predictions

| Input Sentence | Predicted Emoji |
|---|---|
| I love you | ❤️ |
| Let's play baseball | ⚾ |
| I am so happy | 😃 |
| This is so sad | 😞 |
| I want to eat | 🍴 |

## 2. Dataset

The project uses the Emojify dataset from the Deep Learning Specialization.

| Dataset | Examples |
|---|---:|
| Training | 132 |
| Testing | 56 |
| Number of classes | 5 |

The dataset contains short text sentences labelled with their corresponding emoji classes.

## 3. Pretrained Word Embeddings — GloVe

Both V1 and V2 use pretrained GloVe word embeddings.

**GloVe (Global Vectors for Word Representation)** converts words into dense numerical vectors that capture semantic relationships between words.

Configuration:

- GloVe 6B dataset
- 50-dimensional word vectors
- 400,000 vocabulary words

Each word is represented as:

\[
e_{\text{word}} \in \mathbb{R}^{50}
\]

### Download GloVe Embeddings

The GloVe embedding file is approximately **171 MB**, so it is intentionally not included in this repository.

Download it separately:

1. Visit the official Stanford GloVe website:
   https://nlp.stanford.edu/projects/glove/
2. Download `glove.6B.zip`.
3. Extract the ZIP file.
4. Locate `glove.6B.50d.txt`.
5. Upload this file to Google Colab before running the notebook.

**Required file:**

```text
glove.6B.50d.txt
```

The notebook uses this file to construct:

- `word_to_index`
- `index_to_word`
- `word_to_vec_map`

Without this file, the embedding-loading section of the notebook will not run.

## 4. Emojify V1 — Average Word Embeddings

### Architecture

```text
Input Sentence
      |
      v
Tokenization
      |
      v
Pretrained GloVe Embeddings
      |
      v
Average Word Vectors
      |
      v
50-D Sentence Representation
      |
      v
Softmax Classifier
      |
      v
Predicted Emoji
```

### How It Works

1. Convert every word into its pretrained 50-dimensional GloVe vector.
2. Calculate the average of all word vectors.
3. Pass the resulting sentence vector into a linear classifier.
4. Apply Softmax to predict one of the five emoji classes.

Mathematically:

\[
x_{\text{sentence}} =
\frac{1}{T}\sum_{t=1}^{T}e_t
\]

Where:

- \(T\) = number of words in the sentence.
- \(e_t\) = embedding of the word at position \(t\).

The classifier calculates:

\[
\hat{y} = \operatorname{softmax}(Wx+b)
\]

### Limitation

Averaging removes word order.

For example, sentences containing the same words in different orders can produce the same average representation.

Therefore, V1 has limited ability to understand sentence structure and context.

## 5. Emojify V2 — LSTM-based Sequence Model

V2 improves upon V1 by preserving the order of words.

Instead of averaging all word embeddings, it passes the sequence of embeddings into an LSTM network.

### Architecture

```text
Input Sentence
      |
      v
Tokenization
      |
      v
Word-to-Index Conversion
      |
      v
Pretrained GloVe Embedding Layer
      |
      v
Sequence of 50-D Word Vectors
      |
      v
LSTM (64 Units)
      |
      v
Dropout (0.5)
      |
      v
LSTM (64 Units)
      |
      v
Dropout (0.5)
      |
      v
Dense Layer (5 Units)
      |
      v
Softmax
      |
      v
Predicted Emoji
```

### How It Works

**1. Sentence to indices**

Each word is converted into its corresponding vocabulary index.

The sentence is represented as a fixed-length sequence of integers.

**2. Embedding layer**

The embedding layer maps each word index to its pretrained GloVe vector.

For a sentence containing 10 words:

\[
(10) \rightarrow (10,50)
\]

The model receives ten 50-dimensional word vectors in their original order.

**3. LSTM layers**

LSTM processes the sentence sequentially.

It maintains internal hidden and cell states and uses gates to control which information should be remembered, updated, or forgotten.

This helps the model learn word order and contextual relationships.

**4. Dropout**

Dropout randomly disables some units during training to reduce dependence on specific neurons and help prevent overfitting.

**5. Dense + Softmax**

The final Dense layer produces five class scores. Softmax converts them into probabilities.

### V1 vs V2

| Feature | V1 | V2 |
|---|---|---|
| Word embeddings | GloVe | GloVe |
| Sentence representation | Average vector | Ordered sequence |
| Word order | Lost | Preserved |
| Recurrent network | No | LSTM |
| Context learning | Limited | Better |
| Classifier | Softmax | LSTM + Dense + Softmax |

**Important:** Both models use pretrained GloVe embeddings. The main difference is how they process those embeddings.

## 6. Overfitting and Generalization

The dataset is relatively small for training an LSTM model.

During experiments, the model reached 100% training accuracy while validation accuracy remained significantly lower.

This indicated overfitting.

### Techniques Used to Reduce Overfitting

- Reduced LSTM units from 128 to 64 in each layer.
- Applied Dropout with a rate of 0.5.
- Used Adam optimizer with a learning rate of 0.0005.
- Used Early Stopping with patience 5.
- Separated training, validation, and test datasets.

### Early Stopping

Early Stopping stops training when validation loss does not improve for a specified number of epochs.

```python
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)
```

### Correct Evaluation Strategy

- **Training data:** Used to learn model parameters.
- **Validation data:** Used to monitor overfitting and select the model.
- **Test data:** Used only for final evaluation.

The test set should not be used as validation data during training.

## 7. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- TensorFlow / Keras
- Scikit-learn
- GloVe Pretrained Word Embeddings
- Google Colab

## 8. Repository Structure

```text
Emojify/
│
├── Emojify_Version.ipynb
├── README.md
│
└── data/
    ├── train_emoji.csv
    └── testing.csv
```

**Note:** The GloVe embedding file is intentionally excluded because of its large size. Download it separately from Stanford as explained above.

## 9. How to Run the Project

1. Clone or download this repository.
2. Open `Emojify_Version.ipynb` in Google Colab.
3. Upload the training and testing CSV files if they are not already included.
4. Download and extract `glove.6B.zip` from Stanford.
5. Upload `glove.6B.50d.txt` to Google Colab.
6. Execute the notebook cells in order.
7. Train and evaluate Emojify V1 and V2.

## 10. Key Learnings

Through this project, I explored:

- Word representation using pretrained GloVe embeddings.
- Converting sentences into numerical representations.
- Building a Softmax classifier from scratch.
- Understanding the limitations of average word embeddings.
- Building sequence models using LSTM.
- Understanding how LSTM captures sequential information.
- Using Dropout and Early Stopping to reduce overfitting.
- Evaluating models using training, validation, and test datasets.

## References

- [Deep Learning Specialization — DeepLearning.AI](https://www.coursera.org/specializations/deep-learning)
- [Stanford GloVe — Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/)
- [Understanding LSTM Networks — Christopher Olah](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [TensorFlow Keras Documentation](https://www.tensorflow.org/guide/keras)
