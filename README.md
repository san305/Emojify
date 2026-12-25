
<div align="center">

# 💬 Emojify
### Text → Meaning → Emoji ❤️

**An NLP project using pretrained GloVe embeddings, Softmax and LSTM networks to predict emojis from text.**

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![NLP](https://img.shields.io/badge/Domain-NLP-purple)
![Model](https://img.shields.io/badge/Models-V1%20%7C%20V2-success)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow?logo=googlecolab)

</div>

---

## ✨ 01. What is Emojify?

Can a machine understand the meaning of a sentence and select an appropriate emoji?

That's what this project explores.

Given a sentence, the model predicts one of five possible emojis.

<div align="center">

| ❤️ | ⚾ | 😃 | 😞 | 🍴 |
|:---:|:---:|:---:|:---:|:---:|
| Love | Baseball | Happy | Sad | Food |

</div>

### Example

| Input | Prediction |
|---|---|
| I love you | ❤️ |
| Let's play baseball | ⚾ |
| I am feeling great today | 😃 |
| This is so disappointing | 😞 |
| I want to eat something | 🍴 |

---

## 🧠 02. Two Approaches, One Problem

This project implements two different ways to understand text.

<details>
<summary><b>V1 — Average Word Embeddings + Softmax</b></summary>

- Convert each word into a pretrained GloVe vector.
- Average all word vectors.
- Pass the sentence representation through a Softmax classifier.

**Key limitation:** Averaging removes word order.

</details>

<details>
<summary><b>V2 — GloVe + LSTM</b></summary>

- Convert words into vocabulary indices.
- Retrieve their pretrained GloVe embeddings.
- Pass the ordered sequence through two LSTM layers.
- Predict the emoji using Dense + Softmax.

**Key improvement:** LSTM processes words sequentially and can learn contextual information.

</details>

---

## ⚙️ 03. Model Architecture

### V1 — Average Embedding Model

```mermaid
flowchart TD
    A(["📝 Input Sentence"]) --> B["Tokenization"]
    B --> C["GloVe Word Embeddings"]
    C --> D["Average Word Vectors"]
    D --> E["50-D Sentence Vector"]
    E --> F["Linear Layer"]
    F --> G["Softmax"]
    G --> H(["❤️ Predicted Emoji"])

    style A fill:#2563eb,color:#fff
    style H fill:#16a34a,color:#fff
    style C fill:#7c3aed,color:#fff
```

**Mathematical representation**

The sentence vector is the average of its word embeddings:

\[
x = \frac{1}{T}\sum_{t=1}^{T}e_t
\]

The classifier predicts:

\[
\hat{y} = \operatorname{softmax}(Wx+b)
\]

Where:
- \(T\): Number of words.
- \(e_t\): GloVe embedding of word \(t\).
- \(W,b\): Trainable classifier parameters.

### V2 — LSTM Model

```mermaid
flowchart TD
    A(["📝 Input Sentence"]) --> B["Tokenization"]
    B --> C["Word to Index Conversion"]
    C --> D["Padding to Fixed Length"]
    D --> E["Pretrained GloVe Embedding Layer"]
    E --> F["Sequence of Word Vectors"]
    F --> G["LSTM Layer 1 · 64 Units"]
    G --> H["Dropout · 0.5"]
    H --> I["LSTM Layer 2 · 64 Units"]
    I --> J["Dropout · 0.5"]
    J --> K["Dense · 5 Units"]
    K --> L["Softmax"]
    L --> M(["🎯 Predicted Emoji"])

    style A fill:#2563eb,color:#fff
    style E fill:#7c3aed,color:#fff
    style G fill:#9333ea,color:#fff
    style I fill:#9333ea,color:#fff
    style M fill:#16a34a,color:#fff
```

### What changes between V1 and V2?

| Property | V1 | V2 |
|---|---|---|
| Input representation | Average embedding | Embedding sequence |
| Word order | Lost | Preserved |
| Main network | Linear classifier | LSTM |
| Context | Limited | Sequential context |
| Output | Softmax | Dense + Softmax |

---

## 🔬 04. Understanding the Embedding Layer

Both models use **GloVe 6B — 50-dimensional embeddings**.

Each word is converted into a vector:

\[
\text{Word} \rightarrow \mathbb{R}^{50}
\]

For example:

```text
"I love machine learning"

       GloVe
         |
         ▼
    I  → [50 numbers]
 love  → [50 numbers]
machine→ [50 numbers]
learning→[50 numbers]
```

In V1, these vectors are averaged.

In V2, their original sequence is preserved and passed to the LSTM.

### GloVe configuration

| Property | Value |
|---|---|
| Embedding source | GloVe 6B |
| Dimensions | 50 |
| Vocabulary | 400,000 words |
| Embedding file | `glove.6B.50d.txt` |
| Embedding training | Frozen (`trainable=False`) |

> ⚠️ **Important:** The GloVe file is approximately 171 MB and is not included in this repository.

### Download GloVe

1. Visit [Stanford GloVe](https://nlp.stanford.edu/projects/glove/).
2. Download `glove.6B.zip`.
3. Extract the ZIP file.
4. Upload `glove.6B.50d.txt` to Google Colab.

---

## 📊 05. Dataset

The project uses the Emojify dataset from the Deep Learning Specialization.

| Dataset | Samples |
|---|---:|
| Training | 132 |
| Testing | 56 |
| Classes | 5 |

The dataset contains short sentences mapped to five emoji categories.

---

## 🧪 06. Experiments & Generalization

The LSTM model can memorize a small training dataset without learning patterns that generalize well.

During the initial experiment:

- Training accuracy reached 100%.
- Validation accuracy remained lower.
- The difference indicated overfitting.

### Regularization and training strategy

| Technique | Configuration |
|---|---|
| LSTM units | 64 per layer |
| Dropout | 0.5 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Early stopping | Patience = 5 |
| Loss | Categorical Crossentropy |

### Correct evaluation workflow

```mermaid
flowchart TD
    A["Original Training Dataset"] --> B["Train / Validation Split"]
    B --> C["Training Subset"]
    B --> D["Validation Subset"]
    C --> E["Train Model"]
    D --> F["Monitor Validation Loss"]
    E --> F
    F --> G["Early Stopping"]
    G --> H["Restore Best Weights"]
    H --> I["Evaluate on Untouched Test Set"]

    style A fill:#2563eb,color:#fff
    style I fill:#16a34a,color:#fff
```

The test set must remain untouched during training and model selection.

---

## 🛠️ 07. Tech Stack

<div align="center">

| Technology | Purpose |
|---|---|
| Python | Programming |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Visualization |
| TensorFlow / Keras | Deep learning models |
| Scikit-learn | Data splitting and evaluation |
| GloVe | Pretrained word embeddings |
| Google Colab | Development environment |

</div>

---

## 📁 08. Repository Structure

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

The large GloVe embedding file is excluded from the repository.

Include the dataset files only if their redistribution is permitted by their source.

---

## 🚀 09. Run the Project

1. Clone this repository.
2. Open `Emojify_Version.ipynb` in Google Colab.
3. Upload the dataset CSV files.
4. Download and extract GloVe 6B.
5. Upload `glove.6B.50d.txt` to Colab.
6. Execute notebook cells in order.

---

## 🎓 10. Key Learnings

- Converting text into numerical representations.
- Understanding pretrained word embeddings.
- Building a Softmax classifier from scratch.
- Understanding why averaging embeddings loses word order.
- Processing sequential data using LSTM.
- Understanding hidden states and memory in recurrent networks.
- Applying Dropout and Early Stopping.
- Understanding training, validation and test separation.

---

## 📚 References

- [Deep Learning Specialization — DeepLearning.AI](https://www.coursera.org/specializations/deep-learning)
- [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)
- [Understanding LSTM Networks — Christopher Olah](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [TensorFlow Documentation](https://www.tensorflow.org/guide/keras)

---

<div align="center">

### Built while learning NLP and Deep Learning.

**Emojify | V1 → V2**

</div>
