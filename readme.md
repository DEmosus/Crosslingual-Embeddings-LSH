# Cross-Lingual Word Embeddings & Approximate Nearest Neighbors (ANN)

## 📌 Project Overview

This project explores two important concepts in Natural Language Processing (NLP):

- **Cross-lingual word embedding alignment** (English → French)
- **Efficient similarity search using Locality Sensitive Hashing (LSH)**

Additionally, it demonstrates how to:

- Represent documents (tweets) as embeddings
- Perform semantic similarity search
- Scale nearest neighbor search using hashing techniques

---

## 🧠 Key Concepts

### 1. Word Embeddings

Word embeddings map words into dense vector spaces where:

- Similar words have similar vector representations
- Semantic relationships are preserved

We use:

- **Google News Word2Vec embeddings (English)**
- **French embeddings (wiki-based vectors)**

---

### 2. Cross-Lingual Embedding Alignment

We learn a transformation matrix **R** such that:

$$
XR \approx Y
$$

Where:

- $(X)$: English embeddings
- $(Y)$: French embeddings
- $(R)$: transformation matrix

#### Objective Function

$$
L = \frac{1}{m} \|XR - Y\|^2
$$

#### Gradient

$$
\nabla_R = \frac{2}{m} X^T (XR - Y)
$$

We optimize this using **gradient descent**.

---

### 3. Document Embeddings

Each tweet is converted into a vector by summing word embeddings:

$$
\text{Tweet Vector} = \sum_{w \in tweet} embedding(w)
$$

---

### 4. Nearest Neighbor Search

We use **cosine similarity**:

$$
\cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}
$$

---

### 5. Locality Sensitive Hashing (LSH)

LSH reduces search complexity by:

- Hashing vectors into buckets
- Only comparing vectors in the same bucket

#### Hash Function

$$
h(v) = \sum_{i=1}^{n} 2^i \cdot sign(v \cdot p_i)
$$

Where:

- $(p_i)$: random hyperplanes

---

## ⚙️ Project Pipeline

1. Load embeddings
2. Build bilingual dictionary
3. Create aligned matrices (X, Y)
4. Train transformation matrix (R)
5. Evaluate translation accuracy
6. Convert tweets to embeddings
7. Build hash tables (LSH)
8. Perform approximate nearest neighbor search

---

## 📂 Project Structure

```text

├── README.md
├── utils.py
├── en-fr.train.txt
├── en-fr.test.txt
├── en_embeddings.p
├── fr_embeddings.p
├── GoogleNews-vectors-negative300.bin
├── wiki.multi.fr.vec
└── Machine_Translation_and_LSH.ipynb
```

---

## 🚀 How to Run

### 1. Install Dependencies

```python
pip install numpy scipy gensim nltk matplotlib scikit-learn
```

### 2. Download Required Data

- Google News Word2Vec embeddings
- French embeddings
- NLTK datasets

### 3. Run Notebook

```python
jupyter notebook
```

## 📊 Results

- Cross-lingual alignment accuracy: **~55.6%**
- Efficient similarity search using **Locality Sensitive Hashing (LSH)**
- Reduced computation in nearest neighbor search compared to brute-force methods

---

## 🔍 Example Use Cases

- **Machine translation (word-level)** using aligned embeddings
- **Semantic search** across multilingual corpora
- **Document similarity** detection (e.g., tweets, articles)
- **Recommendation systems** based on embedding similarity

---

## ⚠️ Limitations

- Linear transformation may not capture complex non-linear relationships between languages
- Performance depends heavily on embedding quality and vocabulary overlap
- LSH provides **approximate** nearest neighbors, not exact results

---

## 📚 Future Improvements

- Use **Orthogonal Procrustes** for better alignment with closed-form solution
- Apply **deep learning-based alignment** (e.g., neural networks)
- Improve document embeddings (e.g., weighted averaging, TF-IDF, BERT)
- Optimize LSH parameters (number of planes, number of universes)

---

## 🧾 Key Takeaways

- Cross-lingual embeddings enable mapping between different languages in a shared space
- Gradient descent can effectively learn embedding transformations
- Document embeddings provide a simple yet powerful representation of text
- LSH significantly improves scalability of nearest neighbor search
