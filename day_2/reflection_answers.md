
# Bonus Reflection Questions

## Q1: What is the difference between `IndexFlatL2` and `IndexFlatIP` in FAISS? When would you use each?

**`faiss.IndexFlatL2`**: Performs an exhaustive ("flat") search comparing query vectors against every stored vector using **squared Euclidean ($L_2$) distance**:
  $$d^2 = \Vert x - y \Vert_2^2$$
  Smaller values mean vectors are closer in space. It computes exact distances without quantization, compression, or approximation.
**`faiss.IndexFlatIP`**: Performs an exhaustive ("flat") search using **Inner Product (IP)**:
  $$\text{IP}(x, y) = x \cdot y = \sum_i x_i y_i$$
  Higher values indicate stronger alignment/similarity, and it also compares against every stored vector directly.

### When to Use Each

**Use `IndexFlatL2`** when Euclidean distance fits your problem (such as certain visual/spatial embeddings or clustering tasks) and your dataset is small enough for an exact brute-force scan.
**Use `IndexFlatIP`** when inner product similarity is desired—especially for cosine similarity on $L_2$-normalized vectors, or for dense retrieval models trained with maximum inner product search—on smaller datasets where exact results and low latency via brute force are practical.

---

## Q2: Why do we normalise embeddings before adding to FAISS when we want cosine similarity?

Cosine similarity measures the cosine of the angle $\theta$ between two non-zero vectors $u$ and $v$:

$$\cos(\theta) = \frac{u \cdot v}{\Vert u \Vert_2 \, \Vert v \Vert_2}$$

When we $L_2$-normalise vectors so each vector has unit length ($\Vert u \Vert_2 = 1$ and $\Vert v \Vert_2 = 1$):

1. **Inner product equals cosine similarity:**
   $$\cos(\theta) = u \cdot v$$
2. **Squared $L_2$ distance becomes a direct function of cosine similarity:**
   $$\Vert u - v \Vert_2^2 = \Vert u \Vert_2^2 + \Vert v \Vert_2^2 - 2(u \cdot v) = 2 - 2\cos(\theta)$$

Normalising before indexing removes differences caused by vector magnitude (which can vary with text length or model scaling), so comparisons focus on vector direction (semantic meaning) and stay consistent across both stored document vectors and query vectors.

---

## Q3: FAISS uses ANN (Approximate Nearest Neighbour) search. What does "approximate" mean here and why is it acceptable?

In **Approximate Nearest Neighbour (ANN)** search (using structures like IVF or HNSW instead of an exhaustive scan), **"approximate"** means the index trades a small amount of recall/exactness for major speedups and lower memory or compute cost. Instead of guaranteeing the exact top-$k$ nearest neighbours across every single vector in the index, it retrieves neighbours that are very likely among the closest in a fraction of the time.

# Why It Is Acceptable

**Scale and latency:** Exhaustive search scales linearly with dataset size ($O(N)$), which becomes too slow or expensive when searching millions or billions of high-dimensional vectors under strict latency limits.
**Semantic search and RAG tolerance:** In semantic search and Retrieval-Augmented Generation (RAG), returning slightly different near-ties or achieving ~95–99% of the true top matches in milliseconds is typically much better—and still provides relevant context to an LLM—than waiting seconds for an exact search.
