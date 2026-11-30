---
title: Transformer-XL (Dai et al., 2019)
slug: transformer-xl
date: 2025-03-01
image: fig2-transformer-xl-training.png
math: true
tags:
    - GitHub
    - Paper Summary
    - Personal Project
---

## 👩🏻‍💻 Transformer-XL as a project

After completing several DeepLearning.ai courses on Machine Learning and Sequence Modelling, I sought a project to test my understanding and develop skills in language modelling and text generation. Boris Meinardus' YouTube channel provided excellent guidance, particularly his suggestion to re-implement research papers from scratch. This resonated with my background as a physicist, where I was trained to analyse academic articles. I reasoned that the process of re-implementation would be similar across both domains.

Boris argues that for beginners, research papers offer pre-defined project structures and clear expected outcomes, while providing insights into ML research and highlighting groundbreaking developments in the field. Following his advice, I searched for highly-cited papers with multiple existing implementations to ensure feasibility.

I gravitated toward Transformer-based papers, eager to understand their prominence and having found them fascinating in my coursework. The Transformer-XL (T-XL) model particularly intrigued me — a modified version of the standard Transformer architecture introduced by [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762).

---

## 👩🏻‍💻 Paper summary

### 🌱 What is T-XL?

The Transformer-XL model, introduced by [Dai et al. (2019)](https://arxiv.org/abs/1901.02860), is a decoder-only self-attention network designed for sequence modelling tasks, such as language modelling and text generation, unsupervised feature learning, and image and speech modelling tasks.

#### 🦩 Key features of the vanilla Transformer model

- The model processes fixed-length text segments independently, disregarding broader context.
- Context is limited by segment length, preventing information flow between sequences.
- The problem of *context fragmentation* occurs during training (but not evaluation).

> ***Context fragmentation*** occurs when language models are trained on fixed-length text segments without cross-segment information flow, limiting context dependency to a predefined sequence length. This issue arises because segments are typically selected as consecutive pieces of text without considering sentence structure or semantic boundaries, preventing the model from accessing necessary contextual information to accurately predict the initial tokens of each segment, ultimately leading to suboptimal performance.

---

### 🌱 How is T-XL different from the vanilla Transformer architecture?

As discussed above, in the vanilla Transformer architecture, the model is trained on text segments of fixed lengths, without any information flow across sequences. This limits the possibility of long-term dependency on prior text beyond the fixed context length. The model additionally suffers from the problem of context fragmentation.

The Transformer-XL introduces 2 modifications to remedy this:

1. It introduces the notion of recurrence to the Transformer architecture. Here, we reuse the hidden states from previous segments which become known as the *extended context*. This serves as memory for the current segment, thereby building the recurrent connection between the sequences. This results in modelling long-term dependency and also, resolves the problem of context fragmentation.
2. It introduces a novel positional encoding scheme known as the *relative positional embeddings*, instead of using absolute positional encodings. The necessity for this arises in order to enable state reuse and to avoid temporal ambiguity.

#### 🦩 Recurrence via the extended context

In the vanilla Transformer model, information cannot flow between segments (Fig. 1). Each segment consists of \(L\) input tokens (shown as blue nodes, where \(L = 4\)). For example, segment \(s_1\) contains tokens \([x_{1,1}, x_{1,2}, x_{1,3}, x_{1,4}]\), and generally, \(s_\tau = [x_{\tau,1}, ..., x_{\tau,L}]\). Yellow nodes represent these tokens after processing through multiple Transformer layers, with grey lines showing dependencies for prediction. Due to the causal attention mask, information flows only left to right, preventing communication between segments (e.g., \(s_2\) nodes cannot access \(s_1\)).

![Training phase of the Vanilla Transformer](fig1-vanilla-training.png)

*Fig. 1 (from Dai et al.): Training phase of the Vanilla Transformer*

The Transformer-XL (T-XL) model introduces a recurrence mechanism allowing current segment nodes to depend on previous segment nodes. During training, self-attention keys \(k\) and values \(v\) from the previous segment are cached and reused, creating an extended context through concatenation with current hidden states. These cached states remain fixed during training, serving as memory without back-propagation through their weights.

![Training phase of the Transformer-XL model](fig2-transformer-xl-training.png)

*Fig. 2 (from Dai et al.): Training phase of the Transformer-XL model*

Fig. 2 illustrates this recurrence mechanism through green lines showing inter-segment influences. This *segment-level recurrence* applies to all consecutive segment pairs, effectively extending context beyond two segments.

> *Memory augmented neural networks* can cache hidden states from the previous \(M\) tokens, rather than just the previous segment. These \(M\) tokens may span multiple segments depending on segment length \(L\). The current setup, where only the previous segment's hidden states are cached, represents the case where \(M = L\). The authors explore different values of \(M\) during evaluation.

#### 🦩 Relative positional encodings

In a vanilla Transformer, positional embeddings are added element-wise to input word embeddings. However, this approach becomes problematic with extended context and recurrence mechanisms, as nodes in current and previous segments would have identical absolute positions. The solution lies in relative positional encodings.

Rather than adding temporal bias to word embeddings at the start, it's incorporated into each layer's attention scores. Within segment \(s_\tau\), when query \(q_{\tau,i}\) attends to keys \(k_{\tau,\leq i}\), only the relative distance between query and keys matters. A set of relative positional encodings added to attention scores enables state reuse, allowing query vectors to distinguish representations \(x_{\tau,j}\) and \(x_{\tau+1,j}\) of consecutive segments through their different distances. This approach also preserves the ability to recover absolute temporal positions.

The authors introduce a generalised form of relative positional encodings that maintains one-to-one correspondence with absolute temporal encodings. For implementation details, see Sec. 3.3 of the [original paper](https://arxiv.org/abs/1901.02860).

---

### 🌱 Implementation details

A language model's task is to measure the conditional probability given a corpus of tokens \(X_T\)

$$
X_T = (x_1, x_2, ..., x_T),
$$

$$
P(X_T) = \prod_{t=1}^{T} P(x_t | X_{<t}),
$$

where \(X_{<t}\) is the context and \(P(x_t | X_{<t})\) represents the categorical probability distribution over the token \(x_t\).

Here's the \(N\)-layer Transformer-XL architecture implementation with one attention head per layer:

1. Calculate query-key attention scores using extended context (concatenated keys/values from current and previous segments). Cache extended context for next segment.
2. Add relative positional encodings to attention weights, apply look-ahead mask for causal language modelling, and Softmax for classification.
3. Process through feed-forward neural network.
4. Apply layer normalisation, addition, and regularisation (e.g., Dropout).

---

### 🌱 Paper results

The authors evaluate their model on five datasets: en-wiki8, text8, WikiText-103, One Billion Word and Penn Treebank, covering both word-level and character-level language modelling.

Their key findings are:

- State-of-the-art perplexity improvements: 0.99 on en-wiki9, 1.08 on text8, 18.3 on WikiText-103, 21.8 on One Billion Word, and 54.5 on Penn Treebank.
- Context length improvements: 80% longer than RNNs and 450% longer than vanilla Transformers, measured by Relative Effective Context Length (RECL, detailed in Section 4.3 of the [paper](https://arxiv.org/abs/1901.02860)).
- Transformer-XL is the first self-attention model outperforming RNNs on both word and character-level tasks.
- The model is 1,874x faster on en-wiki8 compared to vanilla Transformers during evaluation due to the segment-level recurrence. This is because the representations from the previous segments can be reused instead of being computed from scratch, as is the case in the vanilla model.

---

## 👩🏻‍💻 My model implementation & specifications

I implemented this model from scratch using Google Colab, incorporating a modified positional encoding scheme inspired by T5 (Text-to-Text Transfer Transformer). The code is published on my GitHub.

**Relative Positional Embeddings Implementation**

My implementation follows T5's approach ([Raffel et al., 2019](https://arxiv.org/abs/1910.10683)) with these key features:

- Positional embeddings are integrated into query-key (QK) embeddings during self-attention.
- Each token's relative position is calculated in relation to other tokens in the sequence.
- Uses T5's bucketing system instead of direct position indices. Here, instead of giving each token a relative position index of \(n\) which is \(n\) positions away from our token of interest, T5 relative position "buckets" some tokens into the same index.
- Creates position indices first, then maps them to trainable embedding weights.
- These embeddings are added to QK embeddings during self-attention and trained with the network

**Model Architecture and Specifications**

This ~35M parameter model consists of 4 Attention Heads and 4 Transformer decoder layers, with an embedding dimension of 64 and sequence length of 32.

Note: For better performance, increase *max_iters* from 50 to 5000+ with a more capable GPU. This will reduce cross-entropy loss and improve text generation quality. Additional model specifications are detailed in Chapter 1: Initialising.

It is implemented in Tensorflow using Keras. It is trained on the **WikiText-103** dataset and is a word-level language model. A pre-trained Tokenizer is used from HuggingFace for the Transformer-XL model. Additional specifications of the model are initialised in the Colab file's 1st Chapter: Initialising. The model was trained using a L4 GPU in Google Colab.
