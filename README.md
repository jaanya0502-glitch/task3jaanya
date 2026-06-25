


# Attention Is All You Need
# Jaanya Jain- FY IT- 251081075 



# The Core Idea: What are we trying to solve?

Before this paper came out, almost every translation model or sequence tracker was built on Recurrent Neural Networks (RNNs) or LSTMs.

# The Problem with Old Models

RNNs are slow because they read tokens strictly one at a time, left to right. They have to pass a hidden state forward cycle-by-cycle. This creates a massive bottleneck:

1. **No Parallelization:** You cannot compute word 5 until you have processed words 1, 2, 3, and 4. The graphics card just sits there waiting.
2. **Memory Fade:** If a word at index 1 heavily influences a word all the way down at index 60, that signal has to survive 59 mathematical transitions without fading away.

# The Transformer Solution

The authors made a interesting claim: **"Attention is all you need."** What if we throw away recurrence entirely?

By letting every single token look at and query every other token in the sequence simultaneously, the mathematical distance between any two positions drops to exactly 1. Long-range dependencies become structurally trivial to learn, and the entire architecture can be trained in parallel, crushing previous training speed records.



# Core Architecture

Here are the puzzle pieces I implemented inside the `src/` folder:

* **Scaled Dot-Product Attention:**  It takes Queries (Q), Keys (K), and Values (V). It calculates a similarity score by multiplying Q and K, divides by \sqrt{d_k} to prevent the numbers from exploding (which destroys training gradients), and passes it through a softmax to turn those scores into clear attention percentages.
* **Multi-Head Attention:** Instead of running attention just once, we run it 8 times in parallel. Each "head" gets its own unique linear projection weights, allowing the model to focus on completely different structural relationships at the same time.
* **The Encoder & Decoder Stacks:** The Encoder digests the input sequence through a chain of self-attention blocks and standard feed-forward networks (FFNs). The Decoder does the same but adds a special **Masked Attention layer** (so it can't cheat by looking ahead at future words while trying to translate) and a **Cross-Attention layer** to pull the context straight from the encoder.
* **Positional Encodings:** Since we threw out recurrence, the model has no built-in sense of order—it sees a sentence as a giant bag of words. To fix this, we inject static sine and cosine wave numbers into our input tokens to give the architecture a clear geometric sense of word order.



# Dataset, Benchmarks, and Verification

* **The Paper Baseline:** The original authors trained on the massive WMT 2014 English-to-German dataset (4.5 million sentence pairs!) and achieved a state-of-the-art **27.3 to 28.4 BLEU score** using days of high-end GPU clusters.
* **My Reality Check:** Because I don't have an industrial server farm in my bedroom, I am verifying my architecture using the **Multi30k dataset** (a English-to-German dataset containing ~29k sentence pairs). Since Multi30k is a smaller, more contained dataset, we are aiming for about **30–35 corpus BLEU score** to verify that the core matrix dimensions, attention channels, and loss optimization are functioning correctly.



# How to Run It


# 1. Install the baseline dependencies
pip install torch torchtext standard-tokenizer

# 2.
python src/train.py
