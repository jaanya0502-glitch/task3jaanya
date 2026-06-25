# Paper Notes: Attention Is All You Need

# 1. Central Claim
Before this paper, all sequence models relied on RNNs or LSTMs that read text one token at a time from left to right. This created a massive bottleneck because you could not run calculations in parallel, and memory states would fade over long distances. 

The authors claim that recurrence is entirely unnecessary. By using attention alone, every word in a sequence can connect to every other word in a single step. This makes it incredibly easy to learn long-range connections, and the entire network can be trained in parallel on GPUs, drastically cutting down training time while beating state-of-the-art accuracy.

# 2. Core Architecture to Implement
* Scaled Dot-Product Attention: The core mathematical unit. It takes Queries (Q), Keys (K), and Values (V), multiplies Q and K, divides by the square root of the key dimension to keep values stable, and uses a softmax to create attention weights.
* Multi-Head Attention: Running the attention mechanism 8 times in parallel with different learned linear layers so the model can look at different parts of the sentence structure at the same time.
* Encoder & Decoder Layers: The encoder uses self-attention and feed-forward blocks to process the input. The decoder uses masked self-attention (to stop it from looking ahead at future answers) and cross-attention to grab contextual data directly from the encoder.
* Positional Encoding: Since there is no recurrence, the model has no concept of word order. Sinusoidal wave values are added to the input embeddings to give the model structural sequence awareness.

### 3. Dataset, Metric, and Baseline
* Dataset: The original paper benchmarked on the massive WMT 2014 English-to-German dataset (4.5M sentence pairs). For our resource-constrained validation run, we swap this for a memory-isolated synthetic parallel tensor layout to completely protect local hardware from I/O package timeouts.
**Metric: Corpus BLEU score. The original paper achieved a state-of-the-art 27.3 to 28.4 BLEU score.
* Baselines: The paper competed against and beat the leading recurrent and convolutional translation models of its time, including GNMT and ConvS2S, while using a fraction of the training compute budget.