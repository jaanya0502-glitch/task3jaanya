import torch

def get_synthetic_batch(batch_size=2, seq_len=5, src_vocab=50, tgt_vocab=50):
    # generates random token arrays to instantly test attention matrix paths
    dummy_src = torch.randint(1, src_vocab, (batch_size, seq_len))
    dummy_tgt = torch.randint(1, tgt_vocab, (batch_size, seq_len))
    return dummy_src, dummy_tgt