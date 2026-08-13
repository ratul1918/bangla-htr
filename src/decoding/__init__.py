"""CTC decoders with a compatibility alias for the original API."""

from .beam_decoder import beam_search_decode
from .greedy_decoder import greedy_decode


def greedy_ctc_decode(logits, vocab, input_lengths=None):
    best = logits.argmax(dim=-1).detach().cpu()
    lengths = input_lengths.cpu().tolist() if input_lengths is not None else [best.size(1)] * best.size(0)
    return [vocab.decode_ctc(best[index, : int(length)].tolist()) for index, length in enumerate(lengths)]


__all__ = ["beam_search_decode", "greedy_ctc_decode", "greedy_decode"]
