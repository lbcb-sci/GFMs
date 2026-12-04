"""Simple empirical k-mer entropy estimates for DNA-sequence collections.

All k-mers are counted within each input sequence, never across sequence
boundaries.  K-mers containing characters other than A, C, G, or T are ignored.
Entropies are reported in bits when ``base=2`` (the default).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import log


DNA_BASES = frozenset("ACGT")


def kmer_counts(sequences: Iterable[str], k: int) -> Counter[str]:
    """Count overlapping valid DNA k-mers across a collection of sequences."""
    if k < 1:
        raise ValueError("k must be at least 1")

    counts: Counter[str] = Counter()
    for sequence in sequences:
        seq = "".join(sequence.upper().split())
        for start in range(len(seq) - k + 1):
            kmer = seq[start : start + k]
            if set(kmer) <= DNA_BASES:
                counts[kmer] += 1
    return counts


def shannon_entropy(counts: Counter[str], base: float = 2.0) -> float:
    """Return the plug-in Shannon entropy of a count distribution."""
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and different from 1")

    total = sum(counts.values())
    if total == 0:
        raise ValueError("no valid observations available")

    return -sum((count / total) * log(count / total, base) for count in counts.values())


def block_entropy(sequences: Iterable[str], k: int, base: float = 2.0) -> float:
    """Return empirical block entropy H_k of overlapping DNA k-mers.

    H_1 is single-nucleotide (composition) entropy.  Larger k values also
    reflect preferences for particular local sequence patterns.
    """
    return shannon_entropy(kmer_counts(sequences, k), base=base)


def conditional_entropy(sequences: Iterable[str], k: int, base: float = 2.0) -> float:
    """Return H(next base | preceding k bases), in bits by default.

    For a stationary sequence source this equals H_(k+1) - H_k.  It is
    calculated from the same observed (k+1)-mers in both terms, which avoids
    small negative estimates caused by sequence ends in finite collections.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and different from 1")

    joint_counts = kmer_counts(sequences, k + 1)
    total = sum(joint_counts.values())
    if total == 0:
        raise ValueError("no valid (k+1)-mers available")

    context_counts: Counter[str] = Counter()
    for kmer, count in joint_counts.items():
        context_counts[kmer[:-1]] += count

    return -sum(
        (count / total) * log(count / context_counts[kmer[:-1]], base)
        for kmer, count in joint_counts.items()
    )


def entropy_profile(sequences: Iterable[str], max_k: int = 6, base: float = 2.0) -> list[dict[str, float | int]]:
    """Return H_k, H_k/k, and h_k for k=1 through ``max_k``.

    Materializes ``sequences`` once, so a generator is also accepted.
    """
    if max_k < 1:
        raise ValueError("max_k must be at least 1")

    sequences = list(sequences)
    h_values = [block_entropy(sequences, k, base=base) for k in range(1, max_k + 1)]
    return [
        {
            "k": k,
            "H_k": h_values[k - 1],
            "H_k_per_base": h_values[k - 1] / k,
            "h_k": conditional_entropy(sequences, k, base=base),
        }
        for k in range(1, max_k + 1)
    ]


if __name__ == "__main__":
    sequences = ["ACGTACGT", "AATTCCGG", "NNACGT"]
    for row in entropy_profile(sequences, max_k=4):
        print(row)