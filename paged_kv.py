"""Run python paged_kv.py with NumPy installed. Synthetic CPU reference only.

Compare one decode query per sequence against contiguous attention. Each
sequence has one KV head, with randomly permuted physical pages shared in a
pool. Poison unused slots with NaN so a missed tail mask fails the test.
Metrics count KV slots and live page-table entries, not latency or GPU memory.
"""
import numpy as np

DIM = 64
LENGTHS = np.random.default_rng(42).integers(1, 1025, size=128).tolist()

def dense(q, k, v):
    scores = k @ q / np.sqrt(DIM)
    weights = np.exp(scores - scores.max())
    return (weights @ v) / weights.sum()

def paged(q, pool, table, length):
    """Merge block-local softmax statistics without materializing all scores."""
    high, total, acc = -np.inf, 0., np.zeros(DIM)
    remaining = length
    for page in table:
        k, v = pool[page, :, :remaining, :]
        scores = k @ q / np.sqrt(DIM)
        new_high = max(high, scores.max())
        scale = np.exp(high - new_high)
        weights = np.exp(scores - new_high)
        acc = acc * scale + weights @ v
        total = total * scale + weights.sum()
        remaining -= len(k)
        high = new_high
    assert remaining == 0
    return acc / total

def compare(lengths, block):
    counts = [(n + block - 1) // block for n in lengths]
    pool = np.full((sum(counts), 2, block, DIM), np.nan)
    pages = np.random.default_rng(1).permutation(len(pool))
    rng = np.random.default_rng(2)
    offset, worst = 0, 0.
    for n, count in zip(lengths, counts):
        q = rng.normal(size=DIM)
        k, v = rng.normal(size=(2, n, DIM))
        table = pages[offset:offset + count]
        offset += count
        for i, page in enumerate(table):
            start = i * block
            size = min(block, n - start)
            pool[page, :, :size] = [k[start:start+size], v[start:start+size]]
        got = paged(q, pool, table, n)
        expected = dense(q, k, v)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        worst = max(worst, abs(got - expected).max())
    assert offset == len(pool)
    return len(pool), len(pool)*block - sum(lengths), worst

if __name__ == "__main__":
    print("page_size  entries  unused_slots  unused_pct  max_abs_error")
    for b in [8, 16, 32, 64]:
        compare([1, b-1, b, b+1, 2*b], b)
        entries, unused, error = compare(LENGTHS, b)
        print(b, entries, unused, round(100*unused/(entries*b), 2), error)
