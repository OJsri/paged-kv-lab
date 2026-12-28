# Paged KV Lab

How much space do the last, partially filled pages of a KV cache waste?
This CPU experiment checks a single-head attention implementation against a
dense reference, then counts unused slots for the same requests at four page sizes.
It is an independent, AI-assisted NumPy exercise inspired by
[ZSE](https://github.com/Zyora-Dev/zse). It does not run or modify ZSE.

## Reproduce

Use Python 3.10+ in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python paged_kv.py
```

## Results

128 synthetic sequences, lengths sampled uniformly from 1 through 1,024
(seed 42), one 64-dimensional decode query per sequence. Each configuration
uses identical inputs. All 512 float64 outputs matched the dense reference
within absolute tolerance 1e-12.

| Tokens per page | Page table entries | Unused slots | Unused share |
|---:|---:|---:|---:|
| 8 | 8,623 | 403 | 0.58% |
| 16 | 4,338 | 827 | 1.19% |
| 32 | 2,204 | 1,947 | 2.76% |
| 64 | 1,138 | 4,251 | 5.84% |

For page size B and sequence length L, each request needs ceil(L/B) pages.
The unused share is total padding divided by allocated token slots. Smaller
pages reduce padding here but require more page-table entries. These counts
exclude metadata bytes, alignment and allocator overhead. They cannot establish
the fastest page size or predict GPU latency.

## Correctness

A shuffled block table maps logical tokens to noncontiguous physical pages.
Unused positions contain NaNs to expose missing tail masks. Online softmax
tracks the running maximum, normalizer and weighted value sum. Whenever the
maximum increases, both sums must be rescaled before incorporating the new
block. Tests include exact boundaries, one-token tails and a late maximum
large enough to overflow an unstabilized exponential.

## Proposed next experiment

For dense decoding with KV offload, compare on-demand transfers with staging
the next layer during the current layer's compute. Give both policies the
same total GPU memory limit, including the staging buffer. Check logits
against a resident baseline on small inputs. Sweep context length, measure
transfer stalls and p50/p95 latency per token, and record peak memory.
Keep model, precision, batch size and generated tokens fixed. If transfer
time exceeds available compute or the buffer causes extra evictions, prefetch
may lose. This GPU experiment has not been run.
