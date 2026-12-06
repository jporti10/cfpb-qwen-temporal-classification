"""Conservative approximate cross-split duplicate screening."""
from collections import defaultdict, Counter
from functools import lru_cache
import hashlib
import re


def shingles(text):
    words = re.findall(r'\w+', text.casefold())
    if len(words) < 5:
        return set()
    return {int.from_bytes(hashlib.blake2b(' '.join(words[i:i+5]).encode(), digest_size=8).digest(), 'big')
            for i in range(len(words)-4)}


def screen(frame):
    """Keep earlier splits; screen candidates sharing two bottom-eight hashes.

    Verify candidates by five-word-shingle Jaccard >= .90. This is heuristic,
    not an exhaustive paraphrase detector. Within-split near duplicates remain.
    """
    index = defaultdict(list)
    keep = []
    removed = Counter()
    texts = frame.narrative.tolist()
    splits = frame.split.tolist()

    @lru_cache(maxsize=256)
    def signature(i):
        return shingles(texts[i])

    for i, split in enumerate(splits):
        s = signature(i)
        sketch = sorted(s)[:8]
        candidates = Counter(j for h in sketch for j in index[h] if splits[j] != split)
        duplicate = False
        for j, hits in candidates.items():
            if hits < 2:
                continue
            other = signature(j)
            if min(len(s),len(other)) < .90*max(len(s),len(other)):
                continue
            if len(s & other) >= .90 * len(s | other):
                duplicate = True
                break
        if duplicate:
            removed[split] += 1
        else:
            keep.append(i)
            for h in sketch:
                index[h].append(i)
    return frame.iloc[keep].copy(), dict(removed)
