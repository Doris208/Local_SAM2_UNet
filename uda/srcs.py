"""Per-class pools over mapped source Train labels, before any spatial augmentation."""
from hashlib import sha256
import math
import random
import warnings

from uda.config import require


def pools(stems, counts, t, r, temperature):
    totals = [sum(row) for row in counts]
    require(sum(totals) > 0, 'SRCS: no valid source pixels')
    pixels = list(map(sum, zip(*counts)))
    freq = [n / sum(totals) for n in pixels]
    eligible = {i for i, n in enumerate(totals) if n and max(counts[i]) <= t*n}
    candidates, reports = [], []
    for c, n in enumerate(pixels):
        positive = sorted((i for i, row in enumerate(counts) if row[c]), key=lambda i: (counts[i][c], stems[i]))
        trim = math.floor(r * len(positive))
        selected = [i for i in positive[trim:] if i in eligible]
        report = dict(pixels=n, frequency=freq[c], positive=len(positive), removed_by_r=trim,
                      removed_by_t=len(positive)-trim-len(selected),
                      filtered=len(selected), fallback='none')
        if positive and not selected:
            selected = [i for i in positive if i in eligible]
            report['fallback'] = 'relax_r' if selected else 'all_positive'
            warnings.warn(f"SRCS class {c}: no filtered candidates, using {report['fallback']}")
            selected = selected or positive
        candidates.append(selected)
        reports.append(dict(report, candidates=len(selected)))
    minimum = min(f for f, pool in zip(freq, candidates) if pool)
    weights = [math.exp((minimum-f)/temperature) if pool else 0. for f, pool in zip(freq, candidates)]
    for report, weight in zip(reports, weights):
        report['probability'] = weight / sum(weights)
    return candidates, reports


def count_pixels(label):
    import numpy as np
    return np.bincount(label.ravel(), minlength=256)[:5].tolist()


class SourceIndex:
    def __init__(self, dataset, identity, settings, task):
        counts, digest = [], sha256()
        for stem in dataset.stems:
            try:
                shape = dataset.patch_metadata[stem]['patch_shape']
                label = dataset.mapped_label(stem, shape)
                digest.update(dataset.labels[stem].read_bytes())
                counts.append(count_pixels(label))
            except (ValueError, OSError) as error:
                raise ValueError(f'{task} step=0 SRCS {stem}: {error}') from error
        self.candidates, reports = pools(dataset.stems, counts, settings['t'], settings['r'], settings['temperature'])
        self.weights = [row['probability'] for row in reports]
        self.identity = dict(version='srcs-v1', source_sha256=identity, settings=settings, classes=reports,
                             stems=dataset.stems, gt_sha256=digest.hexdigest(), ignored=sum(not sum(c) for c in counts))

    def draw(self, seed):
        rng = random.Random(seed)
        c = rng.choices(range(5), weights=self.weights)[0]
        return rng.choice(self.candidates[c]), c


def crop(dataset, index, seed, selected, attempts, derive):
    best = rank = None
    for attempt in range(attempts):
        random.seed(derive(seed, 'crop', attempt))
        sample = dataset[index]
        counts = count_pixels(sample['label'].numpy())
        k = sum(n > 0 for n in counts)
        hit = counts[selected] > 0
        score = (k >= 2, hit, sum(counts))
        if rank is None or score > rank:
            best, rank = sample, score
        if hit and k >= 2:
            break
    best['meta'].update(srcs_class=selected, srcs_hit=rank[1], srcs_single=not rank[0] and bool(rank[2]),
                        srcs_attempts=attempt+1)
    return best
