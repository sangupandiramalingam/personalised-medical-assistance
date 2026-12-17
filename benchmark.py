"""Offline benchmark on UCI Dermatology. Only aggregate metrics leave memory."""
import argparse
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from medical_assistant import build_tree, evaluate, tree_predict

URL = 'https://archive.ics.uci.edu/static/public/33/dermatology.zip'
SHA = '455eba77f72cd087ce54a5a266c514c5f34e85000c8689ad09e796d68ad45742'
LABELS = ['Psoriasis', 'Seborrheic dermatitis', 'Lichen planus',
          'Pityriasis rosea', 'Chronic dermatitis', 'Pityriasis rubra pilaris']
FEATURES = ['erythema', 'scaling', 'borders', 'itching', 'koebner',
            'polygonal', 'follicular', 'oral', 'knees_elbows', 'scalp', 'family']


def load(archive):
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        raw = bundle.read('dermatology.data')
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Unexpected benchmark version')
    frame = pd.read_csv(io.BytesIO(raw), header=None, na_values='?')
    if frame.shape != (366, 35):
        raise ValueError('Unexpected row or column count')
    # Exclude age and all microscopy variables. Use ordinal threshold indicators
    # so the same binary tree implementation works in both experiments.
    encoded = {}
    for i, feature in enumerate(FEATURES):
        maximum = 1 if feature == 'family' else 3
        if not frame[i].isin(range(maximum+1)).all():
            raise ValueError(feature)
        for k in range(1, maximum+1):
            encoded[f'{feature}_ge_{k}'] = (frame[i] >= k).astype(int)
    labels = [LABELS[int(k)-1] for k in frame[34]]
    return pd.DataFrame(encoded).to_dict('records'), labels


def folds(rows, count=5):
    # Assign identical feature vectors to one fold, regardless of class.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(tuple(sorted(row.items())), []).append(i)
    order = list(groups.values())
    random.Random(42).shuffle(order)
    parts = [[] for _ in range(count)]
    for group in sorted(order, key=len, reverse=True):
        min(parts, key=len).extend(group)
    return parts


def benchmark(rows, labels):
    predictions, baseline = [None]*len(rows), [None]*len(rows)
    sizes = []
    for test in folds(rows):
        held = set(test)
        train = [i for i in range(len(rows)) if i not in held]
        y = [labels[i] for i in train]
        tree = build_tree([rows[i] for i in train], y, list(rows[0]))
        majority = Counter(y).most_common(1)[0][0]
        for i in test:
            predictions[i] = tree_predict(tree, rows[i])
            baseline[i] = majority
        sizes.append(len(test))
    scores = evaluate(labels, predictions)
    return dict(source='UCI Dermatology, DOI 10.24432/C5FK5P',
                method='Five folds grouped by identical clinical features, seed 42',
                fold_sizes=sizes, records=len(rows), predictors=len(FEATURES),
                baseline_accuracy=evaluate(labels, baseline)['accuracy'],
                macro_f1=round(sum(x['f1'] for x in scores['classification_report'].values())/len(LABELS),4),
                **scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, help='Use a local UCI archive instead of downloading')
    args = parser.parse_args()
    if args.zip:
        content = args.zip.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=30) as response:
            content = response.read(2_000_000)
    result = benchmark(*load(content))
    print(json.dumps(result, indent=2))
