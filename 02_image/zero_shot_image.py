import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from transformers import pipeline

N = 200
SEED = 42

ds = load_dataset("uoft-cs/cifar10", split="test").shuffle(seed=SEED).select(range(N))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

images = list(ds["img"])
y_true = [CLASSES[i] for i in ds["label"]]

clip = pipeline("zero-shot-image-classification",
                model="openai/clip-vit-base-patch32", device=0)

results = {}
for mode, tmpl in [("sade_etiket", "{}"), ("sablonlu", "a photo of a {}")]:
    cand = [tmpl.format(c) for c in CLASSES]
    outs = clip(images, candidate_labels=cand, batch_size=32)
    preds = [CLASSES[cand.index(r[0]["label"])] for r in outs]
    results[mode] = accuracy_score(y_true, preds)

print(pd.Series(results).round(3))
