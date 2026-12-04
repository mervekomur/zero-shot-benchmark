import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report
from transformers import pipeline

N = 100
SEED = 42

ds = load_dataset("ag_news")
LABELS = ["world", "sports", "business", "science and technology"]

test = ds["test"].shuffle(seed=SEED).select(range(N))
texts = list(test["text"])
y_true = [LABELS[i] for i in test["label"]]
print(pd.Series(y_true).value_counts())

preds = {}
NLI_MODELS = {
    "nli_bart": "facebook/bart-large-mnli",
    "nli_deberta": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
}
for name, mid in NLI_MODELS.items():
    clf = pipeline("zero-shot-classification", model=mid, device=0)
    preds[name] = [r["labels"][0] for r in clf(texts, candidate_labels=LABELS, batch_size=8)]
    del clf

SYSTEM = ("Classify the news article into exactly one of: "
          + ", ".join(LABELS) + ". Answer with only the label.")

train = ds["train"].shuffle(seed=SEED)
shots, seen = [], set()
for ex in train:
    if ex["label"] not in seen:
        seen.add(ex["label"]); shots.append((ex["text"], LABELS[ex["label"]]))
    if len(seen) == 4:
        break

def zero_msgs(t):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t}]

def few_msgs(t):
    m = [{"role": "system", "content": SYSTEM}]
    for st, sy in shots:
        m += [{"role": "user", "content": st}, {"role": "assistant", "content": sy}]
    return m + [{"role": "user", "content": t}]

def parse(ans):
    ans = ans.strip().lower()
    for l in sorted(LABELS, key=len, reverse=True):
        if l in ans:
            return l
    if "tech" in ans or "science" in ans:
        return "science and technology"
    return "unknown"

LLMS = {"qwen0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "qwen1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}
for name, mid in LLMS.items():
    llm = pipeline("text-generation", model=mid, device=0)
    for mode, fn in [("zero", zero_msgs), ("few", few_msgs)]:
        outs = [llm(fn(t), max_new_tokens=8, do_sample=False)[0]["generated_text"][-1]["content"]
                for t in texts]
        preds[f"{name}_{mode}"] = [parse(o) for o in outs]
    del llm

df = pd.DataFrame({"text": [t[:50] for t in texts], "true": y_true, **preds})
res = pd.DataFrame({
    "accuracy": {k: accuracy_score(y_true, v) for k, v in preds.items()},
    "unknown_rate": {k: (pd.Series(v) == "unknown").mean() for k, v in preds.items()},
}).sort_values("accuracy", ascending=False)
print(res.round(3))

best = res.index[0]
print(best)
print(classification_report(y_true, preds[best], zero_division=0))
print(df[df["true"] != df[best]][["text", "true", best]].head(10).to_string())

res.to_csv("results.csv")
