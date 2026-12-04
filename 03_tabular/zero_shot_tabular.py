import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

ATTRS = ["kanatli", "suda_yasar", "dort_ayakli", "etcil", "buyuk"]

PROFILES = {
    "kedi":   [0, 0, 1, 1, 0],
    "kopek":  [0, 0, 1, 1, 0],
    "kartal": [1, 0, 0, 1, 0],
    "balina": [0, 1, 0, 0, 1],
    "penguen": [1, 1, 0, 1, 0],
    "aslan":   [0, 0, 1, 1, 1],
}

rng = np.random.default_rng(42)

def make_samples(classes, n_per_class=40):
    X_list, A_list, y_list = [], [], []
    for cls in classes:
        profile = np.array(PROFILES[cls], dtype=float)
        for _ in range(n_per_class):
            feat = profile * 2.0 + rng.normal(0, 0.4, size=len(ATTRS))
            X_list.append(feat)
            A_list.append(profile)
            y_list.append(cls)
    return np.array(X_list), np.array(A_list), np.array(y_list)

seen_classes = ["kedi", "kopek", "kartal", "balina"]
unseen_classes = ["penguen", "aslan"]

X_train, A_train, y_train = make_samples(seen_classes, n_per_class=50)
X_test, _, y_test = make_samples(unseen_classes, n_per_class=30)

attr_models = []
for j in range(len(ATTRS)):
    clf = LogisticRegression()
    clf.fit(X_train, A_train[:, j])
    attr_models.append(clf)

pred_attrs = np.column_stack([m.predict_proba(X_test)[:, 1] for m in attr_models])

unseen_matrix = np.array([PROFILES[c] for c in unseen_classes])
sims = cosine_similarity(pred_attrs, unseen_matrix)
y_pred = [unseen_classes[i] for i in sims.argmax(axis=1)]

acc = (np.array(y_pred) == y_test).mean()
print(f"Hiç görülmemiş sınıflarda (penguen vs aslan) Zero-Shot Doğruluk: {acc:.3f}")

df_ex = pd.DataFrame(pred_attrs[:4], columns=ATTRS).round(2)
df_ex["gercek"] = y_test[:4]
df_ex["tahmin"] = y_pred[:4]
print(df_ex)
