#!/usr/bin/env python
# file for the classical models, uses resnet50 features from notebook to train the guessing baseline + 4 clasiscal models and then saves accuracy (unbalanced and balanced) , macro f1 to a csv

# imports
import argparse, csv
import glob, os, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.metrics import balanced_accuracy_score, f1_score

# change settings from cmd line
ap = argparse.ArgumentParser()
ap.add_argument("--features", default=None, help="feature .npz (default: newest features/resnet50_features_*.npz)")
ap.add_argument("--max-train", type=int, default=40000, help="stratified train subsample size; 0 = use all")
ap.add_argument("--seed", type=int, default=301)
ap.add_argument("--stamp", default=os.environ.get("SLURM_JOB_ID") or time.strftime("%Y-%m-%d_%H%M%S"))
args = ap.parse_args()

# saved features file
path = args.features
if path is None:
    found = sorted(glob.glob("features/resnet50_features_*.npz"), key=os.path.getmtime)
    if not found:
        raise SystemExit("no features/resnet50_features_*.npz found: run run_project.slurm first, from this folder")
    path = found[-1]

# load features and labels
d = np.load(path)
classes = [str(c) for c in d["class_names"]]
X_train, X_valid, X_test = (d["X_" + s].astype(np.float32) for s in ("train", "valid", "test"))
y_train, y_valid, y_test = (d["y_" + s].astype(int) for s in ("train", "valid", "test"))
K = len(classes)
print(f"features: {path}\nclasses ({K}): {classes}\nsizes: train {X_train.shape}, valid {X_valid.shape}, test {X_test.shape}", flush=True)

# get slurms cpus
n_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

# take train sample
# from precept 1
rng = np.random.default_rng(args.seed)
if args.max_train and args.max_train < len(y_train):
    idx = []
    for c in range(K):  # keep share same as train set
        ci = np.flatnonzero(y_train == c)
        idx.append(rng.choice(ci, size=max(1, round(len(ci) * args.max_train / len(y_train))), replace=False))
    idx = np.sort(np.concatenate(idx))
    X_train, y_train = X_train[idx], y_train[idx]
print(f"training on {len(y_train)} images (valid {len(y_valid)}, test {len(y_test)})", flush=True)

# scores
# from lecture 5
def sc(yt, yp):
    return {"accuracy": accuracy_score(yt, yp), "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", labels=range(K), zero_division=0)}

# standardize on train only
# from precept 6
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_valid_s = scaler.transform(X_valid)
X_test_s  = scaler.transform(X_test)

# from lecture 5
# from lecture 13
start = time.time()
pca = PCA(n_components = 256, random_state=args.seed).fit(X_train_s)
P_train = pca.transform(X_train_s)
P_valid = pca.transform(X_valid_s)
P_test  = pca.transform(X_test_s)
end = time.time()
print(f"PCA-256 keeps {pca.explained_variance_ratio_.sum():.3f} of the variance ({end-start:.0f} s)", flush=True)

# baseline guess
maj = int(np.bincount(y_train, minlength=K).argmax())
rows = [{"model": f"Majority baseline ({classes[maj]})", "fit_seconds": 0.0,
         **{f"{s}_{k}": v for s, ys in (("valid", y_valid), ("test", y_test)) for k, v in sc(ys, np.full_like(ys, maj)).items()}}]

# classical models
# from lecture 4
logreg = LogisticRegression(C=0.1, max_iter=2000)
# from precept 9
svm = LinearSVC(C=0.01, max_iter=5000, random_state=args.seed)
# from lecture 7
rf = RF(300, n_jobs=n_cpu, random_state=args.seed, min_samples_leaf=2)
# from lecture 8
knn = KNN(n_neighbors = 15, weights="distance", n_jobs=n_cpu)
models = [
    ("Logistic regression (C=0.1)", logreg, (X_train_s, X_valid_s, X_test_s)),
    ("Linear SVM (C=0.01)", svm, (X_train_s, X_valid_s, X_test_s)),
    ("Random forest (300 trees)", rf, (X_train_s, X_valid_s, X_test_s)),
    ("kNN (k=15, PCA-256)", knn, (P_train, P_valid, P_test)),
]

# train models
print(rows[0], flush=True)
for name, model, (F_train, F_valid, F_test) in models:
    # from lecture 13
    start = time.time()
    # from lecture 4
    model.fit(F_train, y_train)
    end = time.time()
    sec = end - start
    r = {"model": name, "fit_seconds": round(sec, 1)}
    # from lecture 4
    for s, F_s, y_s in (("valid", F_valid, y_valid), ("test", F_test, y_test)):
        y_pred = model.predict(F_s)
        r.update({f"{s}_{k}": round(v, 4) for k, v in sc(y_s, y_pred).items()})
    rows.append(r); print(r, flush=True)

# save
out = f"classical_results_{args.stamp}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[1])); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print("wrote", out)
