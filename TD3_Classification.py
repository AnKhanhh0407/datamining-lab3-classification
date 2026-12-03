"""Labwork 3 - Classification I

Part 1: K-Nearest Neighbors (KNN) on two labelled datasets.
Part 2: Support Vector Machines (SVM) on the same two datasets (one binary, one multi-class).

Datasets (UCI, saved in data/):
  - Breast Cancer Wisconsin (Diagnostic): 569 tumours, 30 features, 2 classes
  - Wine: 178 wines, 13 chemical features, 3 grape cultivars

Run from this folder:  python TD3_Classification.py
Figures go to figures/, numbers to results/ and the terminal.
"""
# %% Imports and settings
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, LeaveOneOut, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")
DATA, FIG, RES = Path("data"), Path("figures"), Path("results")
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED = 42
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MUTED, GRID = "#898781", "#e1e0d9"
sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": "white", "axes.facecolor": "white", "grid.color": GRID,
    "axes.edgecolor": "#c3c2b7", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
RESULTS = {}


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def show(title, obj):
    print(f"\n=== {title} ===")
    print(obj)


def err(model, Xtr, ytr, Xte, yte):
    return 1 - model.fit(Xtr, ytr).score(Xte, yte)


# %% ================================================================================
# DATA
# ==================================================================================
DATASETS = {}
for name, file, classes in [("Breast Cancer", "breast_cancer.csv", ["malignant", "benign"]),
                            ("Wine", "wine.csv", ["cultivar 1", "cultivar 2", "cultivar 3"])]:
    df = pd.read_csv(DATA / file)
    X, y = df.drop(columns="target"), df["target"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    DATASETS[name] = dict(X=X, y=y, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, classes=classes)
    rng = (X.max() - X.min())
    info = {"rows": len(df), "features": X.shape[1], "missing": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()),
            "class counts": {classes[i]: int((y == i).sum()) for i in range(len(classes))},
            "train rows": len(ytr), "test rows": len(yte),
            "smallest range": [rng.idxmin(), round(float(rng.min()), 4)],
            "largest range": [rng.idxmax(), round(float(rng.max()), 1)]}
    RESULTS[f"data_{name}"] = info
    print(name, json.dumps(info, default=str))

# %% ================================================================================
# PART 1. KNN
# ==================================================================================

# %% 1.2 Baseline KNN (k = 5, Euclidean distance, raw features)
base = {}
for name, d in DATASETS.items():
    knn = KNeighborsClassifier(n_neighbors=5)
    e = err(knn, d["Xtr"], d["ytr"], d["Xte"], d["yte"])
    base[name] = {"test error (raw, k=5)": e, "test accuracy": 1 - e}
show("1.2 Baseline KNN, k = 5, raw features", pd.DataFrame(base).T)
RESULTS["knn_baseline"] = base

# %% 1.3 + 1.4 Different k, with and without scaling
KS = list(range(1, 31))
scalers = {"raw": None, "standardised": StandardScaler, "min-max normalised": MinMaxScaler}
k_curves = {}
for name, d in DATASETS.items():
    rows = []
    for k in KS:
        row = {"k": k}
        for sname, sc in scalers.items():
            model = KNeighborsClassifier(n_neighbors=k) if sc is None else make_pipeline(sc(), KNeighborsClassifier(n_neighbors=k))
            model.fit(d["Xtr"], d["ytr"])
            row[f"train error, {sname}"] = 1 - model.score(d["Xtr"], d["ytr"])
            row[f"test error, {sname}"] = 1 - model.score(d["Xte"], d["yte"])
        rows.append(row)
    k_curves[name] = pd.DataFrame(rows).set_index("k")
    t = k_curves[name]
    summary = {s: {"error at k=1": t.loc[1, f"test error, {s}"], "error at k=5": t.loc[5, f"test error, {s}"],
                   "best test error": t[f"test error, {s}"].min(), "k of best": int(t[f"test error, {s}"].idxmin()),
                   "error at k=30": t.loc[30, f"test error, {s}"]} for s in scalers}
    show(f"1.3/1.4 {name}: test error by k and scaling", pd.DataFrame(summary).T.round(4))
    RESULTS[f"knn_k_{name}"] = pd.DataFrame(summary).T.round(4).to_dict(orient="index")
    RESULTS[f"knn_k_curve_{name}"] = t.round(4).to_dict(orient="index")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (name, t) in zip(axes, k_curves.items()):
    for (sname, col), ls in zip([("raw", C[1]), ("standardised", C[0]), ("min-max normalised", C[2])], ["-", "-", "--"]):
        ax.plot(t.index, 100 * t[f"test error, {sname}"], color=col, linestyle=ls, marker="o", markersize=3.5, linewidth=1.8, label=f"test, {sname}")
    ax.plot(t.index, 100 * t["train error, standardised"], color=C[0], linestyle=":", linewidth=1.5, label="train, standardised")
    ax.set(title=f"{name}: KNN error against k", xlabel="number of neighbours k", ylabel="error (%)")
    ax.legend(frameon=False, fontsize=8)
savefig("knn_k_and_scaling")

# Why scaling matters: which feature dominates the raw distances?
for name, d in DATASETS.items():
    var = d["Xtr"].var()
    RESULTS[f"knn_var_share_{name}"] = {"top feature": var.idxmax(), "share of total variance (%)": round(100 * var.max() / var.sum(), 2)}
show("Share of total variance taken by the largest feature (raw data)",
     pd.DataFrame({n: RESULTS[f"knn_var_share_{n}"] for n in DATASETS}).T)

# %% 1.5 PCA and SVD
K_FIX = 5
dr_rows, dr_curves = [], {}
for name, d in DATASETS.items():
    p = d["X"].shape[1]
    curve = []
    for m in range(1, p + 1):
        pca = make_pipeline(StandardScaler(), PCA(n_components=m, random_state=SEED), KNeighborsClassifier(K_FIX))
        svd = make_pipeline(MinMaxScaler(), TruncatedSVD(n_components=m, random_state=SEED), KNeighborsClassifier(K_FIX)) if m < p else None
        pca_raw = make_pipeline(PCA(n_components=m, random_state=SEED), KNeighborsClassifier(K_FIX))
        row = {"components": m,
               "PCA (standardised)": err(pca, d["Xtr"], d["ytr"], d["Xte"], d["yte"]),
               "SVD (min-max, not centred)": err(svd, d["Xtr"], d["ytr"], d["Xte"], d["yte"]) if svd else np.nan,
               "PCA on raw data": err(pca_raw, d["Xtr"], d["ytr"], d["Xte"], d["yte"])}
        curve.append(row)
    dr_curves[name] = pd.DataFrame(curve).set_index("components")
    full_std = err(make_pipeline(StandardScaler(), KNeighborsClassifier(K_FIX)), d["Xtr"], d["ytr"], d["Xte"], d["yte"])
    expl = np.cumsum(PCA().fit(StandardScaler().fit_transform(d["Xtr"])).explained_variance_ratio_)
    for m in [1, 2, 3, 5, 10]:
        if m <= p:
            r = dr_curves[name].loc[m]
            dr_rows.append({"dataset": name, "components": m, "variance kept by PCA (%)": round(100 * expl[m - 1], 1),
                            "PCA error": r["PCA (standardised)"], "SVD error": r["SVD (min-max, not centred)"],
                            "PCA on raw data error": r["PCA on raw data"], "all features, standardised": full_std})
dr_table = pd.DataFrame(dr_rows).set_index(["dataset", "components"])
show("1.5 KNN (k = 5) after PCA / SVD", dr_table.round(4))
RESULTS["knn_pca_svd"] = {f"{a}|{b}": v for (a, b), v in dr_table.round(4).to_dict(orient="index").items()}

# Check: after standardisation (centred data) PCA and SVD give the same projection up to sign
d = DATASETS["Wine"]
Zs = StandardScaler().fit_transform(d["Xtr"])
same = np.allclose(np.abs(PCA(3).fit_transform(Zs)), np.abs(TruncatedSVD(3, algorithm="arpack").fit_transform(Zs)), atol=1e-6)
RESULTS["pca_equals_svd_on_centred_data"] = bool(same)
print("PCA and SVD identical on centred data:", same)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (name, t) in zip(axes, dr_curves.items()):
    full_std = dr_table.loc[name]["all features, standardised"].iloc[0]
    ax.plot(t.index, 100 * t["PCA (standardised)"], color=C[0], marker="o", markersize=4, linewidth=2, label="PCA (after standardisation)")
    ax.plot(t.index, 100 * t["SVD (min-max, not centred)"], color=C[2], marker="s", markersize=4, linewidth=2, label="SVD (after min-max, not centred)")
    ax.plot(t.index, 100 * t["PCA on raw data"], color=C[1], marker="^", markersize=4, linewidth=1.5, label="PCA on raw (unscaled) data")
    ax.axhline(100 * full_std, color=MUTED, linestyle="--", linewidth=1)
    ax.text(t.index.max(), 100 * full_std, "  all features, standardised", va="bottom", ha="right", fontsize=8, color=MUTED)
    ax.set(title=f"{name}: KNN (k = 5) error after dimensionality reduction", xlabel="number of components kept", ylabel="test error (%)")
    ax.legend(frameon=False, fontsize=8)
savefig("knn_pca_svd")

# %% 1.6 K-fold CV to choose k   and   1.7 LOOCV
cv_rows, cv_curves = [], {}
for name, d in DATASETS.items():
    folds = {"5-fold": StratifiedKFold(5, shuffle=True, random_state=SEED),
             "10-fold": StratifiedKFold(10, shuffle=True, random_state=SEED),
             "LOOCV": LeaveOneOut()}
    curve = {}
    times = {}
    for fname, cv in folds.items():
        t0 = time.perf_counter()
        curve[fname] = [1 - cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                                            d["Xtr"], d["ytr"], cv=cv).mean() for k in KS]
        times[fname] = time.perf_counter() - t0
    cv_curves[name] = pd.DataFrame(curve, index=KS)
    for fname in folds:
        k_best = int(cv_curves[name][fname].idxmin())
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(k_best)).fit(d["Xtr"], d["ytr"])
        n_fits = {"5-fold": 5, "10-fold": 10, "LOOCV": len(d["ytr"])}[fname]
        cv_rows.append({"dataset": name, "method": fname, "chosen k": k_best,
                        "CV error at chosen k": cv_curves[name][fname].min(),
                        "test error at chosen k": 1 - model.score(d["Xte"], d["yte"]),
                        "models trained per k": n_fits, "time for 30 values of k (s)": times[fname]})
cv_table = pd.DataFrame(cv_rows).set_index(["dataset", "method"])
show("1.6/1.7 Choosing k with 5-fold, 10-fold and leave-one-out CV (standardised data)", cv_table.round(4))
RESULTS["knn_cv"] = {f"{a}|{b}": v for (a, b), v in cv_table.round(4).to_dict(orient="index").items()}

# Spread of the 5-fold estimate: repeat with 20 different shuffles at the chosen k
spread = {}
for name, d in DATASETS.items():
    k5 = int(cv_table.loc[(name, "5-fold"), "chosen k"])
    vals = [1 - cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k5)), d["Xtr"], d["ytr"],
                                cv=StratifiedKFold(5, shuffle=True, random_state=s)).mean() for s in range(20)]
    fold_scores = 1 - cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k5)), d["Xtr"], d["ytr"],
                                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    spread[name] = {"k": k5, "5-fold error, lowest of 20 shuffles": min(vals), "highest of 20 shuffles": max(vals),
                    "single folds: lowest": fold_scores.min(), "single folds: highest": fold_scores.max()}
show("5-fold CV: how much the estimate moves", pd.DataFrame(spread).T.round(4))
RESULTS["knn_cv_spread"] = pd.DataFrame(spread).T.round(4).to_dict(orient="index")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (name, t) in zip(axes, cv_curves.items()):
    for (fname, col, mk) in [("5-fold", C[0], "o"), ("10-fold", C[2], "s"), ("LOOCV", C[1], "^")]:
        ax.plot(t.index, 100 * t[fname], color=col, marker=mk, markersize=3.5, linewidth=1.8, label=fname)
        kb = int(t[fname].idxmin())
        ax.plot([kb], [100 * t[fname].min()], marker=mk, markersize=10, color=col, markeredgecolor="#0b0b0b")
    ax.set(title=f"{name}: cross-validation error against k", xlabel="number of neighbours k", ylabel="CV error (%)")
    ax.legend(frameon=False, fontsize=8, title="large marker = chosen k", title_fontsize=8)
savefig("knn_cv_loocv")

# %% ================================================================================
# PART 2. SVM
# ==================================================================================

# %% 2.2 Data distribution and linear separability
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
sep = {}
for ax, (name, d) in zip(axes, DATASETS.items()):
    Z = StandardScaler().fit_transform(d["X"])
    P = PCA(2).fit(Z)
    Z2 = P.transform(Z)
    for c in np.unique(d["y"]):
        m = d["y"] == c
        ax.scatter(Z2[m, 0], Z2[m, 1], s=14, alpha=0.7, color=C[c], label=d["classes"][c], linewidths=0)
    ax.set(title=f"{name}: first two PCA components",
           xlabel=f"PC1 ({100 * P.explained_variance_ratio_[0]:.0f}% of variance)",
           ylabel=f"PC2 ({100 * P.explained_variance_ratio_[1]:.0f}% of variance)")
    ax.legend(frameon=False)
    # Linear separability test: a linear SVM with a very large C on ALL standardised data
    hard = SVC(kernel="linear", C=1e6).fit(Z, d["y"])
    hard2 = SVC(kernel="linear", C=1e6).fit(Z2, d["y"])
    sep[name] = {"training accuracy, all features": hard.score(Z, d["y"]),
                 "training accuracy, 2 PCA components": hard2.score(Z2, d["y"]),
                 "support vectors": int(hard.n_support_.sum())}
savefig("svm_data_pca")
show("2.2 Linear separability (linear SVM, C = 1,000,000, trained on all data)", pd.DataFrame(sep).T)
RESULTS["svm_separability"] = sep

# %% 2.3 Kernels with default settings
kernels = {"linear": dict(kernel="linear"), "polynomial, degree 2": dict(kernel="poly", degree=2),
           "polynomial, degree 3": dict(kernel="poly", degree=3), "RBF": dict(kernel="rbf"),
           "sigmoid": dict(kernel="sigmoid")}
kern_rows = []
for name, d in DATASETS.items():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for kname, kw in kernels.items():
        model = make_pipeline(StandardScaler(), SVC(**kw))
        t0 = time.perf_counter()
        cvacc = cross_val_score(model, d["Xtr"], d["ytr"], cv=cv).mean()
        model.fit(d["Xtr"], d["ytr"])
        kern_rows.append({"dataset": name, "kernel": kname, "5-fold CV accuracy": cvacc,
                          "test accuracy": model.score(d["Xte"], d["yte"]),
                          "support vectors": int(model[-1].n_support_.sum()), "time (s)": time.perf_counter() - t0})
kern_table = pd.DataFrame(kern_rows).set_index(["dataset", "kernel"])
show("2.3 SVM kernels (C = 1, default gamma, standardised data)", kern_table.round(4))
RESULTS["svm_kernels"] = {f"{a}|{b}": v for (a, b), v in kern_table.round(4).to_dict(orient="index").items()}

# The slides define the polynomial kernel as (x.y + 1)^d; scikit-learn uses coef0 = 0 by default.
poly_rows = []
for name, d in DATASETS.items():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for deg in (2, 3):
        for c0 in (0, 1):
            model = make_pipeline(StandardScaler(), SVC(kernel="poly", degree=deg, coef0=c0))
            poly_rows.append({"dataset": name, "degree": deg, "coef0": c0,
                              "5-fold CV accuracy": cross_val_score(model, d["Xtr"], d["ytr"], cv=cv).mean(),
                              "test accuracy": model.fit(d["Xtr"], d["ytr"]).score(d["Xte"], d["yte"])})
poly_table = pd.DataFrame(poly_rows).set_index(["dataset", "degree", "coef0"])
show("2.3 Polynomial kernel without (coef0 = 0) and with (coef0 = 1) the constant term", poly_table.round(4))
RESULTS["svm_poly_coef0"] = {f"{a}|{b}|{c}": v for (a, b, c), v in poly_table.round(4).to_dict(orient="index").items()}

# %% 2.4 Hyperparameters C and gamma, chosen by 5-fold CV
CS = [0.01, 0.1, 1, 10, 100, 1000]
GAMMAS = [0.0001, 0.001, 0.01, 0.1, 1, 10]
best_models, grid_tables, best_rows = {}, {}, []
for name, d in DATASETS.items():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pipe = make_pipeline(StandardScaler(), SVC())
    grid = [{"svc__kernel": ["rbf"], "svc__C": CS, "svc__gamma": GAMMAS},
            {"svc__kernel": ["linear"], "svc__C": CS},
            {"svc__kernel": ["poly"], "svc__degree": [2, 3], "svc__C": CS, "svc__gamma": ["scale"]}]
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1).fit(d["Xtr"], d["ytr"])
    res = pd.DataFrame(gs.cv_results_)
    rbf = res[res.param_svc__kernel == "rbf"]
    grid_tables[name] = rbf.pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")
    best_models[name] = gs.best_estimator_
    for kern in ["rbf", "linear", "poly"]:
        r = res[res.param_svc__kernel == kern].sort_values(["rank_test_score", "param_svc__C"]).iloc[0]
        best_rows.append({"dataset": name, "kernel": kern, "best C": r["param_svc__C"],
                          "best gamma": r.get("param_svc__gamma", "-") if kern == "rbf" else "-",
                          "degree": r.get("param_svc__degree", "-") if kern == "poly" else "-",
                          "5-fold CV accuracy": r["mean_test_score"]})
    RESULTS[f"svm_best_{name}"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in gs.best_params_.items()}
    RESULTS[f"svm_best_cv_{name}"] = round(float(gs.best_score_), 4)
    show(f"2.4 {name}: RBF grid, 5-fold CV accuracy (rows C, columns gamma)", grid_tables[name].round(3))
best_table = pd.DataFrame(best_rows).set_index(["dataset", "kernel"])
show("2.4 Best settings per kernel", best_table)
RESULTS["svm_best_per_kernel"] = {f"{a}|{b}": {k: str(v) for k, v in r.items()} for (a, b), r in best_table.to_dict(orient="index").items()}
print("Overall best:", {n: RESULTS[f"svm_best_{n}"] for n in DATASETS})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, (name, g) in zip(axes, grid_tables.items()):
    sns.heatmap(100 * g, annot=True, fmt=".1f", cmap=sns.light_palette(C[0], as_cmap=True), vmin=50, vmax=100,
                cbar_kws={"label": "5-fold CV accuracy (%)"}, ax=ax, linewidths=1, linecolor="white")
    ax.set(title=f"{name}: RBF kernel, accuracy for each C and gamma", xlabel="gamma", ylabel="C")
    ax.invert_yaxis()
savefig("svm_grid_c_gamma")

# %% 2.5 Evaluation on the test set
eval_rows, cms = [], {}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
for i, (name, d) in enumerate(DATASETS.items()):
    model = best_models[name]
    pred = model.predict(d["Xte"])
    avg = "binary" if len(d["classes"]) == 2 else "macro"
    row = {"dataset": name, "accuracy": accuracy_score(d["yte"], pred),
           "precision": precision_score(d["yte"], pred, average=avg, pos_label=0) if avg == "binary" else precision_score(d["yte"], pred, average=avg),
           "recall": recall_score(d["yte"], pred, average=avg, pos_label=0) if avg == "binary" else recall_score(d["yte"], pred, average=avg),
           "F1": f1_score(d["yte"], pred, average=avg, pos_label=0) if avg == "binary" else f1_score(d["yte"], pred, average=avg),
           "errors": int((pred != d["yte"]).sum()), "test rows": len(pred)}
    cm = confusion_matrix(d["yte"], pred)
    cms[name] = cm.tolist()
    show(f"2.5 {name}: classification report", classification_report(d["yte"], pred, target_names=d["classes"], digits=3))
    sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(C[0], as_cmap=True), cbar=False, ax=axes[i],
                xticklabels=d["classes"], yticklabels=d["classes"], linewidths=1, linecolor="white")
    axes[i].set(title=f"{name}: confusion matrix (test set)", xlabel="predicted class", ylabel="true class")
    if avg == "binary":
        # malignant (class 0) is the positive class
        score = -model.decision_function(d["Xte"])
        fpr, tpr, _ = roc_curve(d["yte"] == 0, score)
        auc = roc_auc_score(d["yte"] == 0, score)
        row["AUC"] = auc
        axes[2].plot(fpr, tpr, color=C[0], linewidth=2, label=f"SVM, AUC = {auc:.3f}")
        axes[2].plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="random guess")
        axes[2].set(title="Breast Cancer: ROC curve (positive = malignant)", xlabel="false positive rate",
                    ylabel="true positive rate")
        axes[2].legend(frameon=False, loc="lower right")
    eval_rows.append(row)
savefig("svm_evaluation")
eval_table = pd.DataFrame(eval_rows).set_index("dataset")
show("2.5 Test-set metrics of the best SVM (Breast Cancer: positive class = malignant; Wine: macro average)", eval_table.round(4))
RESULTS["svm_test_metrics"] = eval_table.round(4).to_dict(orient="index")
RESULTS["svm_confusion"] = cms

# %% 2.6 Multi-class: One-vs-One and One-vs-Rest on Wine
d = DATASETS["Wine"]
bp = RESULTS["svm_best_Wine"]
kern = bp["svc__kernel"]
kw = {"kernel": kern, "C": bp["svc__C"]}
if kern == "rbf":
    kw["gamma"] = bp["svc__gamma"]
if kern == "poly":
    kw["degree"] = bp["svc__degree"]
strategies = {
    "SVC (built-in One-vs-One)": make_pipeline(StandardScaler(), SVC(**kw)),
    "One-vs-One (explicit)": make_pipeline(StandardScaler(), OneVsOneClassifier(SVC(**kw))),
    "One-vs-Rest": make_pipeline(StandardScaler(), OneVsRestClassifier(SVC(**kw))),
    "LinearSVC (One-vs-Rest, linear)": make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000)),
}
mc_rows = []
for sname, model in strategies.items():
    cvacc = cross_val_score(model, d["Xtr"], d["ytr"], cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()
    t0 = time.perf_counter()
    model.fit(d["Xtr"], d["ytr"])
    fit_t = time.perf_counter() - t0
    inner = model[-1]
    n_clf = len(inner.estimators_) if hasattr(inner, "estimators_") else (3 if "SVC (built-in" in sname else 3)
    mc_rows.append({"strategy": sname, "binary classifiers": n_clf, "5-fold CV accuracy": cvacc,
                    "test accuracy": model.score(d["Xte"], d["yte"]), "fit time (ms)": 1000 * fit_t})
mc_table = pd.DataFrame(mc_rows).set_index("strategy")
show(f"2.6 Wine: multi-class strategies (SVM settings {kw})", mc_table.round(4))
RESULTS["svm_multiclass"] = mc_table.round(4).to_dict(orient="index")
RESULTS["svm_multiclass_settings"] = {k: str(v) for k, v in kw.items()}

# With 3 classes both strategies train 3 classifiers, so on the full data they agree.
# A harder setting shows the difference: only the first 2 PCA components and a linear kernel.
Ztr2 = make_pipeline(StandardScaler(), PCA(2)).fit(d["Xtr"])
A_tr, A_te = Ztr2.transform(d["Xtr"]), Ztr2.transform(d["Xte"])
duo = {"One-vs-One": OneVsOneClassifier(SVC(kernel="linear", C=0.01)),
       "One-vs-Rest": OneVsRestClassifier(SVC(kernel="linear", C=0.01))}
xx, yy = np.meshgrid(np.linspace(A_tr[:, 0].min() - 1, A_tr[:, 0].max() + 1, 400),
                     np.linspace(A_tr[:, 1].min() - 1, A_tr[:, 1].max() + 1, 400))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
duo_rows = []
from matplotlib.colors import ListedColormap
for ax, (sname, clf) in zip(axes, duo.items()):
    clf.fit(A_tr, d["ytr"])
    zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#cde2fb", "#f9d9cb", "#c6ecdd"])
    for c in range(3):
        m = d["ytr"] == c
        ax.scatter(A_tr[m, 0], A_tr[m, 1], s=18, color=C[c], label=d["classes"][c], edgecolors="white", linewidths=0.5)
    acc_tr, acc_te = clf.score(A_tr, d["ytr"]), clf.score(A_te, d["yte"])
    duo_rows.append({"strategy": sname, "binary classifiers": len(clf.estimators_),
                     "train accuracy": acc_tr, "test accuracy": acc_te})
    ax.set(title=f"Wine, 2 PCA components, linear SVM (C = 0.01): {sname}", xlabel="PC1", ylabel="PC2")
    ax.title.set_fontsize(10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
savefig("svm_ovo_ovr")
duo_table = pd.DataFrame(duo_rows).set_index("strategy")
agree = float((duo["One-vs-One"].predict(np.c_[xx.ravel(), yy.ravel()]) == duo["One-vs-Rest"].predict(np.c_[xx.ravel(), yy.ravel()])).mean())
show(f"2.6 Wine in 2D, linear SVM with C = 0.01 (share of the plane where both agree: {agree:.1%})", duo_table.round(4))
RESULTS["svm_ovo_ovr_2d"] = duo_table.round(4).to_dict(orient="index")
RESULTS["svm_ovo_ovr_2d_agreement"] = round(agree, 4)

json.dump(RESULTS, open(RES / "results.json", "w"), indent=1, default=str)
print("\nDone. Figures in figures/, numbers in results/.")
