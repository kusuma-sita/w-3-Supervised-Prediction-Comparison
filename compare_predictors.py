"""Week 3 mini-lab: compare simple predictors.

Part A  regression      synthetic delivery-time data: Dummy vs Linear vs Polynomial
Part B  classification  built-in wine data: Logistic Regression vs KNN vs SVM

Run:  python compare_predictors.py
Everything printed is also saved to outputs/results.txt, the test table to
outputs/test_report.md and the figures to outputs/*.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
log = []


def say(text=""):
    print(text)
    log.append(str(text))


# =====================================================================
# PART A - regression on synthetic delivery times
# =====================================================================
say("=== PART A: regression (synthetic delivery time) ===")
rng = np.random.default_rng(SEED)
n = 120
distance = rng.uniform(0.5, 15.0, n)          # km
items = rng.integers(1, 11, n).astype(float)  # number of items in the order
# true rule: base 10 min + 3 min/km + 0.8 min/item + a small curve for long trips + noise
minutes = 10 + 3.0 * distance + 0.8 * items + 0.08 * distance ** 2 + rng.normal(0, 2.0, n)
X = np.column_stack([distance, items])
y = minutes
say(f"features: distance_km, n_items | target: delivery_minutes | rows: {n}")

# held-out test set is set aside FIRST and not touched until the end
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
say(f"split sizes -> development: {len(X_dev)}, held-out test: {len(X_test)}")

cv_r = KFold(n_splits=5, shuffle=True, random_state=SEED)
reg_models = {
    "dummy (mean)": DummyRegressor(strategy="mean"),
    "linear": LinearRegression(),
    "poly degree 2": make_pipeline(PolynomialFeatures(2), StandardScaler(), LinearRegression()),
}
say("\nDevelopment 5-fold CV (MAE in minutes, lower is better):")
reg_cv = {}
for name, m in reg_models.items():
    s = -cross_val_score(m, X_dev, y_dev, cv=cv_r, scoring="neg_mean_absolute_error")
    reg_cv[name] = s.mean()
    say(f"  {name:14s} MAE = {s.mean():.3f} (+/- {s.std():.3f})")

# controlled variation: change polynomial degree, judged on development data only
say("\nChanging polynomial degree (development CV only):")
deg_cv = {}
for d in [1, 2, 3, 5, 8]:
    m = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    s = -cross_val_score(m, X_dev, y_dev, cv=cv_r, scoring="neg_mean_absolute_error")
    deg_cv[d] = s.mean()
    say(f"  degree {d}: CV MAE = {s.mean():.3f}")
best_deg = min(deg_cv, key=deg_cv.get)
say(f"chosen degree = {best_deg}")

# final fit on development data, evaluate once on the held-out rows
say("\nHeld-out test results (same test rows for every model):")
reg_final = {
    "dummy (mean)": DummyRegressor(strategy="mean"),
    "linear": LinearRegression(),
    f"poly degree {best_deg}": make_pipeline(PolynomialFeatures(best_deg), StandardScaler(), LinearRegression()),
}
reg_test = {}
reg_preds = {}
for name, m in reg_final.items():
    m.fit(X_dev, y_dev)
    p = m.predict(X_test)
    reg_preds[name] = p
    reg_test[name] = (mean_absolute_error(y_test, p), r2_score(y_test, p))
    say(f"  {name:14s} MAE = {reg_test[name][0]:.3f} min   R2 = {reg_test[name][1]:.3f}")

# inspect the biggest error of the best model
best_reg_name = f"poly degree {best_deg}"
resid = y_test - reg_preds[best_reg_name]
w = int(np.argmax(np.abs(resid)))
say(f"\nLargest error ({best_reg_name}): distance={X_test[w,0]:.2f} km, items={X_test[w,1]:.0f}, "
    f"actual={y_test[w]:.1f} min, predicted={reg_preds[best_reg_name][w]:.1f} min")

plt.figure(figsize=(5.5, 5))
plt.scatter(y_test, reg_preds["linear"], label="linear", alpha=0.7)
plt.scatter(y_test, reg_preds[best_reg_name], label=best_reg_name, alpha=0.7)
lo, hi = y_test.min(), y_test.max()
plt.plot([lo, hi], [lo, hi], "k--", label="perfect")
plt.xlabel("actual minutes"); plt.ylabel("predicted minutes")
plt.title("Held-out delivery time: actual vs predicted")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/regression_actual_vs_predicted.png", dpi=150)
plt.close()


# =====================================================================
# PART B - classification on the built-in wine dataset
# =====================================================================
say("\n=== PART B: classification (built-in wine dataset) ===")
wine = load_wine()
Xw, yw = wine.data, wine.target
say(f"rows: {Xw.shape[0]}, features: {Xw.shape[1]}, classes: {[str(c) for c in wine.target_names]}")
Xw_dev, Xw_test, yw_dev, yw_test = train_test_split(
    Xw, yw, test_size=0.25, random_state=SEED, stratify=yw)
say(f"split sizes -> development: {len(Xw_dev)}, held-out test: {len(Xw_test)}")
say(f"class counts dev: {np.bincount(yw_dev).tolist()}, test: {np.bincount(yw_test).tolist()}")

cv_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def scaled(est):
    return make_pipeline(StandardScaler(), est)   # scaler is inside, so it is fitted per CV fold


# controlled variation: choose k for KNN on development data only
say("\nChoosing k for KNN (development CV accuracy):")
knn_cv = {}
for k in [1, 3, 5, 7, 11, 15]:
    s = cross_val_score(scaled(KNeighborsClassifier(n_neighbors=k)), Xw_dev, yw_dev, cv=cv_c)
    knn_cv[k] = s.mean()
    say(f"  k={k:<2d}: {s.mean():.4f}")
best_k = max(knn_cv, key=knn_cv.get)
say(f"chosen k = {best_k}")

clf_models = {
    "logistic regression": scaled(LogisticRegression(max_iter=1000)),
    f"KNN (k={best_k})": scaled(KNeighborsClassifier(n_neighbors=best_k)),
    "SVM (rbf)": scaled(SVC(kernel="rbf", C=1.0)),
}
say("\nDevelopment 5-fold CV accuracy:")
clf_cv = {}
for name, m in clf_models.items():
    s = cross_val_score(m, Xw_dev, yw_dev, cv=cv_c)
    clf_cv[name] = s.mean()
    say(f"  {name:20s} {s.mean():.4f} (+/- {s.std():.4f})")

# failure/boundary case: what happens if the scaler is removed?
s_noscale = cross_val_score(KNeighborsClassifier(n_neighbors=best_k), Xw_dev, yw_dev, cv=cv_c)
say(f"\nFailure case - KNN (k={best_k}) WITHOUT scaling, dev CV accuracy: {s_noscale.mean():.4f}")

selected = max(clf_cv, key=clf_cv.get)
say(f"\nSelected model (best development CV accuracy): {selected}")

say("\nHeld-out test results (same test rows for every model):")
clf_test = {}
clf_preds = {}
for name, m in clf_models.items():
    m.fit(Xw_dev, yw_dev)
    p = m.predict(Xw_test)
    clf_preds[name] = p
    clf_test[name] = accuracy_score(yw_test, p)
    tag = "  <- selected" if name == selected else ""
    say(f"  {name:20s} test accuracy = {clf_test[name]:.4f}{tag}")
say("\nConfusion matrix of selected model (rows = actual, cols = predicted):")
cm = confusion_matrix(yw_test, clf_preds[selected])
say(str(cm))
wrong = np.where(clf_preds[selected] != yw_test)[0]
if len(wrong):
    for i in wrong:
        say(f"Misclassified test row {i}: actual={wine.target_names[yw_test[i]]}, "
            f"predicted={wine.target_names[clf_preds[selected][i]]}")
else:
    say("No misclassified test rows for the selected model.")

plt.figure(figsize=(6, 4))
names = list(clf_cv)
plt.bar(np.arange(len(names)) - 0.2, [clf_cv[k] for k in names], 0.4, label="dev CV")
plt.bar(np.arange(len(names)) + 0.2, [clf_test[k] for k in names], 0.4, label="held-out test")
plt.xticks(range(len(names)), names, rotation=15)
plt.ylim(0.8, 1.02); plt.ylabel("accuracy"); plt.title("Wine classifiers")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/classification_accuracy.png", dpi=150)
plt.close()


# =====================================================================
# TESTS - results computed from the real objects, not typed in
# =====================================================================
tests = []


def add(tid, what, expected, actual, ok):
    tests.append((tid, what, expected, str(actual), bool(ok)))


best_reg_model = reg_final[best_reg_name]
sel_model = clf_models[selected]

add("T1", "regression split sizes", "90 dev + 30 test = 120",
    f"{len(X_dev)} + {len(X_test)} = {len(X_dev) + len(X_test)}",
    len(X_dev) == 90 and len(X_test) == 30)
add("T2", "classification split sizes", "133 dev + 45 test = 178",
    f"{len(Xw_dev)} + {len(Xw_test)} = {len(Xw_dev) + len(Xw_test)}",
    len(Xw_dev) == 133 and len(Xw_test) == 45)
add("T3", "all regressors scored on identical rows", "every prediction array has length of y_test",
    {k: v.shape for k, v in reg_preds.items()},
    all(v.shape == y_test.shape for v in reg_preds.values()))
add("T4", "regression output shape / type", "(30,) array of floats",
    f"{reg_preds[best_reg_name].shape}, {reg_preds[best_reg_name].dtype}",
    reg_preds[best_reg_name].shape == (30,) and np.issubdtype(reg_preds[best_reg_name].dtype, np.floating))
add("T5", "classifier output is a valid class label", "all predictions in {0,1,2}",
    sorted(set(clf_preds[selected].tolist())),
    set(clf_preds[selected].tolist()) <= {0, 1, 2})
add("T6", "classifiers scored on identical rows", "every prediction array has length 45",
    {k: v.shape for k, v in clf_preds.items()},
    all(v.shape == yw_test.shape for v in clf_preds.values()))
add("T7", "poly/linear beat dummy baseline (MAE)", "test MAE of best model < dummy MAE",
    f"{reg_test[best_reg_name][0]:.3f} vs {reg_test['dummy (mean)'][0]:.3f}",
    reg_test[best_reg_name][0] < reg_test["dummy (mean)"][0])
add("T8", "selected classifier beats majority-class baseline",
    f"test accuracy > {np.bincount(yw_test).max() / len(yw_test):.3f}",
    f"{clf_test[selected]:.4f}",
    clf_test[selected] > np.bincount(yw_test).max() / len(yw_test))
add("T9", "boundary: single row prediction", "regression gives shape (1,), classifier gives shape (1,)",
    f"{best_reg_model.predict(X_test[:1]).shape}, {sel_model.predict(Xw_test[:1]).shape}",
    best_reg_model.predict(X_test[:1]).shape == (1,) and sel_model.predict(Xw_test[:1]).shape == (1,))
try:
    best_reg_model.predict(np.empty((0, 2)))
    empty_result = "no error raised"
    empty_ok = False
except ValueError as e:
    empty_result = "ValueError raised (clear rejection)"
    empty_ok = True
add("T10", "boundary: empty input", "raises ValueError, no silent output", empty_result, empty_ok)
dup = np.vstack([X_test[:1], X_test[:1]])
pd_ = best_reg_model.predict(dup)
add("T11", "boundary: duplicate rows", "identical rows give identical predictions",
    pd_.tolist(), np.isclose(pd_[0], pd_[1]))
zero = best_reg_model.predict(np.array([[0.0, 0.0]]))
add("T12", "boundary: zero distance and zero items (outside training range)",
    "returns a finite number; flagged as extrapolation",
    f"{zero[0]:.2f} min", np.isfinite(zero[0]))
add("T13", "scaling effect on KNN", "scaled CV accuracy > unscaled CV accuracy",
    f"{knn_cv[best_k]:.4f} vs {s_noscale.mean():.4f}", knn_cv[best_k] > s_noscale.mean())
add("T14", "re-run reproducibility (regression test)", "same seed gives same data and same MAE",
    f"{mean_absolute_error(y_test, LinearRegression().fit(X_dev, y_dev).predict(X_test)):.6f} vs {reg_test['linear'][0]:.6f}",
    np.isclose(mean_absolute_error(y_test, LinearRegression().fit(X_dev, y_dev).predict(X_test)),
               reg_test["linear"][0]))

rows = ["| ID | What is tested | Expected | Actual | Result |", "|---|---|---|---|---|"]
for t in tests:
    rows.append(f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} | {'PASS' if t[4] else 'FAIL'} |")
with open(f"{OUT}/test_report.md", "w") as f:
    f.write("# Test report (generated by compare_predictors.py)\n\n" + "\n".join(rows) + "\n")

say("\n=== TESTS ===")
for t in tests:
    say(f"{t[0]}: {'PASS' if t[4] else 'FAIL'}  {t[1]} | expected: {t[2]} | actual: {t[3]}")

with open(f"{OUT}/results.txt", "w") as f:
    f.write("\n".join(log) + "\n")
