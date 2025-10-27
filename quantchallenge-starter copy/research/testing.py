#!/usr/bin/env python3
"""
Robust blended predictor (LightGBM + CatBoost + RandomForest base learners,
Ridge meta-learner). This version avoids passing 'verbose' to LGBM.fit()
so it works across LightGBM versions.
Outputs: predictions.csv with columns id, Y1, Y2
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Optional boosters
_HAS_LGB = True
_HAS_CAT = True
try:
    from lightgbm import LGBMRegressor
except Exception as e:
    print("LightGBM import failed — will fallback. Error:", e)
    _HAS_LGB = False

try:
    from catboost import CatBoostRegressor
except Exception as e:
    print("CatBoost import failed — will fallback. Error:", e)
    _HAS_CAT = False

# ---------------------------
# Config (tweak to taste)
# ---------------------------
TRAIN_PATH = "/Users/aryan/Documents/Aryan/Projects/quantchallenge-starter/data/train.csv"
TRAIN_NEW_PATH = "/Users/aryan/Documents/Aryan/Projects/quantchallenge-starter/data/train_new.csv"
TEST_PATH = "/Users/aryan/Documents/Aryan/Projects/quantchallenge-starter/data/test.csv"
TEST_NEW_PATH = "/Users/aryan/Documents/Aryan/Projects/quantchallenge-starter/data/test_new.csv"

OUTPUT_PATH = "predictions.csv"
SAMPLE_OUTPUT_PATH = "sample_predictions.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.18
TOP_K_FEATURES = 60
TIME_LIMIT_MIN = 10.0  # informational

# LightGBM params (constructors) - do NOT pass 'verbose' into fit()
LGB_QUICK_PARAMS = dict(n_estimators=250, learning_rate=0.12, num_leaves=64,
                       random_state=RANDOM_STATE, n_jobs=-1)
LGB_FINAL_PARAMS = dict(n_estimators=1000, learning_rate=0.05, num_leaves=64,
                       random_state=RANDOM_STATE, n_jobs=-1)

# CatBoost params (we set verbose in constructor, not in fit)
CAT_FINAL_PARAMS = dict(iterations=800, learning_rate=0.05, depth=6,
                        random_seed=RANDOM_STATE, verbose=0)

RIDGE_ALPHA = 1.0
INTERACT_TOP_K = 10
POLY_TOP_K = 8
USE_GPU = False  # set True if you have GPU-enabled installs

# ---------------------------
# Helpers
# ---------------------------

def ensure_id(df):
    if "id" not in df.columns:
        df = df.reset_index(drop=True)
        df.insert(0, "id", range(1, len(df) + 1))
    return df

def robust_read_csv(path, fallback_names=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    try:
        return pd.read_csv(path)
    except Exception:
        if fallback_names:
            return pd.read_csv(path, header=None, names=fallback_names)
        raise

def prepare_data():
    # read main train
    train_df = robust_read_csv(TRAIN_PATH)
    train_df = ensure_id(train_df)

    # read train_new with columns O,P (if available)
    train_new = None
    try:
        train_new = robust_read_csv(TRAIN_NEW_PATH)
    except Exception:
        try:
            train_new = robust_read_csv(TRAIN_NEW_PATH, fallback_names=["O", "P"])
        except Exception:
            train_new = None

    if train_new is not None:
        train_new = ensure_id(train_new)
        train_new = train_new.loc[:, train_new.columns.intersection(["id", "O", "P"])]
        train = pd.merge(train_df, train_new, on="id", how="left")
    else:
        train = train_df.copy()

    # read test and test_new similarly
    test_df = robust_read_csv(TEST_PATH)
    test_df = ensure_id(test_df)

    test_new = None
    try:
        test_new = robust_read_csv(TEST_NEW_PATH)
    except Exception:
        try:
            test_new = robust_read_csv(TEST_NEW_PATH, fallback_names=["O", "P"])
        except Exception:
            test_new = None

    if test_new is not None:
        test_new = ensure_id(test_new)
        test_new = test_new.loc[:, test_new.columns.intersection(["id", "O", "P"])]
        test = pd.merge(test_df, test_new, on="id", how="left")
    else:
        test = test_df.copy()

    if "Y1" not in train.columns or "Y2" not in train.columns:
        raise RuntimeError("train.csv must contain columns Y1 and Y2")

    return train, test

# ---------------------------
# Main pipeline
# ---------------------------

def main():
    t0 = time.time()
    print("Loading & preparing data...")
    train, test = prepare_data()
    print("Train shape:", train.shape, "Test shape:", test.shape)

    # Ensure O,P exist and produce missing flags
    for df in (train, test):
        for col in ["O", "P"]:
            if col not in df.columns:
                df[col] = np.nan
            df[f"{col}_missing"] = df[col].isna().astype(int)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Build numeric feature list (exclude id,Y1,Y2)
    exclude = {"id", "Y1", "Y2"}
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude]
    if len(feature_cols) == 0:
        raise RuntimeError("No numeric features found. Check your input files.")

    X = train[feature_cols].copy()
    y1 = train["Y1"].values
    y2 = train["Y2"].values
    X_test = test[feature_cols].copy()
    for c in feature_cols:
        if c not in X_test.columns:
            X_test[c] = np.nan
    X_test = X_test[feature_cols]

    print("Numeric features:", len(feature_cols))

    # Impute median
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_cols)

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=feature_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_imp), columns=feature_cols)

    # Quick feature selection via LightGBM (or RF fallback)
    top_features = feature_cols
    try:
        if _HAS_LGB:
            print("Running quick LightGBM for feature selection (y1)...")
            quick = LGBMRegressor(**LGB_QUICK_PARAMS)
            # keep fit call minimal - do NOT pass 'verbose' into fit()
            quick.fit(X_scaled, y1)
            importance = pd.Series(quick.feature_importances_, index=X_scaled.columns).sort_values(ascending=False)
            k = min(TOP_K_FEATURES, len(importance))
            top_features = importance.index[:k].tolist()
            print(f"Selected top {k} features via LightGBM quick run.")
        else:
            raise RuntimeError("LGB not available")
    except Exception as e:
        print("Quick LightGBM selection failed or LGB not available — falling back to RandomForest:", e)
        rf_quick = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)
        rf_quick.fit(X_scaled, y1)
        importance = pd.Series(rf_quick.feature_importances_, index=X_scaled.columns).sort_values(ascending=False)
        k = min(TOP_K_FEATURES, len(importance))
        top_features = importance.index[:k].tolist()
        print(f"Selected top {k} features via RandomForest fallback.")

    # Reduce matrices to top features
    X_sel = X_scaled[top_features].copy()
    X_test_sel = X_test_scaled[top_features].copy()

    # Cheap feature expansions: O/P interactions and squares
    interact_src = [f for f in ["O", "P"] if f in X_sel.columns]
    interact_with = top_features[:INTERACT_TOP_K]
    for src in interact_src:
        for f in interact_with:
            if src == f:
                continue
            name = f"{src}_x_{f}"
            X_sel[name] = X_sel[src] * X_sel[f]
            X_test_sel[name] = X_test_sel[src] * X_test_sel[f]

    for f in top_features[:POLY_TOP_K]:
        sq = f"{f}_sq"
        X_sel[sq] = X_sel[f] * X_sel[f]
        X_test_sel[sq] = X_test_sel[f] * X_test_sel[f]

    # Ensure test aligns
    X_test_sel = X_test_sel.reindex(columns=X_sel.columns, fill_value=0.0)

    # Single train/validation split (same for both targets)
    X_tr, X_val, y1_tr, y1_val, y2_tr, y2_val = train_test_split(
        X_sel, y1, y2, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print("Train/val sizes:", X_tr.shape, X_val.shape)

    # Train base learners
    models_y1 = {}
    models_y2 = {}

    # Helper to fit LightGBM safely with early stopping if supported
    def fit_lgb_safe(Xtr, ytr, Xval, yval, params):
        model = LGBMRegressor(**params)
        try:
            # many LGBM versions accept early_stopping_rounds
            model.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric="rmse", early_stopping_rounds=50)
        except TypeError:
            # if that fails, fall back to a simple fit without early stopping
            model.fit(Xtr, ytr)
        return model

    # Train LightGBM if available
    if _HAS_LGB:
        try:
            params = LGB_FINAL_PARAMS.copy()
            if USE_GPU:
                params.update({"device": "gpu"})
            print("Training LightGBM for Y1...")
            models_y1["lgb"] = fit_lgb_safe(X_tr, y1_tr, X_val, y1_val, params)
            print("Training LightGBM for Y2...")
            models_y2["lgb"] = fit_lgb_safe(X_tr, y2_tr, X_val, y2_val, params)
        except Exception as e:
            print("LightGBM training failed — skipping LGB models:", e)
            models_y1.pop("lgb", None); models_y2.pop("lgb", None)

    # Train CatBoost if available (create with verbose=0)
    if _HAS_CAT:
        try:
            cparams = CAT_FINAL_PARAMS.copy()
            if USE_GPU:
                cparams.update({"task_type": "GPU"})
            print("Training CatBoost for Y1...")
            cb1 = CatBoostRegressor(**cparams)
            # avoid passing verbose to fit; constructor verbose=0 set
            cb1.fit(X_tr, y1_tr, eval_set=(X_val, y1_val), early_stopping_rounds=50, use_best_model=True)
            models_y1["cat"] = cb1

            print("Training CatBoost for Y2...")
            cb2 = CatBoostRegressor(**cparams)
            cb2.fit(X_tr, y2_tr, eval_set=(X_val, y2_val), early_stopping_rounds=50, use_best_model=True)
            models_y2["cat"] = cb2
        except Exception as e:
            print("CatBoost training failed — skipping CatBoost models:", e)
            models_y1.pop("cat", None); models_y2.pop("cat", None)

    # Always include RandomForest fallback (reasonably sized)
    print("Training RandomForest fallback for Y1 and Y2 (this always runs)...")
    rf_y1 = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE).fit(X_tr, y1_tr)
    rf_y2 = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE).fit(X_tr, y2_tr)
    models_y1["rf"] = rf_y1
    models_y2["rf"] = rf_y2

    # build validation-level predictions from base learners
    def get_base_preds(models, X_val_in, X_test_in):
        preds_val = []
        preds_test = []
        model_order = []
        for name in ["lgb", "cat", "rf"]:
            if name in models:
                model = models[name]
                pv = model.predict(X_val_in)
                pt = model.predict(X_test_in)
                preds_val.append(pv)
                preds_test.append(pt)
                model_order.append(name)
        if len(preds_val) == 0:
            return np.empty((len(X_val_in), 0)), np.empty((len(X_test_in), 0)), []
        meta_val = np.vstack(preds_val).T
        meta_test = np.vstack(preds_test).T
        return meta_val, meta_test, model_order

    meta_val_y1, meta_test_y1, names_y1 = get_base_preds(models_y1, X_val, X_test_sel)
    meta_val_y2, meta_test_y2, names_y2 = get_base_preds(models_y2, X_val, X_test_sel)

    # Train lightweight Ridge meta-learner and predict
    def train_meta_and_predict(meta_val, y_val, meta_test):
        if meta_val.shape[1] == 0:
            return None, np.full_like(y_val, np.mean(y_val), dtype=float), np.full(meta_test.shape[0], np.mean(y_val), dtype=float)
        ss = StandardScaler()
        meta_val_s = ss.fit_transform(meta_val)
        meta_test_s = ss.transform(meta_test)
        ridge = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)
        ridge.fit(meta_val_s, y_val)
        val_pred = ridge.predict(meta_val_s)
        test_pred = ridge.predict(meta_test_s)
        return ridge, val_pred, test_pred

    _, y1_val_pred, y1_test_pred = train_meta_and_predict(meta_val_y1, y1_val, meta_test_y1)
    _, y2_val_pred, y2_test_pred = train_meta_and_predict(meta_val_y2, y2_val, meta_test_y2)

    # Validation metrics
    try:
        print("\nValidation metrics (Y1): MAE RMSE R2")
        print(mean_absolute_error(y1_val, y1_val_pred),
              np.sqrt(mean_squared_error(y1_val, y1_val_pred)),
              r2_score(y1_val, y1_val_pred))

        print("\nValidation metrics (Y2): MAE RMSE R2")
        print(mean_absolute_error(y2_val, y2_val_pred),
              np.sqrt(mean_squared_error(y2_val, y2_val_pred)),
              r2_score(y2_val, y2_val_pred))
    except Exception as e:
        print("Could not compute validation metrics:", e)

    # Write predictions.csv (id, Y1, Y2)
    out = pd.DataFrame({"id": test["id"].values, "Y1": y1_test_pred, "Y2": y2_test_pred})
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved predictions to {OUTPUT_PATH}")

    # Sample comparison (first 30 rows from training)
    sample_n = 30
    sample_X = X_sel.head(sample_n)

    meta_sample_y1, _, _ = get_base_preds(models_y1, sample_X, X_test_sel.iloc[:sample_n])
    meta_sample_y2, _, _ = get_base_preds(models_y2, sample_X, X_test_sel.iloc[:sample_n])

    if meta_sample_y1.shape[1] > 0:
        ss = StandardScaler()
        mv_s = ss.fit_transform(meta_val_y1)
        ridge1 = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)
        ridge1.fit(mv_s, y1_val)
        sample_pred_y1 = ridge1.predict(ss.transform(meta_sample_y1))
    else:
        sample_pred_y1 = np.zeros(sample_n)

    if meta_sample_y2.shape[1] > 0:
        ss2 = StandardScaler()
        mv2_s = ss2.fit_transform(meta_val_y2)
        ridge2 = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)
        ridge2.fit(mv2_s, y2_val)
        sample_pred_y2 = ridge2.predict(ss2.transform(meta_sample_y2))
    else:
        sample_pred_y2 = np.zeros(sample_n)

    sample_out = pd.DataFrame({
        "id": list(range(1, sample_n + 1)),
        "time": list(range(1, sample_n + 1)),
        "Y1_real": y1[:sample_n],
        "Y1_pred": sample_pred_y1,
        "Y2_real": y2[:sample_n],
        "Y2_pred": sample_pred_y2
    })
    pd.set_option("display.float_format", "{:.6f}".format)
    print("\n=== Sample Comparison (first 30 rows) ===")
    print(sample_out)
    sample_out.to_csv(SAMPLE_OUTPUT_PATH, index=False)
    print(f"Saved sample comparison to {SAMPLE_OUTPUT_PATH}")

    total_min = (time.time() - t0) / 60.0
    print(f"\nTotal elapsed time: {total_min:.2f} minutes")
    if total_min > TIME_LIMIT_MIN:
        print("Warning: elapsed time exceeded target; consider reducing TOP_K_FEATURES or model sizes.")

if __name__ == "__main__":
    main()
