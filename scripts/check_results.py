import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd

X_train = pd.read_csv('data/processed/X_train.csv')
X_test  = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
y_test  = pd.read_csv('data/processed/y_test.csv').squeeze()

print(f'Train: {X_train.shape}, Test: {X_test.shape}')

from src.model import train_naive_baseline, train_ridge_baseline, train_xgboost, shap_feature_importance
from src.evaluate import regression_metrics

naive = train_naive_baseline(X_train, y_train)
naive_m = regression_metrics(y_test, naive.predict(X_test))

ridge = train_ridge_baseline(X_train, y_train)
ridge_m = regression_metrics(y_test, ridge.predict(X_test))

val_cut = int(len(X_train) * 0.9)
xgb = train_xgboost(
    X_train.iloc[:val_cut], y_train.iloc[:val_cut],
    X_train.iloc[val_cut:], y_train.iloc[val_cut:]
)
xgb_pred = xgb.predict(X_test)
xgb_m = regression_metrics(y_test, xgb_pred)

print()
print('=== Model Comparison ===')
for name, m in [('Naive', naive_m), ('Ridge', ridge_m), ('XGBoost', xgb_m)]:
    print(f'{name:<10}  RMSE={m["rmse"]:.4f}  MAE={m["mae"]:.4f}  R2={m["r2"]:.4f}')

print()
imp = shap_feature_importance(xgb, X_test)
print('=== Top 15 Features by SHAP ===')
print(imp.head(15).to_string(index=False))

mc = imp[imp['feature'] == 'metacritic']
if not mc.empty:
    rank = mc.index[0] + 1
    print(f'\nMetacritic rank: #{rank} of {len(imp)}  (mean |SHAP| = {mc["mean_abs_shap"].iloc[0]:.4f})')
else:
    print('\nMetacritic not found in feature list.')

print()
print('=== Worst mispredictions (test set) ===')
df_orig = pd.read_csv('data/processed/games_enriched.csv')
df_test = df_orig[df_orig['Year'] > 2015].reset_index(drop=True)
residuals = y_test.values - xgb_pred
df_test['residual'] = residuals
print('Sleeper hits (underestimated):')
print(df_test.nlargest(5, 'residual')[['Name', 'Platform', 'Year', 'Global_Sales', 'residual']].to_string(index=False))
print()
print('Flops (overestimated):')
print(df_test.nsmallest(5, 'residual')[['Name', 'Platform', 'Year', 'Global_Sales', 'residual']].to_string(index=False))
