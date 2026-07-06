import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('train.csv')

print("شکل داده:", df.shape)
print("نمونه داده:")
print(df.head())

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.histplot(df['SalePrice'], kde=True, bins=50)
plt.title('SalePrice Distribution')

plt.subplot(1,2,2)
sns.histplot(np.log1p(df['SalePrice']), kde=True, bins=50)
plt.title('Log(SalePrice) Distribution')
plt.show()

numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
top_corr = corr['SalePrice'].abs().sort_values(ascending=False).head(15)
plt.figure(figsize=(10,8))
sns.heatmap(df[top_corr.index].corr(), annot=True, cmap='coolwarm')
plt.title('Top correlated features with SalePrice')
plt.show()

important_feats = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'YearBuilt']
for feat in important_feats:
    plt.figure(figsize=(6,4))
    sns.scatterplot(data=df, x=feat, y='SalePrice')
    plt.title(f'{feat} vs SalePrice')
    plt.show()

df = df.drop('Id', axis=1)

y = np.log1p(df['SalePrice'])
X = df.drop('SalePrice', axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def add_features(df):
    df = df.copy()
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath'] +
                       df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])
    df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch'] +
                          df['3SsnPorch'] + df['ScreenPorch'])
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['RemodelAge'] = df['YrSold'] - df['YearRemodAdd']
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['Qual_SF'] = df['OverallQual'] * df['TotalSF']
    return df

X_train = add_features(X_train)
X_test = add_features(X_test)

numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()

ordinal_cols = [
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
    'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond',
    'PoolQC', 'Fence', 'LotShape', 'LandSlope', 'BsmtExposure',
    'BsmtFinType1', 'BsmtFinType2', 'Functional', 'GarageFinish',
    'PavedDrive', 'Street', 'Alley', 'CentralAir', 'Utilities', 'LandContour'
]
ordinal_cols = [col for col in ordinal_cols if col in categorical_features]
nominal_cols = [col for col in categorical_features if col not in ordinal_cols]

quality_order = ['Po', 'Fa', 'TA', 'Gd', 'Ex']
yn_order = ['N', 'Y']
bsmt_fin_type_order = ['Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ']
functional_order = ['Sal', 'Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ']
garage_finish_order = ['Unf', 'RFn', 'Fin']
paved_drive_order = ['N', 'P', 'Y']
lot_shape_order = ['IR3', 'IR2', 'IR1', 'Reg']
land_slope_order = ['Sev', 'Mod', 'Gtl']
bsmt_exposure_order = ['No', 'Mn', 'Av', 'Gd']
fence_order = ['No', 'MnW', 'GdWo', 'MnPrv', 'GdPrv']
alley_order = ['No', 'Grvl', 'Pave']

ordinal_categories = {}
for col in ordinal_cols:
    if col in ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
               'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']:
        ordinal_categories[col] = quality_order
    elif col in ['BsmtFinType1', 'BsmtFinType2']:
        ordinal_categories[col] = bsmt_fin_type_order
    elif col == 'Functional':
        ordinal_categories[col] = functional_order
    elif col == 'GarageFinish':
        ordinal_categories[col] = garage_finish_order
    elif col == 'PavedDrive':
        ordinal_categories[col] = paved_drive_order
    elif col == 'LotShape':
        ordinal_categories[col] = lot_shape_order
    elif col == 'LandSlope':
        ordinal_categories[col] = land_slope_order
    elif col == 'BsmtExposure':
        ordinal_categories[col] = bsmt_exposure_order
    elif col == 'Fence':
        ordinal_categories[col] = fence_order
    elif col == 'Alley':
        ordinal_categories[col] = alley_order
    elif col == 'CentralAir':
        ordinal_categories[col] = ['N', 'Y']
    elif col == 'Street':
        ordinal_categories[col] = ['Grvl', 'Pave']
    elif col == 'Utilities':
        ordinal_categories[col] = ['ELO', 'NoSeWa', 'NoSewr', 'AllPub']
    elif col == 'LandContour':
        ordinal_categories[col] = ['Low', 'HLS', 'Bnk', 'Lvl']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

ord_encoder = OrdinalEncoder(
    categories=[ordinal_categories[col] for col in ordinal_cols],
    handle_unknown='use_encoded_value', unknown_value=-1
)
ordinal_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
    ('ordinal', ord_encoder)
])

nominal_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
    ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('ord', ordinal_transformer, ordinal_cols),
        ('nom', nominal_transformer, nominal_cols)
    ])

def evaluate_model(model, model_name):
    pipe = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', model)])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5,
                                scoring='neg_root_mean_squared_error')
    rmse_cv = -cv_scores.mean()
    pipe.fit(X_train, y_train)
    y_pred_log = pipe.predict(X_test)
    rmse_test_log = np.sqrt(mean_squared_error(y_test, y_pred_log))
    y_pred_dollar = np.expm1(y_pred_log)
    y_test_dollar = np.expm1(y_test)
    rmse_test_dollar = np.sqrt(mean_squared_error(y_test_dollar, y_pred_dollar))
    print(f"{model_name}: CV RMSE (log) = {rmse_cv:.4f}, "
          f"Test RMSE (log) = {rmse_test_log:.4f}, Test RMSE ($) = {rmse_test_dollar:,.0f}")
    return pipe, rmse_test_dollar

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.001, max_iter=10000, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42)
}

results = {}
for name, model in models.items():
    pipe, rmse = evaluate_model(model, name)
    results[name] = rmse

best_model_name = min(results, key=results.get)
print(f"\nبهترین مدل از نظر RMSE تست: {best_model_name} با RMSE = ${results[best_model_name]:,.0f}")

print("\n--- تنظیم ابرپارامترهای XGBoost ---")
param_grid = {
    'regressor__n_estimators': [500, 800],
    'regressor__max_depth': [3, 4],
    'regressor__learning_rate': [0.03, 0.05],
    'regressor__subsample': [0.8, 1.0],
    'regressor__colsample_bytree': [0.8, 1.0]
}
pipe_xgb = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', XGBRegressor(random_state=42))])
grid = GridSearchCV(pipe_xgb, param_grid, cv=5,
                    scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
print("بهترین پارامترها:", grid.best_params_)
best_xgb = grid.best_estimator_
y_pred_log = best_xgb.predict(X_test)
rmse_log = np.sqrt(mean_squared_error(y_test, y_pred_log))
y_pred_dollar = np.expm1(y_pred_log)
y_test_dollar = np.expm1(y_test)
rmse_dollar = np.sqrt(mean_squared_error(y_test_dollar, y_pred_dollar))
print(f"XGBoost تنظیم شده: Test RMSE (log) = {rmse_log:.4f}, Test RMSE ($) = {rmse_dollar:,.0f}")

prep = best_xgb.named_steps['preprocessor']
num_names = numeric_features
ord_names = ordinal_cols
onehot_encoder = prep.named_transformers_['nom'].named_steps['onehot']
nom_names = list(onehot_encoder.get_feature_names_out(nominal_cols))
all_features = num_names + ord_names + nom_names

importances = best_xgb.named_steps['regressor'].feature_importances_
feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False).head(20)

plt.figure(figsize=(10,8))
feat_imp.plot(kind='barh')
plt.title('Top 20 Feature Importance (XGBoost Tuned)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()