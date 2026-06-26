# 03_model_training.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

# 1. Load your preprocessed data
data = pd.read_csv('./data/processed_data.csv')
X = data.drop('target', axis=1)
y = data['target']

# 2. Define Base Learners
estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss')),
    ('lgbm', LGBMClassifier())
]

# 3. Define Meta-Learner (Logistic Regression) [cite: 52]
stacking_model = StackingClassifier(
    estimators=estimators, 
    final_estimator=LogisticRegression()
)

# 4. Train Model
stacking_model.fit(X, y)
print("Model training completed successfully.")