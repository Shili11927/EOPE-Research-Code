# 02_feature_selection.py
import pandas as pd
from sklearn.linear_model import LassoCV
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier

# 1. 加载数据
data = pd.read_csv('./data/your_data.csv') # 请确保路径正确
X = data.drop('target', axis=1)
y = data['target']

# 2. LASSO 特征筛选
lasso = LassoCV(cv=5).fit(X, y)
# 这里仅为示例逻辑，根据您的实际研究结果提取重要系数的特征

# 3. Boruta 特征筛选
rf = RandomForestClassifier(n_jobs=-1, class_weight='balanced', max_depth=5)
feat_selector = BorutaPy(rf, n_estimators='auto', verbose=2, random_state=42)
feat_selector.fit(X.values, y.values)

# 4. 输出筛选结果
print("Selected features:", X.columns[feat_selector.support_].tolist())