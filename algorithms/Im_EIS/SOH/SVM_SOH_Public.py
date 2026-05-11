import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import shap

# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\521_EIS_state_V_35C01_EIS_DRT_correlation_re.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# Step 2: Handle Missing Values
print("Missing values:")
print(df.isnull().sum())

# Step 3: Prepare Features and Target
categorical_features = ['RPT']  # 指定分类特征
target = 'SOH'  # 目标变量

# 为分类特征创建独热编码
df_encoded = pd.get_dummies(df, columns=categorical_features)

X = df_encoded.drop(target, axis=1)
y = df_encoded[target]

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# B: 使用SVM模型
# Step 5: 创建SVM模型管道，包含数据标准化
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svr', SVR(kernel='rbf'))
])

# Step 6: 设置SVM参数网格搜索
param_grid = {
    'svr__C': [0.1, 1, 10, 100],
    'svr__gamma': ['scale', 'auto', 0.1, 0.01],
    'svr__epsilon': [0.1, 0.01, 0.001]
}

# Step 7: 使用网格搜索寻找最佳参数
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    verbose=1,
    n_jobs=-1
)

print("开始SVM模型的网格搜索...")
grid_search.fit(X_train, y_train)
print(f"最佳参数: {grid_search.best_params_}")

# 使用最佳参数训练模型
model = grid_search.best_estimator_

# C: 评价及可视化
# Step 8: 评估模型
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\SOH_SVMResults"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Step 9: 特征重要性估计 (使用置换重要性)
# 对于SVM，我们无法直接获取特征重要性，可以使用排列重要性作为替代
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
sorted_idx = result.importances_mean.argsort()[::-1]

plt.figure(figsize=(10, 6))
plt.barh([X.columns[i] for i in sorted_idx], result.importances_mean[sorted_idx])
plt.title('Feature Importances (Permutation)', fontsize=12, fontname="Arial")
feature_importance_path = os.path.join(save_dir, "521_V_35C01_FI.png")
plt.tight_layout()
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Feature importance plot saved to: {feature_importance_path}")
plt.clf()

# Step 10: SHAP值分析 (针对SVM模型)
explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 50))
shap_values = explainer.shap_values(X_test.iloc[:100])  # 限制样本数量提高计算效率

# 绘制SHAP摘要图
plt.figure()
shap.summary_plot(shap_values, X_test.iloc[:100], show=False)
plt.tight_layout()
shap_summary_plot_path = os.path.join(save_dir, "521_V_35C01_shap.png")
plt.savefig(shap_summary_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP summary plot saved to: {shap_summary_plot_path}")
plt.clf()

# 绘制SOH预测效果图
sns.set(style="whitegrid")
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds, color='#3361E1', alpha=0.6, edgecolor=None, label='Observed vs Predicted')
sns.regplot(x=y_test, y=preds, scatter=False, color='#D12B41', label='regression line')
max_val = max(max(y_test), max(preds))
min_val = min(min(y_test), min(preds))
plt.plot([min_val, max_val], [min_val, max_val], color='#047E59', linestyle='--', label='ideal reference line (y=x)')
plt.title('Observed vs Predicted SOH Values', fontsize=12, fontname="Arial")
plt.xlabel('Observed SOH values', fontsize=10, fontname="Arial")
plt.ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
plt.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nR²: {r2:.4f}', transform=plt.gca().transAxes,
         verticalalignment='top', fontsize=10, fontname="Arial", bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
plt.legend()
plt.tight_layout()
observed_vs_predicted_path = os.path.join(save_dir, "521_V_35C01_observed_vs_predicted_soh.png")
plt.savefig(observed_vs_predicted_path, dpi=600, bbox_inches='tight')
print(f"Observed vs Predicted plot saved to: {observed_vs_predicted_path}")