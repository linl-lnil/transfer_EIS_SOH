import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb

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

for col in categorical_features:
    df[col] = df[col].astype('category')  # 确保分类列为category类型

X = df.drop(target, axis=1)
y = df[target]

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# B: 使用LightGBM模型
# Step 5: Create LightGBM Dataset
categorical_indices = [X_train.columns.get_loc(feat) for feat in categorical_features]
train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_indices)
test_data = lgb.Dataset(X_test, label=y_test, categorical_feature=categorical_indices, reference=train_data)

# Step 6: 设置LightGBM参数
params = {
    'boosting_type': 'gbdt',
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.1,
    'num_leaves': 31,
    'max_depth': 6,
    'verbose': 1
}

# Step 7: 训练LightGBM模型
# 修复bug：使用callbacks参数而不是early_stopping_rounds
callbacks = [
    lgb.early_stopping(stopping_rounds=50, verbose=True),
    lgb.log_evaluation(period=50)
]

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[test_data],
    callbacks=callbacks
)

# C: 评价及可视化
# Step 8: 评估模型
preds = model.predict(X_test, num_iteration=model.best_iteration)
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# Step 9: 特征重要性可视化
feature_importances = model.feature_importance()
plt.figure(figsize=(10, 6))
plt.bar(X_train.columns, feature_importances)
plt.xticks(rotation=90)
plt.title('Feature Importances', fontsize=12, fontname="Arial")

# 保存特征重要性图
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\SOH_LightGBMShap"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
feature_importance_path = os.path.join(save_dir, "521_V_35C01_FI.png")
plt.tight_layout()
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Feature importance plot saved to: {feature_importance_path}")
plt.clf()

# Step 10: SHAP值分析
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# 绘制SHAP摘要图
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
shap_summary_plot_path = os.path.join(save_dir, "521_V_35C01_shap.png")
plt.savefig(shap_summary_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP summary plot saved to: {shap_summary_plot_path}")
plt.clf()

# 绘制SHAP瀑布图
plt.figure()
shap.plots.waterfall(shap_values[0], show=False)
plt.tight_layout()
shap_waterfall_plot_path = os.path.join(save_dir, "521_V_35C01_shap_waterfall.png")
plt.savefig(shap_waterfall_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP waterfall plot saved to: {shap_waterfall_plot_path}")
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