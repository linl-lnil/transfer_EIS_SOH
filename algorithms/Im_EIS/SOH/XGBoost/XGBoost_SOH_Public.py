import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\521_EIS_state_V_35C01_EIS_DRT_correlation_1.xlsx'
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

# B: 使用XGBoost模型
# Step 5: 创建DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Step 6: 设置XGBoost参数
params = {
    'objective': 'reg:squarederror',  # 回归任务，损失函数为平方误差
    'eval_metric': 'rmse',            # 评估指标为RMSE（均方根误差）
    'learning_rate': 0.1,             # 学习率（步长）
    'max_depth': 6,                   # 单棵树的最大深度
    'subsample': 0.8,                 # 每棵树随机采样的样本比例
    'colsample_bytree': 0.8,          # 每棵树随机采样的特征比例
    'alpha': 0,                       # L1正则化系数（默认0）
    'lambda': 1                       # L2正则化系数（默认1）
}

# Step 7: 训练XGBoost模型
num_rounds = 500
watchlist = [(dtrain, 'train'), (dtest, 'test')]
model = xgb.train(
    params,
    dtrain,
    num_rounds,
    evals=watchlist,
    early_stopping_rounds=50,
    verbose_eval=50
)

# C: 评价及可视化
# Step 8: 评估模型
preds = model.predict(dtest)
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# Step 9: 特征重要性可视化
feature_importances = model.get_score(importance_type='weight')
sorted_idx = np.argsort(list(feature_importances.values()))[::-1]
sorted_features = [list(feature_importances.keys())[i] for i in sorted_idx]
sorted_importance = [list(feature_importances.values())[i] for i in sorted_idx]

plt.figure(figsize=(10, 6))
plt.bar(sorted_features, sorted_importance)
plt.xticks(rotation=90)
plt.title('Feature Importances', fontsize=12, fontname="Arial")

# 保存特征重要性图
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\SOH_XGBoostShap\1"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
feature_importance_path = os.path.join(save_dir, "521_V_35C01_FI.png")
plt.tight_layout()
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Feature importance plot saved to: {feature_importance_path}")
plt.clf()

# Step 10: SHAP值分析（使用TreeSHAP专有算法）
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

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
shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_values[0],
                                      feature_names=X_test.columns, show=False)
plt.tight_layout()
shap_waterfall_plot_path = os.path.join(save_dir, "521_V_35C01_shap_waterfall.png")
plt.savefig(shap_waterfall_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP waterfall plot saved to: {shap_waterfall_plot_path}")
plt.clf()

# ============== 新增：局部相关性分析（滑动窗口） ==============
# 选择需要分析的特征（示例选择第一个重要特征）
target_feature = sorted_features[0]  # 使用特征重要性排名第一的特征
window_size = 50  # 滑动窗口大小

# 计算滑动窗口相关性
rolling_corr = X_test[target_feature].rolling(window_size).corr(y_test)

# 绘制局部相关性变化曲线
plt.figure(figsize=(10, 6))
rolling_corr.plot(color='#3361E1', linewidth=2)
plt.axhline(y=0, color='#D12B41', linestyle='--', alpha=0.5)
plt.title(f'Rolling Correlation ({window_size}-window): {target_feature} vs SOH',
          fontsize=12, fontname="Arial")
plt.xlabel('Sample Index', fontsize=10, fontname="Arial")
plt.ylabel('Correlation Coefficient', fontsize=10, fontname="Arial")
plt.grid(True, alpha=0.3)

# 保存局部相关性图
rolling_corr_path = os.path.join(save_dir, f"521_V_35C01_rolling_corr_{target_feature}.png")
plt.tight_layout()
plt.savefig(rolling_corr_path, dpi=600, bbox_inches='tight')
print(f"Rolling correlation plot saved to: {rolling_corr_path}")
plt.clf()

# ============== 新增：SHAP依赖图（展示非线性关系） ==============
plt.figure()
shap.dependence_plot(target_feature, shap_values, X_test, show=False)
plt.tight_layout()
shap_dependence_path = os.path.join(save_dir, f"521_V_35C01_shap_dependence_{target_feature}.png")
plt.savefig(shap_dependence_path, dpi=600, bbox_inches='tight')
print(f"SHAP dependence plot saved to: {shap_dependence_path}")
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