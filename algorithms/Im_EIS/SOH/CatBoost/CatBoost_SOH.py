import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import shap
import seaborn as sns
import os
import networkx as nx
import numpy as np

# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 2\allEIS\Cell2_EIS_DRT_correlation.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# Step 2: Handle Missing Values
print("Missing values:")
print(df.isnull().sum())

# Step 3: Prepare Features and Target
categorical_features = ['Filename']  # Specify categorical features
target = 'SOH'  # Target variable

for col in categorical_features:
    df[col] = df[col].astype(str)  # Ensure categorical columns are string type

X = df.drop(target, axis=1)
y = df[target]

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# B: 从catboost库中导入CatBoostRegressor和Pool类
# Step 5: Create Pool for CatBoost
train_pool = Pool(X_train, y_train, cat_features=categorical_features)
test_pool = Pool(X_test, y_test, cat_features=categorical_features)

# Step 6: Train CatBoost Model
model = CatBoostRegressor(
    iterations=500,  #迭代次数
    learning_rate=0.1,  #学习率
    depth=6,  #模型深度
    cat_features=categorical_features,  #
    loss_function='RMSE',  #评估指标为均方根误差
    verbose=50  #没50次迭代输出一次训练信息
)

model.fit(train_pool, eval_set=test_pool, early_stopping_rounds=50)  #拟合模型

# C: 评价及可视化
# Step 7: Evaluate Model
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds) ** 0.5  # 计算均方根误差，表示模型的预测误差，值越小越好
r2 = r2_score(y_test, preds)  # 计算决定系数R^2，表示模型对数据的拟合程度，越接近1表示模型越能有效预测目标变量
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# Step 8: Feature Importance Visualization
feature_importances = model.get_feature_importance()
plt.figure(figsize=(10, 6))
plt.bar(X_train.columns, feature_importances)
plt.xticks(rotation=90)
plt.title('Feature Importances', fontsize=12, fontname="Arial")
# plt.show()

# Save the feature importance plot
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 2\allEIS\EIS_frequency\SOH_CatBoostShap"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
feature_importance_path = os.path.join(save_dir, "Cell2_FI.png")
plt.tight_layout()
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Feature importance plot saved to: {feature_importance_path}")
plt.clf()

# Step 9: SHAP Values for Explainability
# Generate SHAP values for the test set
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)
# 绘图
# 1.shap图
# 1.1 summary plot
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
shap_summary_plot_path = os.path.join(save_dir, "Cell2_shap.png")
plt.savefig(shap_summary_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP summary plot saved to: {shap_summary_plot_path}")
plt.clf()
# 1.2 waterfall plot
plt.figure()
shap.plots.waterfall(shap_values[0],show=False)  # 使用SHAP值绘制第i个样本的瀑布图
plt.tight_layout()
shap_waterfall_plot_path = os.path.join(save_dir, "Cell2_shap_waterfall.png")
plt.savefig(shap_waterfall_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP waterfall plot saved to: {shap_waterfall_plot_path}")
plt.clf()
# # 1.3 force plot
# feature_importance = np.abs(shap_values.values).mean(axis=0)
# feature_importance = pd.Series(feature_importance, index=X_test.columns)  # 计算每个特征的平均绝对SHAP值作为特征重要性
# shap_df = pd.DataFrame(shap_values.values, columns=X_test.columns)
# correlation_matrix = shap_df.corr().abs()  # 计算特征之间的相关性
# correlation_threshold = 0.2  # 设置相关性阈值，低于此阈值的边将被移除
# G = nx.Graph()  # 创建图
# # 添加节点，节点大小根据特征重要性
# for feature, importance in feature_importance.items():
#     G.add_node(feature, size=importance)
# # 添加边，边权重为特征之间的相关性
# for feature1 in correlation_matrix.columns:
#     for feature2 in correlation_matrix.columns:
#         if feature1 != feature2:
#             corr_value = correlation_matrix.loc[feature1, feature2]
#             if corr_value >= correlation_threshold:
#                 G.add_edge(feature1, feature2, weight=corr_value)
# # 定义节点大小和颜色
# node_sizes = [G.nodes[feature]['size'] * 1000 for feature in G.nodes()]
# node_colors = [G.nodes[feature]['size'] for feature in G.nodes()]
# edges = G.edges()
# weights = [G[u][v]['weight'] for u, v in edges]
# edge_widths = [weight * 5 for weight in weights]  # 放大边宽以更明显
# pos = nx.spring_layout(G, k=0.5, seed=42)  # k值调整节点之间的距离
# plt.figure(figsize=(12, 12))
# nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, cmap='viridis', alpha=0.7)
# nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5)
# nx.draw_networkx_labels(G, pos, font_size=10)
# plt.title("Feature Interaction Force-Directed Graph based on SHAP Values", fontsize=16)
# plt.axis('off')
# force_directed_plot_path = os.path.join(save_dir, "Cell10_shap_force_directed.png")  # 保存力导向图
# plt.tight_layout()
# plt.savefig(force_directed_plot_path, dpi=600, bbox_inches='tight')
# print(f"SHAP force-directed graph saved to: {force_directed_plot_path}")
# plt.clf()
# 2.SOH预测效果
sns.set(style="whitegrid")
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds, color='#3361E1', alpha=0.6, edgecolor=None, label='Observed vs Predicted')
sns.regplot(x=y_test, y=preds, scatter=False, color='#D12B41', label='regression line')  # 绘制回归线
max_val = max(max(y_test), max(preds))
min_val = min(min(y_test), min(preds))  # 绘制 y=x 参考线
plt.plot([min_val, max_val], [min_val, max_val], color='#047E59', linestyle='--', label='ideal reference line (y=x)')
plt.title('Observed vs Predicted SOH Values', fontsize=12, fontname="Arial")
plt.xlabel('Observed SOH values', fontsize=10, fontname="Arial")
plt.ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
plt.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nR²: {r2:.4f}', transform=plt.gca().transAxes,
         verticalalignment='top', fontsize=10, fontname="Arial", bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))  # 添加评价指标
plt.legend()
plt.tight_layout()
# plt.show()
observed_vs_predicted_path = os.path.join(save_dir, "Cell2_observed_vs_predicted_soh.png")
plt.savefig(observed_vs_predicted_path, dpi=600, bbox_inches='tight')