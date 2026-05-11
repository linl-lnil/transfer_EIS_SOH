import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf
import shap

# 设置随机种子以便结果可复现
np.random.seed(42)
tf.random.set_seed(42)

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
encoder = OneHotEncoder(sparse_output=False, drop='first')
categorical_data = encoder.fit_transform(df[categorical_features])
categorical_df = pd.DataFrame(
    categorical_data,
    columns=[f"{col}_{i}" for col in categorical_features for i in range(categorical_data.shape[1])]
)

# 合并数值特征和编码后的分类特征
numerical_features = [col for col in df.columns if col not in categorical_features + [target]]
X_numerical = df[numerical_features].values
X_combined = np.hstack((X_numerical, categorical_data))

# 获取目标变量
y = df[target].values

# Step 4: 标准化特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)

# Step 5: 划分数据集（在重塑为3D前先划分）
X_train_2d, X_test_2d, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Step 6: 为LSTM重塑数据 (LSTM需要3D输入: [samples, time steps, features])
X_train = X_train_2d.reshape(X_train_2d.shape[0], 1, X_train_2d.shape[1])
X_test = X_test_2d.reshape(X_test_2d.shape[0], 1, X_test_2d.shape[1])

# 打印形状以便调试
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# B: 构建LSTM模型
# Step 7: 创建LSTM模型
model = Sequential([
    LSTM(64, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)  # 输出层，无激活函数用于回归
])

# 编译模型
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
print(model.summary())

# Step 8: 训练模型
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# C: 评价及可视化
# Step 9: 评估模型
preds = model.predict(X_test).flatten()
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\SOH_LSTMResults"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Step 10: 绘制训练过程中的损失曲线
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss', fontsize=12, fontname="Arial")
plt.ylabel('Loss', fontsize=10, fontname="Arial")
plt.xlabel('Epoch', fontsize=10, fontname="Arial")
plt.legend()
plt.grid(True)
loss_plot_path = os.path.join(save_dir, "521_V_35C01_loss_history.png")
plt.tight_layout()
plt.savefig(loss_plot_path, dpi=600, bbox_inches='tight')
print(f"Loss history plot saved to: {loss_plot_path}")
plt.clf()

# Step 11: 特征重要性分析 (使用SHAP解释LSTM模型)
# 由于LSTM的复杂性，我们使用一种简化的方法来获取特征重要性

# 选择一个较小的测试样本子集用于SHAP分析
sample_size = min(100, X_test_2d.shape[0])  # 确保不超过可用样本数量
test_sample_2d = X_test_2d[:sample_size]
test_sample_3d = X_test[:sample_size]

# 为SHAP创建一个包装函数
def f(x):
    # 确保x是2D的，然后转换为模型需要的3D格式
    x_3d = x.reshape(x.shape[0], 1, x.shape[1])
    return model.predict(x_3d)

# 创建背景数据集 - 使用2D版本的训练数据
background_size = min(100, X_train_2d.shape[0])
background = X_train_2d[:background_size]

print(f"Background shape: {background.shape}")
print(f"Test sample 2D shape: {test_sample_2d.shape}")

# 计算SHAP值
explainer = shap.KernelExplainer(f, background)
shap_values = explainer.shap_values(test_sample_2d)

# 创建特征名称列表
feature_names = numerical_features + [f"{col}_{i}" for col in categorical_features for i in range(categorical_data.shape[1])]

# 绘制SHAP摘要图
plt.figure(figsize=(10, 12))
shap.summary_plot(shap_values, test_sample_2d, feature_names=feature_names, show=False)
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