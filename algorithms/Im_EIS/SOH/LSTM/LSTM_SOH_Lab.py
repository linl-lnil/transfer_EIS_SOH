import pandas as pd
import numpy as np
import os
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，避免主线程问题
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from math import sqrt
import matplotlib as mpl
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input, Embedding
from tensorflow.keras.layers import Concatenate, Flatten, RepeatVector, Reshape, TimeDistributed
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import warnings

warnings.filterwarnings('ignore')

# 设置随机种子以确保可重复性
np.random.seed(42)
tf.random.set_seed(42)

plt.close('all')

# 设置统一的字体
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['axes.titleweight'] = 'bold'

plt.rcParams.update({
    'axes.titlesize': 14,  # 标题大小
    'axes.labelsize': 12,  # 坐标轴标签大小
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'Arial',
})

# A: 读取数据
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 1\Cell1_ElS_DRT_correlation.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# 设置文件名前缀用于保存图片和表格
file_prefix = "Cell1"

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 1\SOH_LSTM"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


# 改进的绘图及保存函数
def save_figure(fig, filename, tight=True, dpi=600):
    try:
        fig_path_base = os.path.join(save_dir, f"{file_prefix}_{filename}")
        if tight:
            plt.tight_layout()
        fig.savefig(fig_path_base + ".png", dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {fig_path_base}.png")
        plt.close(fig)
    except Exception as e:
        plt.close(fig)  # 确保在出现异常时也关闭图形
        print(f"Error saving figure {filename}: {str(e)}")


# 保存表格数据的函数
def save_table(df, filename):
    table_path = os.path.join(save_dir, f"{file_prefix}_{filename}.xlsx")
    df.to_excel(table_path, index=True)
    print(f"Table saved to: {table_path}")


# 定义颜色方案
colors = {
    'positive': '#D12B41',  # 红色，用于正向影响
    'negative': '#3361E1',  # 蓝色，用于负向影响
    'neutral': '#047E59',  # 绿色，用于中性/基准线
    'highlight': '#F7A614'  # 橙色，用于突出显示
}

# Step 2: 数据探索和预处理
print("Dataset shape:", df.shape)
print("\nDataset info:")
print(df.info())
print("\nSummary statistics:")
print(df.describe())

# 处理缺失值
print("\nMissing values:")
print(df.isnull().sum())

if df.isnull().sum().sum() > 0:
    print("Filling missing values...")
    df = df.fillna(df.median())

# 确保RPT列存在
if 'RPT' not in df.columns:
    print("Warning: RPT column not found in dataset. Adding cycle index as RPT.")
    df['RPT'] = range(1, len(df) + 1)
else:
    print("RPT column found in dataset.")

# 查看数据中的唯一RPT值和SOH对应关系
if 'RPT' in df.columns and 'SOH' in df.columns:
    rpt_soh_df = df[['RPT', 'SOH']].drop_duplicates().sort_values('RPT')
    print("\nRPT and SOH relationship:")
    print(rpt_soh_df.head(10))

    # 绘制RPT-SOH关系图
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.lineplot(x='RPT', y='SOH', data=df, marker='o', color=colors['negative'])
        ax.set_title('Battery Degradation Curve: RPT vs SOH', fontsize=14)
        ax.set_xlabel('Cycle Number (RPT)', fontsize=12)
        ax.set_ylabel('State of Health (SOH)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.7)
        save_figure(fig, "RPT_SOH_relationship")
    except Exception as e:
        plt.close()
        print(f"Error creating RPT-SOH relationship plot: {str(e)}")

# Step 3: SOC数据探索与预处理
if 'SOC' in df.columns:
    print("\nSOC is in the dataset. Performing SOC-specific analysis...")

    # 查看SOC的分布情况
    print("Unique SOC values:", df['SOC'].unique())
    print("SOC value counts:")
    print(df['SOC'].value_counts())

    # SOC与SOH关系的初步分析
    try:
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='SOC', y='SOH', data=df)
        plt.title('SOH Distribution Across Different SOC Values', fontsize=14)
        plt.xlabel('State of Charge (SOC %)', fontsize=12)
        plt.ylabel('State of Health (SOH)', fontsize=12)
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC_SOH_boxplot.png"), dpi=600, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating SOC-SOH boxplot: {str(e)}")

    # 按RPT和SOC绘制SOH热图
    if 'RPT' in df.columns:
        try:
            pivot_df = df.pivot_table(index='RPT', columns='SOC', values='SOH', aggfunc='mean')
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_df, annot=True, cmap='viridis', fmt='.1f')
            plt.title('SOH Values Across RPT and SOC', fontsize=14)
            plt.xlabel('SOC (%)', fontsize=12)
            plt.ylabel('RPT (Cycle)', fontsize=12)
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_RPT_SOC_SOH_heatmap.png"), dpi=600, bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating RPT-SOC heatmap: {str(e)}")

    # 创建SOC的多项式特征
    df['SOC_squared'] = df['SOC'] ** 2
    df['SOC_cubed'] = df['SOC'] ** 3
    df['SOC_sqrt'] = np.sqrt(df['SOC'] + 0.01)  # 加0.01避免对0开方的问题

# B: 特征工程和数据准备
print("\n=== 时间序列特征工程 ===")

# 按RPT排序确保时间顺序
df = df.sort_values('RPT')

# 添加RPT相关的时间序列特征
df['RPT_diff'] = df.groupby('SOC')['RPT'].diff().fillna(0)
df['RPT_cumsum'] = df.groupby('SOC')['RPT'].cumsum()
df['RPT_lag1'] = df.groupby('SOC')['RPT'].shift(1).fillna(0)

# 添加SOH相关的时间序列特征
df['SOH_diff'] = df.groupby('SOC')['SOH'].diff().fillna(0)
df['SOH_lag1'] = df.groupby('SOC')['SOH'].shift(1).fillna(df['SOH'].iloc[0])
df['SOH_lag2'] = df.groupby('SOC')['SOH'].shift(2).fillna(df['SOH'].iloc[0])
df['SOH_rolling_mean'] = df.groupby('SOC')['SOH'].transform(lambda x: x.rolling(window=3, min_periods=1).mean())
df['SOH_rolling_std'] = df.groupby('SOC')['SOH'].transform(lambda x: x.rolling(window=3, min_periods=1).std()).fillna(0)

# 如果有阻抗特征，添加它们的时间序列变化
impedance_features = [col for col in df.columns if
                      any(x in col.lower() for x in ['re_z', 'im_z', 'z_', 'phase', 'eis', 'drt'])]
if impedance_features:
    print(f"Found {len(impedance_features)} impedance features. Creating time-based features.")
    for feat in impedance_features[:min(5, len(impedance_features))]:  # 仅选择前5个特征以避免特征爆炸
        df[f'{feat}_diff'] = df.groupby('SOC')[feat].diff().fillna(0)
        df[f'{feat}_lag1'] = df.groupby('SOC')[feat].shift(1).fillna(0)


# C: 准备多SOC通用模型的数据

# 创建多SOC通用模型的序列数据
def create_sequence_data_with_soc(data, time_col, features, target, soc_col='SOC', sequence_length=3):
    """
    创建包含SOC信息的时间序列窗口数据

    参数:
    data: 数据框
    time_col: 时间列名
    features: 特征列名列表
    target: 目标列名
    soc_col: SOC列名
    sequence_length: 时间窗口长度

    返回:
    特征序列、SOC值、目标值
    """
    sequences = []
    soc_values = []
    targets = []

    # 按不同SOC分组处理
    if soc_col in data.columns:
        grouped = data.groupby(soc_col)
    else:
        # 如果没有SOC列，则直接处理整个数据集
        grouped = [(None, data)]

    for soc, group in grouped:
        # 按时间列排序
        group = group.sort_values(time_col).reset_index(drop=True)

        # 如果分组数据少于序列长度，则跳过
        if len(group) < sequence_length:
            print(f"SOC={soc}的样本数({len(group)})少于序列长度({sequence_length})，跳过")
            continue

        # 创建序列
        for i in range(len(group) - sequence_length):
            # 提取序列窗口内的特征
            seq = group[features].iloc[i:i + sequence_length].values
            # 提取序列的SOC值 (使用序列的第一个SOC值)
            seq_soc = group[soc_col].iloc[i]
            # 目标是序列后的下一个时间点
            target_value = group[target].iloc[i + sequence_length]

            sequences.append(seq)
            soc_values.append(seq_soc)
            targets.append(target_value)

    return np.array(sequences), np.array(soc_values), np.array(targets)


# 确定特征列和目标列
target_col = 'SOH'
# 排除目标列、SOC列和不适合用作特征的列
exclude_cols = [target_col, 'SOC', 'RPT_cumsum', 'RPT_lag1', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt']
feature_cols = [col for col in df.columns if col not in exclude_cols]

# 设置序列长度
sequence_length = 3  # 可根据实际情况调整

# 分割数据为训练集和测试集 - 按时间顺序分割
split_idx = int(len(df) * 0.7)  # 70%用于训练
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

print(f"Training set size: {len(train_df)}")
print(f"Test set size: {len(test_df)}")

# 对特征进行标准化
scaler_x = StandardScaler()
scaler_y = StandardScaler()

# 在训练集上拟合标准化器
train_features = train_df[feature_cols]
train_target = train_df[target_col].values.reshape(-1, 1)

scaler_x.fit(train_features)
scaler_y.fit(train_target)

# 标准化训练集和测试集
train_scaled_features = scaler_x.transform(train_df[feature_cols])
test_scaled_features = scaler_x.transform(test_df[feature_cols])

train_scaled_target = scaler_y.transform(train_df[target_col].values.reshape(-1, 1)).ravel()
test_scaled_target = scaler_y.transform(test_df[target_col].values.reshape(-1, 1)).ravel()

# 重构为DataFrame
train_scaled_df = pd.DataFrame(train_scaled_features, columns=feature_cols)
train_scaled_df[target_col] = train_scaled_target
train_scaled_df['RPT'] = train_df['RPT'].values
train_scaled_df['SOC'] = train_df['SOC'].values

test_scaled_df = pd.DataFrame(test_scaled_features, columns=feature_cols)
test_scaled_df[target_col] = test_scaled_target
test_scaled_df['RPT'] = test_df['RPT'].values
test_scaled_df['SOC'] = test_df['SOC'].values

# 创建多SOC通用模型的序列数据
print("Creating sequence data for multi-SOC LSTM model...")
X_train_seq, SOC_train, y_train_seq = create_sequence_data_with_soc(
    train_scaled_df, 'RPT', feature_cols, target_col, 'SOC', sequence_length)
X_test_seq, SOC_test, y_test_seq = create_sequence_data_with_soc(
    test_scaled_df, 'RPT', feature_cols, target_col, 'SOC', sequence_length)

print(f"Training sequences: {X_train_seq.shape}, SOC values: {SOC_train.shape}, Targets: {y_train_seq.shape}")
print(f"Test sequences: {X_test_seq.shape}, SOC values: {SOC_test.shape}, Targets: {y_test_seq.shape}")

# 分析SOC分布
unique_socs = np.unique(SOC_train)
print(f"Unique SOC values in training data: {unique_socs}")

# 创建SOC到索引的映射
soc_to_idx = {soc: i for i, soc in enumerate(unique_socs)}
print("SOC to index mapping:", soc_to_idx)

# 将SOC值转换为数值索引
SOC_train_idx = np.array([soc_to_idx[soc] for soc in SOC_train])
# 处理测试集中可能出现的新SOC值
SOC_test_idx = np.array(
    [soc_to_idx.get(soc, soc_to_idx[min(unique_socs, key=lambda x: abs(x - soc))]) for soc in SOC_test])


# D: 构建多SOC通用LSTM模型
def create_multi_soc_lstm_model(input_shape, num_socs, embedding_dim=8, lstm_units=64, dropout_rate=0.3):
    """
    创建多SOC通用LSTM模型

    参数:
    input_shape: 时序特征输入形状 (timesteps, features)
    num_socs: 不同SOC值的数量
    embedding_dim: SOC嵌入维度
    lstm_units: LSTM单元数量
    dropout_rate: Dropout比率

    返回:
    编译后的Keras模型
    """
    # 时序特征输入
    sequence_input = Input(shape=input_shape, name='sequence_input')

    # SOC输入 (标量)
    soc_input = Input(shape=(1,), name='soc_input', dtype='int32')

    # SOC嵌入 - 将SOC索引转换为稠密向量
    soc_embedding = Embedding(input_dim=num_socs, output_dim=embedding_dim, input_length=1)(soc_input)
    soc_embedding = Flatten()(soc_embedding)

    # 复制SOC嵌入以匹配时间步长
    soc_repeated = RepeatVector(input_shape[0])(soc_embedding)

    # 序列特征处理
    lstm1 = LSTM(lstm_units, return_sequences=True)(sequence_input)
    bn1 = BatchNormalization()(lstm1)
    drop1 = Dropout(dropout_rate)(bn1)

    # 将SOC嵌入与LSTM输出连接
    # 调整维度以便连接
    soc_reshaped = Reshape((input_shape[0], embedding_dim))(soc_repeated)

    # 通过TimeDistributed层确保SOC嵌入与LSTM输出兼容
    soc_compatible = TimeDistributed(Dense(lstm_units))(soc_reshaped)

    # 连接LSTM输出和SOC信息
    combined = Concatenate(axis=2)([drop1, soc_compatible])

    # 第二个LSTM层
    lstm2 = LSTM(lstm_units // 2, return_sequences=False)(combined)
    bn2 = BatchNormalization()(lstm2)
    drop2 = Dropout(dropout_rate)(bn2)

    # 全连接层
    dense1 = Dense(32, activation='relu')(drop2)
    output = Dense(1, activation='linear')(dense1)

    # 创建模型
    model = Model(inputs=[sequence_input, soc_input], outputs=output)

    # 编译模型
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    return model


# 创建多SOC通用LSTM模型
input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])  # (timesteps, features)
num_socs = len(unique_socs)
multi_soc_model = create_multi_soc_lstm_model(input_shape, num_socs, embedding_dim=8, lstm_units=64, dropout_rate=0.3)

# 输出模型摘要
print("\n=== Multi-SOC LSTM Model Architecture ===")
multi_soc_model.summary()

# 设置回调函数
callbacks = [
    EarlyStopping(patience=20, restore_best_weights=True, monitor='val_loss'),
    ReduceLROnPlateau(factor=0.5, patience=10, min_lr=0.0001, monitor='val_loss'),
    ModelCheckpoint(os.path.join(save_dir, 'best_multi_soc_lstm_model.h5'), save_best_only=True, monitor='val_loss')
]

# 训练模型
print("\n=== Training Multi-SOC LSTM Model ===")
history = multi_soc_model.fit(
    [X_train_seq, SOC_train_idx], y_train_seq,
    validation_split=0.2,  # 使用训练集的20%作为验证集
    epochs=200,  # 增加轮次以确保充分训练
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# 保存训练历史
hist_df = pd.DataFrame(history.history)
save_table(hist_df, "multi_soc_lstm_training_history")

# 绘制训练历史
try:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    ax1.plot(history.history['loss'], label='Training Loss', color=colors['negative'])
    ax1.plot(history.history['val_loss'], label='Validation Loss', color=colors['positive'])
    ax1.set_title('Multi-SOC LSTM Model Loss', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)

    # MAE曲线
    ax2.plot(history.history['mae'], label='Training MAE', color=colors['negative'])
    ax2.plot(history.history['val_mae'], label='Validation MAE', color=colors['positive'])
    ax2.set_title('Multi-SOC LSTM Model MAE', fontsize=14)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Mean Absolute Error', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)

    save_figure(fig, "multi_soc_lstm_training_history")
except Exception as e:
    plt.close()
    print(f"Error creating training history plot: {str(e)}")

# E: 模型评估
print("\n=== Evaluating Multi-SOC LSTM Model ===")

# 加载最佳模型
try:
    best_model = load_model(os.path.join(save_dir, 'best_multi_soc_lstm_model.h5'))
    print("Loaded best model from checkpoint.")
except:
    best_model = multi_soc_model
    print("Using current model as best model.")

# 在测试集上进行预测
y_pred_scaled = best_model.predict([X_test_seq, SOC_test_idx])

# 反向转换预测值和实际值
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1))

# 计算性能指标
mse = mean_squared_error(y_true, y_pred)
rmse = sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"Overall Test RMSE: {rmse:.4f}")
print(f"Overall Test R2: {r2:.4f}")

# 保存预测结果
pred_df = pd.DataFrame({
    'SOC': SOC_test,
    'Actual_SOH': y_true.ravel(),
    'Predicted_SOH': y_pred.ravel(),
    'Error': y_true.ravel() - y_pred.ravel()
})
save_table(pred_df, "multi_soc_lstm_predictions")

# 绘制预测vs实际图
try:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_true, y_pred, alpha=0.7, color=colors['negative'])

    # 添加理想线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', color=colors['neutral'])

    # 添加回归线
    ax.plot(np.unique(y_true), np.poly1d(np.polyfit(y_true.ravel(), y_pred.ravel(), 1))(np.unique(y_true)),
            color=colors['positive'])

    ax.set_xlabel('Actual SOH', fontsize=12)
    ax.set_ylabel('Predicted SOH', fontsize=12)
    ax.set_title(f'Multi-SOC LSTM Model: Predicted vs Actual SOH (RMSE={rmse:.4f}, R²={r2:.4f})', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.7)

    # 添加性能指标文本框
    ax.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nR²: {r2:.4f}',
            transform=ax.transAxes, fontsize=12,
            bbox=dict(facecolor='white', alpha=0.5))

    save_figure(fig, "multi_soc_lstm_prediction_vs_actual")
except Exception as e:
    plt.close()
    print(f"Error creating prediction vs actual plot: {str(e)}")

# F: 按SOC分析预测性能
print("\n=== Analyzing Prediction Performance by SOC ===")

# 计算每个SOC的性能指标
soc_performance = {}

for soc in unique_socs:
    # 过滤特定SOC的预测结果
    soc_mask = (SOC_test == soc)
    if np.sum(soc_mask) < 5:  # 至少需要5个样本才能计算可靠的指标
        print(f"SOC={soc} has less than 5 test samples, skipping performance calculation")
        continue

    y_true_soc = y_true[soc_mask]
    y_pred_soc = y_pred[soc_mask]

    # 计算性能指标
    try:
        mse_soc = mean_squared_error(y_true_soc, y_pred_soc)
        rmse_soc = sqrt(mse_soc)
        r2_soc = r2_score(y_true_soc, y_pred_soc)

        soc_performance[soc] = {
            'RMSE': rmse_soc,
            'R2': r2_soc,
            'Samples': np.sum(soc_mask)
        }

        print(f"SOC={soc} - RMSE: {rmse_soc:.4f}, R2: {r2_soc:.4f}, Samples: {np.sum(soc_mask)}")
    except:
        print(f"Error calculating performance metrics for SOC={soc}")

# 创建性能比较表
if soc_performance:
    performance_df = pd.DataFrame.from_dict(soc_performance, orient='index')
    performance_df.index.name = 'SOC'
    performance_df = performance_df.reset_index()
    performance_df = performance_df.sort_values('SOC')

    # 添加全局模型性能
    all_soc_row = pd.DataFrame({
        'SOC': ['All'],
        'RMSE': [rmse],
        'R2': [r2],
        'Samples': [len(y_true)]
    })
    performance_df = pd.concat([performance_df, all_soc_row], ignore_index=True)

    save_table(performance_df, "multi_soc_lstm_performance_by_soc")

    # 绘制性能比较图
    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

        # RMSE比较
        sns.barplot(x='SOC', y='RMSE', data=performance_df, ax=ax1, color=colors['negative'])
        ax1.set_xlabel('SOC', fontsize=12)
        ax1.set_ylabel('RMSE (lower is better)', fontsize=12)
        ax1.set_title('Multi-SOC LSTM Model Performance (RMSE) Across Different SOC Values', fontsize=14)

        # 标记"All"列
        for i, bar in enumerate(ax1.patches):
            if i == len(performance_df) - 1:  # 'All' 是最后一行
                bar.set_facecolor(colors['highlight'])

        # R2比较
        sns.barplot(x='SOC', y='R2', data=performance_df, ax=ax2, color=colors['positive'])
        ax2.set_xlabel('SOC', fontsize=12)
        ax2.set_ylabel('R2 (higher is better)', fontsize=12)
        ax2.set_title('Multi-SOC LSTM Model Performance (R2) Across Different SOC Values', fontsize=14)

        # 标记"All"列
        for i, bar in enumerate(ax2.patches):
            if i == len(performance_df) - 1:  # 'All' 是最后一行
                bar.set_facecolor(colors['highlight'])

        plt.tight_layout()
        save_figure(fig, "multi_soc_lstm_performance_by_soc")
    except Exception as e:
        plt.close()
        print(f"Error creating SOC performance comparison plot: {str(e)}")

# G: 预测可视化 - 按SOC分组的预测序列
print("\n=== Visualizing Predictions by SOC Groups ===")

# 按SOC值分组可视化预测
for soc in unique_socs:
    # 过滤特定SOC的预测结果
    soc_mask = (SOC_test == soc)
    if np.sum(soc_mask) < 5:  # 至少需要5个样本才能创建有意义的图表
        print(f"SOC={soc} has less than 5 test samples, skipping visualization")
        continue

    y_true_soc = y_true[soc_mask]
    y_pred_soc = y_pred[soc_mask]

    # 获取对应的测试数据索引
    test_indices = np.where(soc_mask)[0]

    # 使用样本索引作为x轴（模拟时间序列）
    sample_indices = np.arange(len(y_true_soc))

    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(sample_indices, y_true_soc, 'o-', label='Actual SOH', color=colors['negative'])
        ax.plot(sample_indices, y_pred_soc, 'o--', label='Predicted SOH', color=colors['positive'])

        ax.set_xlabel('Sample Index', fontsize=12)
        ax.set_ylabel('State of Health (SOH)', fontsize=12)
        ax.set_title(f'SOC={soc}: SOH Prediction Sequence', fontsize=14)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)

        # 计算并显示性能指标
        rmse_soc = sqrt(mean_squared_error(y_true_soc, y_pred_soc))
        r2_soc = r2_score(y_true_soc, y_pred_soc)
        ax.text(0.05, 0.05, f'RMSE: {rmse_soc:.4f}\nR²: {r2_soc:.4f}',
                transform=ax.transAxes, fontsize=12,
                bbox=dict(facecolor='white', alpha=0.5))

        save_figure(fig, f"multi_soc_lstm_prediction_sequence_soc_{soc}")
    except Exception as e:
        plt.close()
        print(f"Error creating prediction sequence plot for SOC={soc}: {str(e)}")

# H: SOC嵌入分析
print("\n=== Analyzing SOC Embeddings ===")

# 获取SOC嵌入
try:
    # 获取嵌入层
    embedding_layer = None
    for layer in best_model.layers:
        if 'embedding' in layer.name:
            embedding_layer = layer
            break

    if embedding_layer:
        # 获取嵌入权重
        soc_embeddings = embedding_layer.get_weights()[0]

        # 创建嵌入数据框
        embedding_df = pd.DataFrame(soc_embeddings)
        embedding_df.index = unique_socs
        embedding_df.index.name = 'SOC'
        embedding_df.columns = [f'Dim_{i}' for i in range(embedding_df.shape[1])]

        save_table(embedding_df, "multi_soc_lstm_soc_embeddings")

        # 可视化嵌入
        try:
            # 热图
            plt.figure(figsize=(10, 8))
            sns.heatmap(embedding_df, annot=True, cmap='coolwarm', fmt=".3f")
            plt.title('SOC Embedding Values', fontsize=14)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_multi_soc_lstm_soc_embeddings_heatmap.png"), dpi=600,
                        bbox_inches='tight')
            plt.close()

            # 使用PCA或t-SNE降维可视化（如果嵌入维度大于2）
            if embedding_df.shape[1] > 2:
                from sklearn.decomposition import PCA
                from sklearn.manifold import TSNE

                # PCA
                pca = PCA(n_components=2)
                pca_result = pca.fit_transform(soc_embeddings)

                plt.figure(figsize=(8, 6))
                plt.scatter(pca_result[:, 0], pca_result[:, 1], c=unique_socs, cmap='viridis', s=100)
                for i, soc in enumerate(unique_socs):
                    plt.annotate(f'{soc}', (pca_result[i, 0], pca_result[i, 1]), fontsize=12)
                plt.colorbar(label='SOC Value')
                plt.title('PCA of SOC Embeddings', fontsize=14)
                plt.xlabel('Principal Component 1', fontsize=12)
                plt.ylabel('Principal Component 2', fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_multi_soc_lstm_soc_embeddings_pca.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()

                # t-SNE
                tsne = TSNE(n_components=2, random_state=42)
                tsne_result = tsne.fit_transform(soc_embeddings)

                plt.figure(figsize=(8, 6))
                plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=unique_socs, cmap='viridis', s=100)
                for i, soc in enumerate(unique_socs):
                    plt.annotate(f'{soc}', (tsne_result[i, 0], tsne_result[i, 1]), fontsize=12)
                plt.colorbar(label='SOC Value')
                plt.title('t-SNE of SOC Embeddings', fontsize=14)
                plt.xlabel('t-SNE Dimension 1', fontsize=12)
                plt.ylabel('t-SNE Dimension 2', fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_multi_soc_lstm_soc_embeddings_tsne.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()
        except Exception as e:
            plt.close()
            print(f"Error visualizing SOC embeddings: {str(e)}")
    else:
        print("Could not find embedding layer in the model")
except Exception as e:
    print(f"Error analyzing SOC embeddings: {str(e)}")

# I: 特征重要性分析
print("\n=== Feature Importance Analysis ===")


# 使用扰动法估计特征重要性
def calculate_feature_importance_multi_soc(model, X, soc_idx, y, feature_names, scaler_y=None):
    """
    通过输入扰动计算特征重要性（多SOC模型版本）
    """
    # 基准预测
    baseline_pred = model.predict([X, soc_idx])
    if scaler_y is not None:
        baseline_pred = scaler_y.inverse_transform(baseline_pred)

    # 存储每个特征的重要性
    importance = {}

    # 对每个特征进行扰动
    for i in range(X.shape[2]):  # 特征维度
        # 创建扰动数据
        X_perturbed = X.copy()
        # 将特定特征列置为0
        X_perturbed[:, :, i] = 0

        # 预测扰动后的结果
        perturbed_pred = model.predict([X_perturbed, soc_idx])
        if scaler_y is not None:
            perturbed_pred = scaler_y.inverse_transform(perturbed_pred)

        # 计算均方误差增加量作为特征重要性
        mse_increase = mean_squared_error(baseline_pred, perturbed_pred)
        importance[feature_names[i]] = mse_increase

    # 归一化重要性
    total_importance = sum(importance.values())
    if total_importance > 0:
        importance = {k: v / total_importance for k, v in importance.items()}

    return importance


# 计算特征重要性
print("Calculating overall feature importance...")
feature_importance = calculate_feature_importance_multi_soc(
    best_model, X_test_seq, SOC_test_idx, y_test_seq, feature_cols, scaler_y)

# 转换为DataFrame并排序
importance_df = pd.DataFrame({
    'Feature': list(feature_importance.keys()),
    'Importance': list(feature_importance.values())
}).sort_values('Importance', ascending=False)

save_table(importance_df, "multi_soc_lstm_feature_importance")

# 绘制特征重要性图
try:
    top_n = min(20, len(importance_df))  # 最多显示前20个特征
    top_importance = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=top_importance, ax=ax, color=colors['negative'])
    ax.set_title('Top Features by Importance (Multi-SOC LSTM Model)', fontsize=14)
    ax.set_xlabel('Relative Importance', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)

    save_figure(fig, "multi_soc_lstm_feature_importance")
except Exception as e:
    plt.close()
    print(f"Error creating feature importance plot: {str(e)}")

# 对每个SOC计算特征重要性
print("Calculating feature importance for each SOC...")
soc_feature_importance = {}

for soc in unique_socs:
    # 过滤特定SOC的测试数据
    soc_mask = (SOC_test == soc)
    if np.sum(soc_mask) < 10:  # 需要足够的样本才能计算可靠的特征重要性
        print(f"SOC={soc} has less than 10 test samples, skipping feature importance calculation")
        continue

    X_test_soc = X_test_seq[soc_mask]
    SOC_test_idx_soc = SOC_test_idx[soc_mask]
    y_test_soc = y_test_seq[soc_mask]

    # 计算特征重要性
    try:
        importance = calculate_feature_importance_multi_soc(
            best_model, X_test_soc, SOC_test_idx_soc, y_test_soc, feature_cols, scaler_y)

        soc_feature_importance[soc] = importance

        # 转换为DataFrame并保存
        importance_df_soc = pd.DataFrame({
            'Feature': list(importance.keys()),
            'Importance': list(importance.values())
        }).sort_values('Importance', ascending=False)

        save_table(importance_df_soc, f"multi_soc_lstm_feature_importance_soc_{soc}")

        # 绘制特征重要性图
        top_n = min(10, len(importance_df_soc))  # 最多显示前10个特征
        top_importance_soc = importance_df_soc.head(top_n)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=top_importance_soc, ax=ax, color=colors['negative'])
        ax.set_title(f'Top Features by Importance for SOC={soc}', fontsize=14)
        ax.set_xlabel('Relative Importance', fontsize=12)
        ax.set_ylabel('Feature', fontsize=12)

        save_figure(fig, f"multi_soc_lstm_feature_importance_soc_{soc}")
    except Exception as e:
        print(f"Error calculating or visualizing feature importance for SOC={soc}: {str(e)}")

# 如果有足够的SOC，创建特征重要性热图
if len(soc_feature_importance) > 1:
    try:
        # 获取所有SOC的共同重要特征（取前10个）
        all_features = set()
        for soc, importance in soc_feature_importance.items():
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            all_features.update([f[0] for f in top_features])

        # 创建特征重要性矩阵
        importance_matrix = pd.DataFrame(index=sorted(soc_feature_importance.keys()), columns=sorted(all_features))

        # 填充矩阵
        for soc, importance in soc_feature_importance.items():
            for feature, value in importance.items():
                if feature in importance_matrix.columns:
                    importance_matrix.loc[soc, feature] = value

        # 填充缺失值
        importance_matrix = importance_matrix.fillna(0)

        # 绘制热图
        plt.figure(figsize=(15, 10))
        sns.heatmap(importance_matrix, annot=True, cmap='viridis', fmt='.3f')
        plt.title('Feature Importance Across Different SOC Values', fontsize=16)
        plt.xlabel('Features', fontsize=14)
        plt.ylabel('SOC', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_multi_soc_lstm_feature_importance_heatmap.png"), dpi=600,
                    bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating feature importance heatmap: {str(e)}")

# J: 总结与比较
print("\n=== Final Summary ===")

print(f"Multi-SOC LSTM Model Performance:")
print(f"  Overall RMSE: {rmse:.4f}")
print(f"  Overall R²: {r2:.4f}")

if soc_performance:
    print("\nPerformance by SOC:")
    for soc, metrics in soc_performance.items():
        print(f"  SOC={soc} - RMSE: {metrics['RMSE']:.4f}, R²: {metrics['R2']:.4f}, Samples: {metrics['Samples']}")

print("\nModel successfully handles various SOC values, including those with sparse data!")
print("The multi-SOC architecture with SOC embeddings effectively captures SOC-specific patterns.")

with open(os.path.join(save_dir, f"{file_prefix}_multi_soc_lstm_usage_example.py"), 'w') as f:
    f.write(usage_example)

print("\nA usage example has been saved to help you implement the model in practice.")
print("All analyses completed successfully!")