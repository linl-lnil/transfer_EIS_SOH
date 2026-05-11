import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import warnings

warnings.filterwarnings('ignore')

# 设置英文字体，加粗
plt.rcParams['font.family'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.titleweight'] = 'bold'
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['axes.unicode_minus'] = False


class BatteryDataLoader:
    """电池数据加载器"""

    @staticmethod
    def select_csv_file():
        """选择CSV文件"""
        root = tk.Tk()
        root.withdraw()  # 隐藏主窗口

        file_path = filedialog.askopenfilename(
            title="选择电池数据CSV文件",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=os.getcwd()
        )

        root.destroy()
        return file_path

    @staticmethod
    def load_battery_data(file_path):
        """
        加载电池数据
        期望的列名：CycleNumber, Capacity, SOH, Capacity_rated
        """
        try:
            # 读取CSV文件
            df = pd.read_csv(file_path)

            # 检查必需的列是否存在
            required_columns = ['CycleNumber', 'Capacity', 'SOH', 'Capacity_rated']
            missing_columns = [col for col in required_columns if col not in df.columns]

            if missing_columns:
                raise ValueError(f"缺少必需的列: {missing_columns}")

            # 数据清洗
            df = df.dropna(subset=required_columns)  # 删除包含NaN的行
            df = df.sort_values('CycleNumber')  # 按循环次数排序
            df = df.reset_index(drop=True)

            # 提取数据
            cycles = df['CycleNumber'].values
            capacity = df['Capacity'].values
            soh = df['SOH'].values
            capacity_rated = df['Capacity_rated'].values

            # 计算容量保持率（如果SOH列为空或不合理）
            if np.all(np.isnan(soh)) or np.all(soh == 0):
                # 使用容量相对于额定容量的百分比
                capacity_retention = (capacity / capacity_rated[0]) * 100
            else:
                # 使用SOH列，确保是百分比形式
                capacity_retention = soh if np.max(soh) > 10 else soh * 100

            print(f"成功加载数据文件: {os.path.basename(file_path)}")
            print(f"数据点数: {len(cycles)}")
            print(f"循环范围: {cycles.min():.0f} - {cycles.max():.0f}")
            print(f"容量保持率范围: {capacity_retention.min():.1f}% - {capacity_retention.max():.1f}%")
            print(f"额定容量: {capacity_rated[0]:.2f}")

            return cycles, capacity_retention, df

        except Exception as e:
            raise Exception(f"加载数据文件失败: {str(e)}")


class BatteryKneeDetectionComplete:
    def __init__(self, cycles, capacity, data_source="External File"):
        """
        完整的电池拐点检测类
        cycles: 循环次数
        capacity: 容量保持率
        data_source: 数据来源描述
        """
        self.cycles = np.array(cycles)
        self.capacity = np.array(capacity)
        self.n = len(cycles)
        self.results = {}
        self.data_source = data_source

        # 数据验证
        if self.n < 20:
            raise ValueError("数据点数太少，至少需要20个数据点进行分析")

    def kneedle_method(self, S=1.0, curve='convex', direction='decreasing'):
        """
        1. Kneedle法 - 基于点到起点-终点连线距离的膝点检测
        """
        print("正在执行 Kneedle 法...")

        # 数据归一化到[0,1]范围
        x_norm = (self.cycles - self.cycles.min()) / (self.cycles.max() - self.cycles.min())
        y_norm = (self.capacity - self.capacity.min()) / (self.capacity.max() - self.capacity.min())

        # 起点和终点
        start_point = np.array([x_norm[0], y_norm[0]])
        end_point = np.array([x_norm[-1], y_norm[-1]])

        # 计算每个点到起点-终点连线的距离
        distances = []

        # 连线的方向向量
        line_vec = end_point - start_point
        line_length = np.linalg.norm(line_vec)

        if line_length == 0:
            knee_idx = len(self.cycles) // 2
            knee_point = self.cycles[knee_idx]
            distances = np.zeros(len(self.cycles))
            return knee_point, distances, knee_idx

        # 计算每个点到直线的距离
        for i in range(len(x_norm)):
            point = np.array([x_norm[i], y_norm[i]])
            point_vec = point - start_point
            cross_product = point_vec[0] * line_vec[1] - point_vec[1] * line_vec[0]
            distance = abs(cross_product) / line_length
            distances.append(distance)

        distances = np.array(distances)

        # 找到距离最大的点
        knee_idx = np.argmax(distances)
        knee_point = self.cycles[knee_idx]

        return knee_point, distances, knee_idx

    def bacon_watts_method(self):
        """
        2. Bacon-Watts方法 - 基于分段线性回归的拐点检测
        """
        print("正在执行 Bacon-Watts 法...")

        try:
            from scipy.optimize import minimize_scalar

            best_x1 = None
            best_model = None
            best_likelihood = -np.inf
            best_params = None

            # 搜索可能的拐点位置
            search_start = int(self.n * 0.15)  # 15%位置开始
            search_end = int(self.n * 0.85)  # 85%位置结束

            results_list = []

            for i in range(search_start, search_end):
                x1_candidate = self.cycles[i]

                try:
                    # 拟合Bacon-Watts模型
                    params, likelihood, model_info = self._fit_bacon_watts_model(x1_candidate)

                    if params is not None:
                        results_list.append({
                            'x1': x1_candidate,
                            'likelihood': likelihood,
                            'params': params,
                            'model_info': model_info
                        })

                        if likelihood > best_likelihood:
                            best_likelihood = likelihood
                            best_x1 = x1_candidate
                            best_params = params
                            best_model = model_info

                except Exception as e:
                    continue

            if best_x1 is not None:
                # 计算统计显著性
                significance_info = self._calculate_bacon_watts_significance(best_model, best_params)

                return best_x1, results_list, {
                    'best_params': best_params,
                    'best_model': best_model,
                    'likelihood': best_likelihood,
                    'significance': significance_info
                }
            else:
                print("Bacon-Watts方法未找到合适的拐点")
                return None, [], None

        except Exception as e:
            print(f"Bacon-Watts方法执行失败: {e}")
            return None, [], None

    def _fit_bacon_watts_model(self, x1, gamma=0.1):
        """拟合单个拐点的Bacon-Watts模型"""
        try:
            X = self.cycles
            Y = self.capacity
            n = len(X)

            # 计算指示函数 I{(x - x1)/γ}
            indicator = ((X - x1) / gamma > 0).astype(float)

            # 设计矩阵: [1, (x-x1), (x-x1)*I]
            design_matrix = np.column_stack([
                np.ones(n),  # α₀项：截距
                X - x1,  # α₁项：左段斜率
                (X - x1) * indicator  # α₂项：右段额外斜率
            ])

            # 使用最小二乘法拟合
            from numpy.linalg import lstsq
            params, residuals, rank, s = lstsq(design_matrix, Y, rcond=None)

            alpha0, alpha1, alpha2 = params

            # 计算预测值
            Y_pred = design_matrix @ params

            # 计算残差
            residuals_array = Y - Y_pred

            # 计算似然值
            sigma2 = np.var(residuals_array)
            if sigma2 > 0:
                log_likelihood = -0.5 * n * np.log(2 * np.pi * sigma2) - 0.5 * np.sum(residuals_array ** 2) / sigma2
            else:
                log_likelihood = -np.inf

            # 计算模型评估指标
            ss_res = np.sum(residuals_array ** 2)
            ss_tot = np.sum((Y - np.mean(Y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            # 计算AIC和BIC
            k = 3  # 参数个数
            aic = 2 * k - 2 * log_likelihood
            bic = k * np.log(n) - 2 * log_likelihood

            model_info = {
                'Y_pred': Y_pred,
                'residuals': residuals_array,
                'r_squared': r_squared,
                'aic': aic,
                'bic': bic,
                'sigma2': sigma2,
                'design_matrix': design_matrix,
                'x1': x1,
                'gamma': gamma,
                'left_slope': alpha1,
                'right_slope': alpha1 + alpha2,
                'intercept_at_x1': alpha0
            }

            return params, log_likelihood, model_info

        except Exception as e:
            return None, -np.inf, None

    def _calculate_bacon_watts_significance(self, model_info, params):
        """计算Bacon-Watts模型的统计显著性"""
        try:
            alpha0, alpha1, alpha2 = params
            n = len(self.cycles)

            # 计算标准误差
            residuals = model_info['residuals']
            sigma2 = model_info['sigma2']
            design_matrix = model_info['design_matrix']

            # 计算协方差矩阵
            XTX_inv = np.linalg.inv(design_matrix.T @ design_matrix)
            cov_matrix = sigma2 * XTX_inv

            # 参数的标准误差
            se_params = np.sqrt(np.diag(cov_matrix))

            # t统计量
            t_stats = params / se_params

            # p值 (双侧检验)
            df = n - 3  # 自由度
            p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df))

            # F统计量测试α₂是否显著不为0
            f_stat = (t_stats[2]) ** 2  # 对于单个参数，F = t²
            f_p_value = 1 - stats.f.cdf(f_stat, 1, df)

            significance_info = {
                'params': params,
                'se_params': se_params,
                't_stats': t_stats,
                'p_values': p_values,
                'f_stat': f_stat,
                'f_p_value': f_p_value,
                'is_significant': f_p_value < 0.05,
                'confidence_intervals': self._calculate_confidence_intervals(params, se_params, df)
            }

            return significance_info

        except Exception as e:
            print(f"计算显著性失败: {e}")
            return None

    def _calculate_confidence_intervals(self, params, se_params, df, alpha=0.05):
        """计算参数的置信区间"""
        t_critical = stats.t.ppf(1 - alpha / 2, df)

        ci = []
        for i, (param, se) in enumerate(zip(params, se_params)):
            lower = param - t_critical * se
            upper = param + t_critical * se
            ci.append((lower, upper))

        return ci

    def structural_change_detection(self):
        """
        3. 结构变化检测法 - 基于F统计量的分段回归最优断点搜索
        """
        print("正在执行结构变化检测法...")

        f_statistics = []
        p_values = []
        breakpoints = []
        min_points = max(10, self.n // 10)

        for i in range(min_points, self.n - min_points):
            x1, y1 = self.cycles[:i], self.capacity[:i]
            x2, y2 = self.cycles[i:], self.capacity[i:]

            try:
                # 第一段回归
                reg1 = LinearRegression().fit(x1.reshape(-1, 1), y1)
                pred1 = reg1.predict(x1.reshape(-1, 1))
                rss1 = np.sum((y1 - pred1) ** 2)

                # 第二段回归
                reg2 = LinearRegression().fit(x2.reshape(-1, 1), y2)
                pred2 = reg2.predict(x2.reshape(-1, 1))
                rss2 = np.sum((y2 - pred2) ** 2)

                # 完整回归
                reg_full = LinearRegression().fit(self.cycles.reshape(-1, 1), self.capacity)
                pred_full = reg_full.predict(self.cycles.reshape(-1, 1))
                rss_full = np.sum((self.capacity - pred_full) ** 2)

                # F统计量计算
                numerator = (rss_full - (rss1 + rss2)) / 2
                denominator = (rss1 + rss2) / (self.n - 4)

                if denominator > 0:
                    f_stat = numerator / denominator
                    f_statistics.append(f_stat)
                    breakpoints.append(self.cycles[i])

                    # 计算p值
                    df1 = 2
                    df2 = self.n - 4
                    p_value = 1 - stats.f.cdf(f_stat, df1, df2)
                    p_values.append(p_value)

            except:
                continue

        if len(f_statistics) > 0:
            max_idx = np.argmax(f_statistics)
            knee_point = breakpoints[max_idx]
            max_f_stat = f_statistics[max_idx]
            min_p_value = p_values[max_idx]

            # 显著性检验
            alpha = 0.05
            f_critical = stats.f.ppf(1 - alpha, 2, self.n - 4)
            is_significant = max_f_stat > f_critical

            return knee_point, f_statistics, breakpoints, {
                'f_statistic': max_f_stat,
                'p_value': min_p_value,
                'is_significant': is_significant,
                'f_critical': f_critical,
                'all_p_values': p_values
            }
        else:
            return None, [], [], None

    def tangent_ratio_method(self):
        """
        4. 正切比法 - 修正版本，基于斜率变化率的拐点检测
        """
        print("正在执行 Tangent-ratio 法...")

        if self.n < 15:
            print("数据点太少，无法进行正切比法分析")
            return None, [], [], None

        try:
            # 方法1：基于移动窗口的斜率计算
            window_size = max(3, min(10, self.n // 15))  # 动态窗口大小
            slope_ratios = []
            candidate_points = []

            # 计算每个点的局部斜率变化率
            for i in range(window_size, self.n - window_size):
                try:
                    # 左侧窗口
                    left_start = max(0, i - window_size)
                    left_end = i
                    left_x = self.cycles[left_start:left_end + 1]
                    left_y = self.capacity[left_start:left_end + 1]

                    # 右侧窗口
                    right_start = i
                    right_end = min(self.n - 1, i + window_size)
                    right_x = self.cycles[right_start:right_end + 1]
                    right_y = self.capacity[right_start:right_end + 1]

                    # 确保有足够的点进行拟合
                    if len(left_x) < 3 or len(right_x) < 3:
                        continue

                    # 计算左右两侧的斜率
                    left_slope = np.polyfit(left_x, left_y, 1)[0]
                    right_slope = np.polyfit(right_x, right_y, 1)[0]

                    # 计算斜率变化率 - 使用相对变化
                    if abs(left_slope) > 1e-6:  # 避免除零
                        slope_change_ratio = abs((right_slope - left_slope) / left_slope)
                    else:
                        slope_change_ratio = abs(right_slope - left_slope)

                    # 额外的权重：考虑局部曲率
                    # 计算二阶差分作为曲率的近似
                    if i > 0 and i < self.n - 1:
                        curvature = abs(self.capacity[i - 1] - 2 * self.capacity[i] + self.capacity[i + 1])
                        slope_change_ratio *= (1 + curvature)

                    slope_ratios.append(slope_change_ratio)
                    candidate_points.append(self.cycles[i])

                except Exception as e:
                    continue

            if len(slope_ratios) == 0:
                print("无法计算斜率变化率")
                return self._alternative_tangent_method()

            # 平滑处理以减少噪声影响
            if len(slope_ratios) > 5:
                # 简单的移动平均平滑
                smooth_window = min(5, len(slope_ratios) // 3)
                smoothed_ratios = []
                for i in range(len(slope_ratios)):
                    start_idx = max(0, i - smooth_window // 2)
                    end_idx = min(len(slope_ratios), i + smooth_window // 2 + 1)
                    smoothed_ratios.append(np.mean(slope_ratios[start_idx:end_idx]))
                slope_ratios = smoothed_ratios

            # 找到斜率变化率最大的点
            if len(slope_ratios) > 0:
                max_idx = np.argmax(slope_ratios)
                knee_point = candidate_points[max_idx]

                # 验证结果的合理性
                if not (self.cycles.min() <= knee_point <= self.cycles.max()):
                    print("检测到的拐点超出合理范围")
                    return None, [], [], None

                # 准备可视化数据
                visualization_data = {
                    'method': 'slope_change_ratio',
                    'window_size': window_size,
                    'max_ratio': slope_ratios[max_idx],
                    'knee_point': knee_point
                }

                return knee_point, slope_ratios, candidate_points, visualization_data
            else:
                return self._alternative_tangent_method()

        except Exception as e:
            print(f"正切比法主算法失败: {e}")
            return self._alternative_tangent_method()

    def _alternative_tangent_method(self):
        """正切比法的备选实现"""
        try:
            print("使用备选的正切比法...")

            # 使用更简单的方法：基于相邻点的角度变化
            angles = []
            candidate_points = []

            for i in range(2, self.n - 2):
                try:
                    # 计算前一段和后一段的向量
                    v1 = np.array([self.cycles[i] - self.cycles[i - 2],
                                   self.capacity[i] - self.capacity[i - 2]])
                    v2 = np.array([self.cycles[i + 2] - self.cycles[i],
                                   self.capacity[i + 2] - self.capacity[i]])

                    # 归一化向量
                    if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                        v1 = v1 / np.linalg.norm(v1)
                        v2 = v2 / np.linalg.norm(v2)

                        # 计算角度变化
                        cos_angle = np.dot(v1, v2)
                        cos_angle = np.clip(cos_angle, -1, 1)
                        angle = np.arccos(cos_angle)

                        angles.append(angle)
                        candidate_points.append(self.cycles[i])

                except Exception as e:
                    continue

            if len(angles) > 0:
                max_idx = np.argmax(angles)
                knee_point = candidate_points[max_idx]

                visualization_data = {
                    'method': 'angle_change',
                    'max_angle': angles[max_idx],
                    'knee_point': knee_point
                }

                return knee_point, angles, candidate_points, visualization_data
            else:
                print("备选方法也失败")
                return None, [], [], None

        except Exception as e:
            print(f"备选正切比法也失败: {e}")
            return None, [], [], None

    def bisector_method(self, early_ratio=0.3, late_ratio=0.3):
        """
        5. 平分线法 - 基于早期和晚期趋势线角平分线的膝点检测
        """
        print("正在执行 Bisector 法...")

        if len(self.cycles) < 10:
            print("数据点太少，无法进行平分线法分析")
            return None, [], [], None

        try:
            # 1. 分割数据为早期和晚期
            n_early = int(self.n * early_ratio)
            n_late = int(self.n * late_ratio)

            # 早期数据
            early_cycles = self.cycles[:n_early]
            early_capacity = self.capacity[:n_early]

            # 晚期数据
            late_cycles = self.cycles[-n_late:]
            late_capacity = self.capacity[-n_late:]

            # 2. 拟合早期和晚期的线性趋势
            reg_early = LinearRegression().fit(early_cycles.reshape(-1, 1), early_capacity)
            a1, b1 = reg_early.coef_[0], reg_early.intercept_

            reg_late = LinearRegression().fit(late_cycles.reshape(-1, 1), late_capacity)
            a2, b2 = reg_late.coef_[0], reg_late.intercept_

            # 3. 计算两直线的交点
            if abs(a1 - a2) > 1e-10:
                intersection_x = (b2 - b1) / (a1 - a2)
                intersection_y = a1 * intersection_x + b1
            else:
                print("警告：早期和晚期趋势线平行，无法计算角平分线")
                return None, [], [], None

            # 4. 计算角平分线
            v1 = np.array([1, a1])
            v2 = np.array([1, a2])

            # 归一化向量
            v1_norm = v1 / np.linalg.norm(v1)
            v2_norm = v2 / np.linalg.norm(v2)

            # 角平分线的方向向量
            bisector_direction = v1_norm + v2_norm
            bisector_direction = bisector_direction / np.linalg.norm(bisector_direction)

            # 角平分线的斜率
            if abs(bisector_direction[0]) > 1e-10:
                bisector_slope = bisector_direction[1] / bisector_direction[0]
            else:
                bisector_slope = float('inf')

            # 5. 寻找原始曲线与角平分线的交点
            from scipy.interpolate import interp1d

            # 创建原始曲线的插值函数
            f_interp = interp1d(self.cycles, self.capacity, kind='linear',
                                bounds_error=False, fill_value='extrapolate')

            # 在合理范围内搜索交点
            search_start = max(self.cycles.min(), early_cycles.max())
            search_end = min(self.cycles.max(), late_cycles.min())

            if search_start >= search_end:
                search_start = self.cycles.min() + (self.cycles.max() - self.cycles.min()) * 0.2
                search_end = self.cycles.max() - (self.cycles.max() - self.cycles.min()) * 0.2

            # 生成搜索点
            search_cycles = np.linspace(search_start, search_end, 1000)

            # 计算原始曲线在搜索点的值
            curve_values = f_interp(search_cycles)

            # 计算角平分线在搜索点的值
            if bisector_slope != float('inf'):
                bisector_values = bisector_slope * (search_cycles - intersection_x) + intersection_y
            else:
                knee_point = intersection_x
                if search_start <= knee_point <= search_end:
                    bisector_distances = np.abs(search_cycles - knee_point)
                    visualization_data = {
                        'early_line': (a1, b1),
                        'late_line': (a2, b2),
                        'intersection': (intersection_x, intersection_y),
                        'bisector_slope': bisector_slope,
                        'search_range': (search_start, search_end),
                        'early_data': (early_cycles, early_capacity),
                        'late_data': (late_cycles, late_capacity)
                    }
                    return knee_point, bisector_distances, search_cycles, visualization_data
                else:
                    return None, [], [], None

            # 计算曲线与角平分线的距离
            distances = np.abs(curve_values - bisector_values)

            # 找到距离最小的点
            min_distance_idx = np.argmin(distances)
            knee_point = search_cycles[min_distance_idx]

            # 准备可视化数据
            visualization_data = {
                'early_line': (a1, b1),
                'late_line': (a2, b2),
                'intersection': (intersection_x, intersection_y),
                'bisector_slope': bisector_slope,
                'search_cycles': search_cycles,
                'curve_values': curve_values,
                'bisector_values': bisector_values,
                'distances': distances,
                'search_range': (search_start, search_end),
                'early_data': (early_cycles, early_capacity),
                'late_data': (late_cycles, late_capacity)
            }

            return knee_point, distances, search_cycles, visualization_data

        except Exception as e:
            print(f"平分线法计算失败: {e}")
            return None, [], [], None

    def detect_all_knees(self):
        """执行所有拐点检测方法"""
        print(f"开始执行所有拐点检测方法... (数据来源: {self.data_source})\n")

        # 1. Kneedle法
        try:
            knee1, diff_curve, knee_idx1 = self.kneedle_method()
            self.results['Kneedle'] = {
                'knee': knee1,
                'data': diff_curve,
                'index': knee_idx1
            }
            print(f"Kneedle法检测到拐点: {knee1:.2f}")
        except Exception as e:
            print(f"Kneedle法执行失败: {e}")
            self.results['Kneedle'] = {'knee': None, 'data': [], 'index': None}

        # 2. Bacon-Watts法
        try:
            result = self.bacon_watts_method()
            if result[0] is not None:
                knee2, results_list, model_info = result
                self.results['Bacon_Watts'] = {
                    'knee': knee2,
                    'results_list': results_list,
                    'model_info': model_info
                }
                significance = model_info['significance']
                if significance:
                    print(
                        f"Bacon-Watts法检测到拐点: {knee2:.2f} (F={significance['f_stat']:.2f}, p={significance['f_p_value']:.4f})")
                else:
                    print(f"Bacon-Watts法检测到拐点: {knee2:.2f}")
            else:
                self.results['Bacon_Watts'] = {'knee': None, 'results_list': [], 'model_info': None}
                print("Bacon-Watts法未检测到拐点")
        except Exception as e:
            print(f"Bacon-Watts法执行失败: {e}")
            self.results['Bacon_Watts'] = {'knee': None, 'results_list': [], 'model_info': None}

        # 3. 结构变化检测法
        try:
            result = self.structural_change_detection()
            if result[0] is not None:
                knee3, f_stats, breakpoints, stats_info = result
                self.results['Structural_Change'] = {
                    'knee': knee3,
                    'data': f_stats,
                    'breakpoints': breakpoints,
                    'statistics': stats_info
                }
                print(f"结构变化检测法检测到拐点: {knee3:.2f} (F={stats_info['f_statistic']:.2f}, p={stats_info['p_value']:.4f})")
            else:
                self.results['Structural_Change'] = {'knee': None, 'data': [], 'breakpoints': [], 'statistics': None}
                print("结构变化检测法未检测到拐点")
        except Exception as e:
            print(f"结构变化检测法执行失败: {e}")
            self.results['Structural_Change'] = {'knee': None, 'data': [], 'breakpoints': [], 'statistics': None}

        # 4. 正切比法
        try:
            result = self.tangent_ratio_method()
            if result[0] is not None:
                knee4, tan_ratios, candidates4, viz_data = result
                self.results['Tangent_ratio'] = {
                    'knee': knee4,
                    'data': tan_ratios,
                    'candidates': candidates4,
                    'visualization_data': viz_data
                }
                print(f"正切比法检测到拐点: {knee4:.2f}")
            else:
                self.results['Tangent_ratio'] = {'knee': None, 'data': [], 'candidates': [], 'visualization_data': None}
                print("正切比法未检测到拐点")
        except Exception as e:
            print(f"正切比法执行失败: {e}")
            self.results['Tangent_ratio'] = {'knee': None, 'data': [], 'candidates': [], 'visualization_data': None}

        # 5. 平分线法
        try:
            result = self.bisector_method()
            if result[0] is not None:
                knee5, bisector_dist, candidates5, viz_data = result
                self.results['Bisector'] = {
                    'knee': knee5,
                    'data': bisector_dist,
                    'candidates': candidates5,
                    'visualization_data': viz_data
                }
                print(f"平分线法检测到拐点: {knee5:.2f}")
            else:
                self.results['Bisector'] = {'knee': None, 'data': [], 'candidates': [], 'visualization_data': None}
                print("平分线法未检测到拐点")
        except Exception as e:
            print(f"平分线法执行失败: {e}")
            self.results['Bisector'] = {'knee': None, 'data': [], 'candidates': [], 'visualization_data': None}

        print("\n所有方法执行完成！")
        return self.results

    def plot_comprehensive_results(self, save_path=None):
        """绘制综合结果图 - 5种方法"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'Battery Capacity Degradation Knee Detection Methods Comparison\nData Source: {self.data_source}',
                     fontsize=16, fontweight='bold', fontfamily='Arial')

        # 主图 - 所有拐点对比
        ax_main = axes[0, 0]
        ax_main.plot(self.cycles, self.capacity, 'k-', linewidth=3, label='Battery Degradation Curve', alpha=0.8)

        colors = ['red', 'blue', 'cyan', 'green', 'orange']
        methods = ['Kneedle', 'Bacon_Watts', 'Structural_Change', 'Tangent_ratio', 'Bisector']
        method_names = ['Kneedle', 'Bacon-Watts', 'Structural Change', 'Tangent-ratio', 'Bisector']

        detected_knees = []
        for i, (method, method_name) in enumerate(zip(methods, method_names)):
            if method in self.results:
                knee = self.results[method]['knee']
                if knee is not None:
                    ax_main.axvline(x=knee, color=colors[i], linestyle='--', linewidth=2,
                                    label=f'{method_name}: {knee:.0f}')
                    detected_knees.append(knee)

                    # 在拐点处添加标记
                    knee_idx = np.argmin(np.abs(self.cycles - knee))
                    ax_main.plot(knee, self.capacity[knee_idx], 'o', color=colors[i],
                                 markersize=8, markeredgecolor='black', markeredgewidth=1)

        # 添加起点-终点连线
        if 'Kneedle' in self.results and self.results['Kneedle']['knee'] is not None:
            ax_main.plot([self.cycles[0], self.cycles[-1]],
                         [self.capacity[0], self.capacity[-1]],
                         'gray', linestyle=':', linewidth=2, alpha=0.7,
                         label='Start-End Line (Kneedle Ref)')

        ax_main.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax_main.set_ylabel('Capacity Retention (%)', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax_main.set_title('All Methods Knee Detection Results', fontweight='bold', fontfamily='Arial', fontsize=14)
        ax_main.legend(fontsize=9, prop={'family': 'Arial', 'weight': 'bold'}, loc='upper right')
        ax_main.grid(True, alpha=0.3)

        # Kneedle法详细图
        ax1 = axes[0, 1]
        if 'Kneedle' in self.results and len(self.results['Kneedle']['data']) > 0:
            ax1.plot(self.cycles, self.results['Kneedle']['data'], 'r-', linewidth=3, label='Distance to Line')
            if self.results['Kneedle']['knee']:
                knee_idx = self.results['Kneedle']['index']
                ax1.axvline(x=self.results['Kneedle']['knee'], color='red', linestyle='--', linewidth=2)
                ax1.plot(self.results['Kneedle']['knee'], self.results['Kneedle']['data'][knee_idx],
                         'ro', markersize=10, markeredgecolor='black', markeredgewidth=2,
                         label=f'Knee Point: {self.results["Kneedle"]["knee"]:.0f}')
            ax1.set_title('Kneedle Method - Distance to Start-End Line', fontweight='bold', fontfamily='Arial',
                          fontsize=14)
            ax1.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax1.set_ylabel('Normalized Distance', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax1.legend(fontsize=10, prop={'family': 'Arial', 'weight': 'bold'})
        else:
            ax1.text(0.5, 0.5, 'Kneedle Method\nData Not Available', ha='center', va='center',
                     transform=ax1.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)
        ax1.grid(True, alpha=0.3)

        # Bacon-Watts法详细图
        ax2 = axes[0, 2]
        if 'Bacon_Watts' in self.results and self.results['Bacon_Watts']['knee'] is not None:
            # 绘制原始数据
            ax2.plot(self.cycles, self.capacity, 'k-', linewidth=2, alpha=0.7, label='Original Data')

            model_info = self.results['Bacon_Watts']['model_info']
            if model_info and 'best_model' in model_info:
                best_model = model_info['best_model']

                # 绘制拟合的Bacon-Watts模型
                Y_pred = best_model['Y_pred']
                ax2.plot(self.cycles, Y_pred, 'b-', linewidth=3, label='Bacon-Watts Model')

                # 标记拐点
                knee = self.results['Bacon_Watts']['knee']
                knee_idx = np.argmin(np.abs(self.cycles - knee))
                ax2.plot(knee, self.capacity[knee_idx], 'ro', markersize=10,
                         markeredgecolor='black', markeredgewidth=2, label=f'Knee Point: {knee:.0f}')
                ax2.axvline(x=knee, color='red', linestyle='--', linewidth=2, alpha=0.7)

                # 显示模型信息
                r2 = best_model['r_squared']
                left_slope = best_model['left_slope']
                right_slope = best_model['right_slope']

                info_text = f'R² = {r2:.3f}\nLeft slope = {left_slope:.4f}\nRight slope = {right_slope:.4f}'
                ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes,
                         verticalalignment='top', fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

            ax2.set_title('Bacon-Watts Method - Statistical Model', fontweight='bold', fontfamily='Arial', fontsize=14)
            ax2.legend(fontsize=9, prop={'family': 'Arial', 'weight': 'bold'})
        else:
            ax2.text(0.5, 0.5, 'Bacon-Watts Method\nData Not Available', ha='center', va='center',
                     transform=ax2.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)
        ax2.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax2.set_ylabel('Capacity Retention (%)', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax2.grid(True, alpha=0.3)

        # 结构变化检测法详细图
        ax3 = axes[1, 0]
        if 'Structural_Change' in self.results and len(self.results['Structural_Change']['data']) > 0:
            ax3.plot(self.results['Structural_Change']['breakpoints'],
                     self.results['Structural_Change']['data'], 'c-o', linewidth=3, markersize=4, label='F-Statistics')

            if self.results['Structural_Change']['knee']:
                knee = self.results['Structural_Change']['knee']
                ax3.axvline(x=knee, color='cyan', linestyle='--', linewidth=2)

                stats_info = self.results['Structural_Change']['statistics']
                if stats_info:
                    title_text = f'Structural Change Detection\nF={stats_info["f_statistic"]:.2f}, p={stats_info["p_value"]:.4f}'
                    significance = "Significant" if stats_info['is_significant'] else "Not Significant"
                    ax3.text(0.02, 0.98, f'Status: {significance}', transform=ax3.transAxes,
                             verticalalignment='top', fontsize=9,
                             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
                else:
                    title_text = 'Structural Change Detection - F-Statistics'
            else:
                title_text = 'Structural Change Detection - F-Statistics'

            ax3.set_title(title_text, fontweight='bold', fontfamily='Arial', fontsize=14)
            ax3.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax3.set_ylabel('F-Statistic', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax3.legend(fontsize=10, prop={'family': 'Arial', 'weight': 'bold'})
        else:
            ax3.text(0.5, 0.5, 'Structural Change Detection\nData Not Available', ha='center', va='center',
                     transform=ax3.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)
        ax3.grid(True, alpha=0.3)

        # 正切比法详细图
        ax4 = axes[1, 1]
        if 'Tangent_ratio' in self.results and len(self.results['Tangent_ratio']['data']) > 0:
            # 绘制斜率变化率
            if len(self.results['Tangent_ratio']['candidates']) > 0:
                ax4.plot(self.results['Tangent_ratio']['candidates'],
                         self.results['Tangent_ratio']['data'], 'g-o', linewidth=2, markersize=4,
                         label='Slope Change Ratio')

            # 标记拐点
            if self.results['Tangent_ratio']['knee']:
                ax4.axvline(x=self.results['Tangent_ratio']['knee'], color='green',
                            linestyle='--', linewidth=2, label=f'Knee: {self.results["Tangent_ratio"]["knee"]:.0f}')

                # 显示算法信息
                viz_data = self.results['Tangent_ratio'].get('visualization_data')
                if viz_data:
                    method_type = viz_data.get('method', 'Unknown')
                    if method_type == 'slope_change_ratio':
                        info_text = f'Method: Slope Change\nWindow: {viz_data.get("window_size", "N/A")}'
                    else:
                        info_text = f'Method: {method_type}'

                    ax4.text(0.02, 0.98, info_text, transform=ax4.transAxes,
                             verticalalignment='top', fontsize=9,
                             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

            ax4.set_title('Tangent-ratio Method - Slope Change Analysis', fontweight='bold', fontfamily='Arial',
                          fontsize=14)
            ax4.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax4.set_ylabel('Slope Change Ratio', fontweight='bold', fontfamily='Arial', fontsize=12)
            ax4.legend(fontsize=9, prop={'family': 'Arial', 'weight': 'bold'})
        else:
            ax4.text(0.5, 0.5, 'Tangent-ratio Method\nData Not Available', ha='center', va='center',
                     transform=ax4.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)
        ax4.grid(True, alpha=0.3)

        # 平分线法详细图
        ax5 = axes[1, 2]
        if 'Bisector' in self.results and self.results['Bisector']['knee'] is not None:
            viz_data = self.results['Bisector'].get('visualization_data')

            if viz_data:
                # 绘制原始数据
                ax5.plot(self.cycles, self.capacity, 'k-', linewidth=2, alpha=0.7, label='Original Data')

                # 绘制早期和晚期趋势线
                a1, b1 = viz_data['early_line']
                a2, b2 = viz_data['late_line']

                early_cycles, early_capacity = viz_data['early_data']
                late_cycles, late_capacity = viz_data['late_data']

                # 早期趋势线
                x_range1 = np.linspace(early_cycles.min(), early_cycles.max(), 50)
                y_range1 = a1 * x_range1 + b1
                ax5.plot(x_range1, y_range1, 'b--', linewidth=2, label='Early Trend')

                # 晚期趋势线
                x_range2 = np.linspace(late_cycles.min(), late_cycles.max(), 50)
                y_range2 = a2 * x_range2 + b2
                ax5.plot(x_range2, y_range2, 'r--', linewidth=2, label='Late Trend')

                # 绘制角平分线
                search_start, search_end = viz_data['search_range']
                bisector_x = np.linspace(search_start, search_end, 100)
                intersection_x, intersection_y = viz_data['intersection']

                if viz_data['bisector_slope'] != float('inf'):
                    bisector_y = viz_data['bisector_slope'] * (bisector_x - intersection_x) + intersection_y
                    ax5.plot(bisector_x, bisector_y, 'g:', linewidth=2, label='Angle Bisector')
                else:
                    ax5.axvline(x=intersection_x, color='green', linestyle=':', linewidth=2, label='Angle Bisector')

                # 标记交点和膝点
                ax5.plot(intersection_x, intersection_y, 'mo', markersize=8, label='Lines Intersection')

                knee = self.results['Bisector']['knee']
                knee_idx = np.argmin(np.abs(self.cycles - knee))
                ax5.plot(knee, self.capacity[knee_idx], 'go', markersize=10,
                         markeredgecolor='black', markeredgewidth=2, label=f'Knee Point: {knee:.0f}')
                ax5.axvline(x=knee, color='green', linestyle='--', linewidth=2, alpha=0.7)

                ax5.set_title('Bisector Method - Angle Bisector Intersection', fontweight='bold', fontfamily='Arial',
                              fontsize=14)
                ax5.legend(fontsize=8, prop={'family': 'Arial', 'weight': 'bold'})
            else:
                ax5.text(0.5, 0.5, 'Bisector Method\nVisualization Data\nNot Available', ha='center', va='center',
                         transform=ax5.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)
        else:
            ax5.text(0.5, 0.5, 'Bisector Method\nData Not Available', ha='center', va='center',
                     transform=ax5.transAxes, fontweight='bold', fontfamily='Arial', fontsize=12)

        ax5.set_xlabel('Cycle Number', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax5.set_ylabel('Capacity Retention (%)', fontweight='bold', fontfamily='Arial', fontsize=12)
        ax5.grid(True, alpha=0.3)

        # 设置所有子图的刻度标签字体
        for ax in axes.flat:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontfamily('Arial')
                label.set_fontweight('bold')

        plt.tight_layout()

        # 保存图片
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"结果图已保存到: {save_path}")
            except Exception as e:
                print(f"保存图片失败: {e}")

        plt.show()
        return detected_knees

    def print_comparison_table(self):
        """打印拐点检测结果对比表"""
        print("\n" + "=" * 100)
        print("拐点检测结果对比表")
        print("=" * 100)
        print(f"{'方法名称':<20} {'检测到的拐点':<15} {'状态':<10} {'备注'}")
        print("-" * 100)

        method_names = {
            'Kneedle': 'Kneedle法',
            'Bacon_Watts': 'Bacon-Watts法',
            'Structural_Change': '结构变化检测法',
            'Tangent_ratio': '正切比法',
            'Bisector': '平分线法'
        }

        for method, result in self.results.items():
            knee = result['knee']
            method_name = method_names.get(method, method)

            if knee is not None:
                status = "成功"
                note = f"循环次数: {knee:.1f}"
                # 计算对应的容量保持率
                knee_idx = np.argmin(np.abs(self.cycles - knee))
                capacity_at_knee = self.capacity[knee_idx]
                note += f", 容量: {capacity_at_knee:.1f}%"

                # 为不同方法添加特定统计信息
                if method == 'Structural_Change' and 'statistics' in result and result['statistics']:
                    stats = result['statistics']
                    note += f", F={stats['f_statistic']:.2f}, p={stats['p_value']:.4f}"
                elif method == 'Bacon_Watts' and 'model_info' in result and result['model_info']:
                    model = result['model_info']['best_model']
                    note += f", R²={model['r_squared']:.3f}"

            else:
                status = "失败"
                note = "未检测到明显拐点"

            print(f"{method_name:<20} {knee if knee else 'N/A':<15} {status:<10} {note}")

        print("-" * 100)

        # 计算统计信息
        valid_knees = [result['knee'] for result in self.results.values() if result['knee'] is not None]
        if len(valid_knees) > 0:
            mean_knee = np.mean(valid_knees)
            std_knee = np.std(valid_knees)
            print(f"\n统计信息:")
            print(f"数据来源: {self.data_source}")
            print(f"总数据点数: {self.n}")
            print(f"检测成功的方法数: {len(valid_knees)}/5")
            print(f"拐点平均值: {mean_knee:.2f} 循环")
            print(f"拐点标准差: {std_knee:.2f} 循环")
            print(f"拐点范围: {min(valid_knees):.2f} - {max(valid_knees):.2f} 循环")

            # 计算拐点处的平均容量保持率
            knee_capacities = []
            for knee in valid_knees:
                knee_idx = np.argmin(np.abs(self.cycles - knee))
                knee_capacities.append(self.capacity[knee_idx])

            print(f"拐点处容量保持率: {np.mean(knee_capacities):.1f}% ± {np.std(knee_capacities):.1f}%")
        else:
            print(f"\n统计信息: 所有方法均未成功检测到拐点")

        print("=" * 100)

    def export_results(self, file_path=None):
        """导出结果到CSV文件"""
        if file_path is None:
            file_path = f"knee_detection_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"

        results_data = []
        method_names = {
            'Kneedle': 'Kneedle Method',
            'Bacon_Watts': 'Bacon-Watts Method',
            'Structural_Change': 'Structural Change Detection',
            'Tangent_ratio': 'Tangent-ratio Method',
            'Bisector': 'Bisector Method'
        }

        for method, result in self.results.items():
            knee = result['knee']
            method_name = method_names.get(method, method)

            if knee is not None:
                knee_idx = np.argmin(np.abs(self.cycles - knee))
                capacity_at_knee = self.capacity[knee_idx]

                # 基本信息
                row_data = {
                    'Method': method_name,
                    'Knee_Cycle': knee,
                    'Capacity_at_Knee': capacity_at_knee,
                    'Status': 'Success'
                }

                # 为不同方法添加特定信息
                if method == 'Structural_Change' and 'statistics' in result and result['statistics']:
                    stats = result['statistics']
                    row_data.update({
                        'F_Statistic': stats['f_statistic'],
                        'P_Value': stats['p_value'],
                        'Significance': 'Significant' if stats['is_significant'] else 'Not Significant'
                    })
                elif method == 'Bacon_Watts' and 'model_info' in result and result['model_info']:
                    model = result['model_info']['best_model']
                    row_data.update({
                        'R_Squared': model['r_squared'],
                        'Left_Slope': model['left_slope'],
                        'Right_Slope': model['right_slope']
                    })

                results_data.append(row_data)
            else:
                results_data.append({
                    'Method': method_name,
                    'Knee_Cycle': None,
                    'Capacity_at_Knee': None,
                    'Status': 'Failed'
                })

        # 添加统计信息
        valid_knees = [result['knee'] for result in self.results.values() if result['knee'] is not None]
        if len(valid_knees) > 0:
            mean_knee = np.mean(valid_knees)
            std_knee = np.std(valid_knees)

            results_data.append({
                'Method': 'Statistics',
                'Knee_Cycle': f'Mean: {mean_knee:.2f} ± {std_knee:.2f}',
                'Capacity_at_Knee': f'Range: {min(valid_knees):.1f} - {max(valid_knees):.1f}',
                'Status': f'Success Rate: {len(valid_knees)}/5'
            })

        results_df = pd.DataFrame(results_data)

        try:
            results_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            print(f"结果已导出到: {file_path}")
            return True
        except Exception as e:
            print(f"导出结果失败: {e}")
            return False


def analyze_incomplete_data_effect(cycles, capacity, data_source):
    """分析不完整数据对拐点检测精度的影响"""
    print("\n" + "=" * 80)
    print("不完整数据对检测精度的影响分析")
    print("=" * 80)

    # 完整数据检测作为基准
    detector_full = BatteryKneeDetectionComplete(cycles, capacity, f"{data_source} (Complete)")
    results_full = detector_full.detect_all_knees()

    # 测试不同的数据完整度
    completeness_levels = [0.5, 0.6, 0.7, 0.8, 0.9]

    print(f"{'Completeness':<12} {'Kneedle':<8} {'B-W':<8} {'Struct':<8} {'Tangent':<8} {'Bisect':<8}")
    print("-" * 80)

    baseline_knees = [results_full[method]['knee'] for method in
                      ['Kneedle', 'Bacon_Watts', 'Structural_Change', 'Tangent_ratio', 'Bisector']]

    print(f"{'Complete':<12}", end='')
    for knee in baseline_knees:
        print(f"{knee if knee else 'N/A':<8.0f}", end='')
    print()

    for completeness in completeness_levels:
        n_points = int(len(cycles) * completeness)
        partial_cycles = cycles[:n_points]
        partial_capacity = capacity[:n_points]

        detector_partial = BatteryKneeDetectionComplete(partial_cycles, partial_capacity,
                                                        f"{data_source} ({completeness:.0%})")
        results_partial = detector_partial.detect_all_knees()

        print(f"{completeness:<12.1%}", end='')
        partial_knees = [results_partial[method]['knee'] for method in
                         ['Kneedle', 'Bacon_Watts', 'Structural_Change', 'Tangent_ratio', 'Bisector']]

        for knee in partial_knees:
            print(f"{knee if knee else 'N/A':<8.0f}", end='')
        print()

    print("-" * 80)
    print("Note: B-W=Bacon-Watts, Struct=Structural Change, N/A=No knee detected")


def data_preview_gui(df):
    """数据预览GUI"""
    preview_window = tk.Toplevel()
    preview_window.title("Data Preview")
    preview_window.geometry("800x600")

    # 创建框架
    frame = ttk.Frame(preview_window)
    frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    # 数据信息
    info_label = ttk.Label(frame, text=f"Data Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    info_label.pack(anchor=tk.W, pady=(0, 10))

    # 创建Treeview来显示数据
    tree = ttk.Treeview(frame)
    tree.pack(fill=tk.BOTH, expand=True)

    # 设置列
    tree['columns'] = list(df.columns)
    tree['show'] = 'headings'

    # 设置列标题
    for col in df.columns:
        tree.heading(col, text=col)
        tree.column(col, width=100)

    # 插入数据（只显示前100行）
    for index, row in df.head(100).iterrows():
        tree.insert('', tk.END, values=list(row))

    # 滚动条
    scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # 关闭按钮
    close_btn = ttk.Button(frame, text="Close Preview", command=preview_window.destroy)
    close_btn.pack(pady=(10, 0))


def main():
    """主函数"""
    print("电池容量衰减拐点检测系统")
    print("=" * 50)

    try:
        # 选择CSV文件
        print("请选择电池数据CSV文件...")
        file_path = BatteryDataLoader.select_csv_file()

        if not file_path:
            print("未选择文件，程序退出。")
            return

        # 加载数据
        print(f"\n正在加载文件: {os.path.basename(file_path)}")
        cycles, capacity_retention, df = BatteryDataLoader.load_battery_data(file_path)

        # 数据预览选项
        root = tk.Tk()
        root.withdraw()
        show_preview = messagebox.askyesno("数据预览", "是否要预览加载的数据？")
        if show_preview:
            data_preview_gui(df)
            root.mainloop()
        else:
            root.destroy()

        # 创建检测器
        data_source = os.path.basename(file_path)
        detector = BatteryKneeDetectionComplete(cycles, capacity_retention, data_source)

        # 执行所有检测方法
        print(f"\n开始分析数据...")
        results = detector.detect_all_knees()

        # 打印对比表
        detector.print_comparison_table()

        # 保存结果选项
        root = tk.Tk()
        root.withdraw()
        save_results = messagebox.askyesno("保存结果", "是否要保存检测结果和图片？")
        root.destroy()

        csv_path = None
        plot_path = None

        if save_results:
            root = tk.Tk()
            root.withdraw()

            save_option = messagebox.askyesnocancel(
                "保存选项",
                "是否要保存分析结果？\n\n点击'是'：保存CSV和图片到同一目录\n点击'否'：仅显示结果，不保存\n点击'取消'：分别选择保存路径"
            )
            root.destroy()

            if save_option is True:  # 保存到同一目录
                root = tk.Tk()
                root.withdraw()
                save_dir = filedialog.askdirectory(
                    title="选择保存目录",
                    initialdir=os.path.dirname(file_path)
                )
                root.destroy()

                if save_dir:
                    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
                    base_name = os.path.splitext(os.path.basename(file_path))[0]

                    csv_path = os.path.join(save_dir, f"{base_name}_results_{timestamp}.csv")
                    plot_path = os.path.join(save_dir, f"{base_name}_plot_{timestamp}.png")

                    print(f"\n保存目录: {save_dir}")
                    print(f"CSV文件: {os.path.basename(csv_path)}")
                    print(f"图片文件: {os.path.basename(plot_path)}")

            elif save_option is None:  # 分别选择路径
                root = tk.Tk()
                root.withdraw()
                save_csv = messagebox.askyesno("保存CSV", "是否要保存CSV结果文件？")
                if save_csv:
                    csv_path = filedialog.asksaveasfilename(
                        title="保存CSV结果文件",
                        defaultextension=".csv",
                        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                        initialdir=os.path.dirname(file_path)
                    )

                save_plot = messagebox.askyesno("保存图片", "是否要保存结果图片？")
                if save_plot:
                    plot_path = filedialog.asksaveasfilename(
                        title="保存结果图片",
                        defaultextension=".png",
                        filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")],
                        initialdir=os.path.dirname(file_path)
                    )
                root.destroy()

            # 导出结果
            if csv_path:
                success = detector.export_results(csv_path)
                if not success:
                    csv_path = None

        # 绘制综合结果
        print("\n正在生成可视化结果...")
        detected_knees = detector.plot_comprehensive_results(plot_path)

        # 分析不完整数据的影响
        if len(cycles) > 50:
            print("\n分析不完整数据对检测精度的影响...")
            analyze_incomplete_data_effect(cycles, capacity_retention, data_source)
        else:
            print("\n数据点数太少，跳过不完整数据影响分析。")

        print(f"\n分析完成！共检测到 {len([k for k in detected_knees if k is not None])} 个拐点。")

    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("错误", f"程序执行出错:\n{str(e)}")
        root.destroy()


if __name__ == "__main__":
    main()