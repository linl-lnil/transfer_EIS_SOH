import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
import pandas as pd
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import glob
from datetime import datetime
import threading
import traceback
import warnings

# 忽略警告
warnings.filterwarnings("ignore")


class LINKKValidator:
    """线性Kramers-Kronig关系验证器类，基于Schönleber等人的方法"""

    def __init__(self, max_n=50, c_switch='on', c=0.8):
        """
        初始化LINKK验证器

        参数:
        max_n: 最大RC元件数量
        c_switch: 是否包含低频串联电容器，'on'或'off'
        c: 欠拟合/过拟合因子阈值，0到1之间
        """
        self.max_n = max_n
        self.c_switch = c_switch
        self.c = c

    def validate(self, freq, z_real, z_imag):
        """
        执行线性KK验证

        参数:
        freq: 频率数组 (Hz)
        z_real: 阻抗实部
        z_imag: 阻抗虚部

        返回:
        验证结果字典
        """
        # 合并为复数阻抗
        z = z_real + 1j * z_imag

        # 计算时间常数范围
        tau_l = 1 / (2 * np.pi * np.max(freq))
        tau_h = 1 / (2 * np.pi * np.min(freq))

        best_result = None
        final_n = 0

        # 尝试不同数量的RC元件，直到找到最佳拟合
        for n in range(1, self.max_n + 1):
            # 对数等间距分布时间常数
            tau = np.logspace(np.log10(tau_l), np.log10(tau_h), n)

            # 拟合KK模型
            result = self._fit_kk(freq, z, tau, self.c_switch)

            # 检查是否满足拟合标准
            if result['mu'] <= self.c:
                best_result = result
                final_n = n
                break

            # 如果已是最大数量，则使用最后一次拟合结果
            if n == self.max_n:
                best_result = result
                final_n = n

        # 添加额外信息到结果
        best_result['n'] = final_n

        # 计算χ²值和残差百分比
        chi_squared = np.mean(np.abs(best_result['residuals']) ** 2)
        best_result['chi_squared'] = chi_squared

        # 判断符合KK关系的程度
        if chi_squared < 1e-4:
            quality = "Excellent - Data fully complies with K-K relations"
        elif chi_squared < 1e-3:
            quality = "Good - Data generally complies with K-K relations"
        elif chi_squared < 1e-2:
            quality = "Acceptable - Data acceptably complies with K-K relations"
        else:
            quality = "Poor - Data may have non-linearity, instability or non-causality issues"

        best_result['quality'] = quality

        # 计算残差在±5%范围内的百分比
        residuals_percent = best_result['residuals'] * 100  # 转换为百分比
        in_range = np.logical_and(
            np.abs(np.real(residuals_percent)) < 5,
            np.abs(np.imag(residuals_percent)) < 5
        )
        percentage_in_range = 100 * np.sum(in_range) / len(in_range)
        best_result['percentage_in_range'] = percentage_in_range

        # 提取拟合的实部和虚部
        z_model = best_result['z_model']
        best_result['z_fit_real'] = np.real(z_model)
        best_result['z_fit_imag'] = np.imag(z_model)

        # 计算残差的实部和虚部（百分比）
        best_result['rel_res_real'] = np.real(residuals_percent)
        best_result['rel_res_imag'] = np.imag(residuals_percent)

        return best_result

    def _fit_kk(self, freq, z, tau, c_switch):
        """
        使用给定的时间常数拟合KK模型

        参数:
        freq: 频率数组
        z: 复数阻抗数组
        tau: 时间常数数组
        c_switch: 是否包含串联电容

        返回:
        拟合结果字典
        """
        # 确保数据形状正确
        freq = np.asarray(freq).flatten()  # 确保是一维数组
        z = np.asarray(z).flatten()  # 确保是一维数组
        tau = np.asarray(tau).flatten()  # 确保是一维数组

        # 计算阻抗幅值和角频率
        mag_z = np.abs(z)
        omega = 2 * np.pi * freq
        s = 1j * omega

        # RC元件数量
        m = len(tau)

        # 计算系数矩阵
        # 为每个频率和每个tau创建一个系数
        coeff_rn = np.zeros((len(freq), m), dtype=complex)
        for i in range(len(freq)):
            for j in range(m):
                coeff_rn[i, j] = 1 / (1 + s[i] * tau[j])

        # 构建测量向量
        y = np.concatenate([np.real(z) / mag_z, np.imag(z) / mag_z])

        # 构建测量矩阵，列对应电路模型中的元素
        if c_switch == 'on':
            # 包含R0, L0, 1/C0和R1...RM
            h_real_z = np.zeros((len(freq), 3 + m))
            h_imag_z = np.zeros((len(freq), 3 + m))

            h_real_z[:, 0] = 1  # R0
            h_imag_z[:, 0] = 0

            h_real_z[:, 1] = 0  # L0
            h_imag_z[:, 1] = omega

            h_real_z[:, 2] = 0  # 1/C0
            h_imag_z[:, 2] = -1 / omega

            # R1...RM
            for i in range(m):
                h_real_z[:, 3 + i] = np.real(coeff_rn[:, i])
                h_imag_z[:, 3 + i] = np.imag(coeff_rn[:, i])
        else:
            # 包含R0, L0和R1...RM
            h_real_z = np.zeros((len(freq), 2 + m))
            h_imag_z = np.zeros((len(freq), 2 + m))

            h_real_z[:, 0] = 1  # R0
            h_imag_z[:, 0] = 0

            h_real_z[:, 1] = 0  # L0
            h_imag_z[:, 1] = omega

            # R1...RM
            for i in range(m):
                h_real_z[:, 2 + i] = np.real(coeff_rn[:, i])
                h_imag_z[:, 2 + i] = np.imag(coeff_rn[:, i])

        # 合并矩阵
        h = np.vstack([h_real_z / mag_z[:, np.newaxis], h_imag_z / mag_z[:, np.newaxis]])

        # 使用最小二乘回归找到参数向量
        try:
            x, residuals, rank, s_values = np.linalg.lstsq(h, y, rcond=None)
        except np.linalg.LinAlgError:
            # 如果遇到奇异矩阵，使用伪逆
            h_pinv = np.linalg.pinv(h)
            x = h_pinv @ y

        # 计算模型预测的阻抗
        if c_switch == 'on':
            r0 = x[0]
            l0 = x[1]
            c0_inv = x[2]
            rn = x[3:]

            z_model = np.zeros_like(z, dtype=complex)
            for i in range(len(freq)):
                z_model[i] = r0 + s[i] * l0 + c0_inv / s[i]
                for j in range(m):
                    z_model[i] += rn[j] * coeff_rn[i, j]

            elements = {
                'R0': float(r0),
                'L0': float(l0),
                'C0inv': float(c0_inv),
                'Rn': rn
            }
        else:
            r0 = x[0]
            l0 = x[1]
            rn = x[2:]

            z_model = np.zeros_like(z, dtype=complex)
            for i in range(len(freq)):
                z_model[i] = r0 + s[i] * l0
                for j in range(m):
                    z_model[i] += rn[j] * coeff_rn[i, j]

            elements = {
                'R0': float(r0),
                'L0': float(l0),
                'Rn': rn
            }

        # 计算欠拟合/过拟合因子和复数残差
        rn = elements['Rn']
        pos_sum = np.sum(np.abs(rn[rn >= 0]))
        neg_sum = np.sum(np.abs(rn[rn < 0]))

        if pos_sum > 0:
            mu = 1 - neg_sum / pos_sum
        else:
            mu = 1

        # 确保mu在有效范围内
        if np.isnan(mu) or mu < 0:
            mu = 1

        # 计算归一化残差
        residuals = (z_model - z) / np.abs(z)

        # 返回结果
        return {
            'f': freq,
            'z_exp': z,
            'z_model': z_model,
            'elements': elements,
            'residuals': residuals,
            'mu': float(mu)
        }

class DataLoader:
    """数据加载类"""

    @staticmethod
    def load_data(file_path, delimiter=','):
        """加载EIS数据文件"""

        # 尝试不同的编码和分隔符读取文件
        try:
            data = pd.read_csv(file_path, delimiter=delimiter)
        except Exception:
            try:
                data = pd.read_csv(file_path, delimiter=delimiter, encoding='utf-8')
            except Exception:
                try:
                    data = pd.read_csv(file_path, delimiter=delimiter, encoding='gbk')
                except Exception:
                    try:
                        # 尝试自动推断分隔符
                        data = pd.read_csv(file_path, sep=None, engine='python')
                    except Exception as e:
                        raise ValueError(f"Could not read data file: {str(e)}")

        # 检查数据是否存在
        if data.empty:
            raise ValueError("Data file is empty")

        # 尝试识别频率、实部和虚部列
        freq_col, real_col, imag_col = DataLoader.identify_columns(data)

        # 提取数据
        freq = pd.to_numeric(data[freq_col], errors='coerce').fillna(0).values
        z_real = pd.to_numeric(data[real_col], errors='coerce').fillna(0).values
        z_imag = pd.to_numeric(data[imag_col], errors='coerce').fillna(0).values

        # 确保虚部为负值（如果原始数据为正值）
        if np.mean(z_imag) > 0:
            z_imag = -z_imag

        # 验证数据有效性
        if len(freq) == 0 or len(z_real) == 0 or len(z_imag) == 0:
            raise ValueError("Empty data arrays detected")

        if np.all(freq == 0) or np.all(z_real == 0):
            raise ValueError("Invalid data: frequency or real impedance contains all zeros")

        return freq, z_real, z_imag

    @staticmethod
    def identify_columns(data):
        """尝试识别数据中的频率、实部和虚部列"""

        freq_col = None
        real_col = None
        imag_col = None

        # 检查列名
        for col in data.columns:
            col_lower = str(col).lower()
            # 识别频率列
            if any(term in col_lower for term in ['freq', 'f ', 'f,', 'hz', 'omega']):
                freq_col = col
            # 识别实部列
            elif any(term in col_lower for term in ['real', "z'", 'zre', 'z_re', 'z re', 'zreal']):
                real_col = col
            # 识别虚部列
            elif any(term in col_lower for term in ['imag', "z''", 'zim', 'z_im', 'z im', 'zimag']):
                imag_col = col

        # 如果无法识别列，则使用默认顺序
        if freq_col is None or real_col is None or imag_col is None:
            cols = data.columns.tolist()
            if len(cols) >= 3:
                freq_col = cols[0]
                real_col = cols[1]
                imag_col = cols[2]
            else:
                raise ValueError("Cannot identify required columns in data file")

        return freq_col, real_col, imag_col


class ResultVisualizer:
    """结果可视化类"""

    @staticmethod
    def create_plots(freq, z_real, z_imag, result, file_name, save_path):
        """创建结果图表"""

        z_fit_real = result['z_fit_real']
        z_fit_imag = result['z_fit_imag']
        rel_res_real = result['rel_res_real']
        rel_res_imag = result['rel_res_imag']
        chi_squared = result['chi_squared']

        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        # 子图1: Nyquist图
        axes[0, 0].plot(z_real, -z_imag, 'o', label='Measured Data')
        axes[0, 0].plot(z_fit_real, -z_fit_imag, '-', label='K-K Fit')
        axes[0, 0].set_xlabel("Real(Ω)")
        axes[0, 0].set_ylabel("-Imag(Ω)")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 子图2: 残差图
        axes[0, 1].semilogx(freq, rel_res_real, 'o', label="Real(%)")
        axes[0, 1].semilogx(freq, rel_res_imag, 'o', label="Imag(%)")
        axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 1].axhline(y=5, color='r', linestyle='--', alpha=0.3)
        axes[0, 1].axhline(y=-5, color='r', linestyle='--', alpha=0.3)
        axes[0, 1].set_xlabel("f(Hz)")
        axes[0, 1].set_ylabel("Residuals(%)")
        axes[0, 1].set_title(f"(Z_fit-Z_exp)/|Z| (χ² = {chi_squared:.6f})")
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # 子图3: Bode图 - 虚部
        axes[1, 0].semilogx(freq, -z_imag, 'o', label="-Imag(exp)")
        axes[1, 0].semilogx(freq, -z_fit_imag, '-', label="-Imag(KK-fit)")
        axes[1, 0].set_xlabel("f(Hz)")
        axes[1, 0].set_ylabel("-Imag(Ω)")
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # 子图4: Bode图 - 实部
        axes[1, 1].semilogx(freq, z_real, 'o', label="Real(exp)")
        axes[1, 1].semilogx(freq, z_fit_real, '-', label="Real(KK-fit)")
        axes[1, 1].set_xlabel("f(Hz)")
        axes[1, 1].set_ylabel("Real(Ω)")
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        # 标题
        plt.suptitle(
            f"Kramers-Kronig Validation: {os.path.basename(file_name)}\nN={result['n']} RC elements, mu={result['mu']:.4f}",
            fontsize=14)

        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)


class KKValidationApp:
    """KK验证应用程序主类"""

    def __init__(self, master):
        self.master = master
        master.title("EIS Kramers-Kronig Validation Tool")
        master.geometry("700x500")

        # 初始化变量
        self.data_files = []
        self.output_dir = ""
        self.processing = False
        self.max_n = 20
        self.c_switch = 'on'
        self.c_threshold = 0.8
        self.data_delimiter = ','

        # 创建界面
        self.create_widgets()

    def create_widgets(self):
        # 使用更现代的ttk样式
        style = ttk.Style()
        style.configure('TButton', font=('Arial', 10))
        style.configure('TLabel', font=('Arial', 10))
        style.configure('TFrame', background='#f0f0f0')
        style.configure('TLabelframe', background='#f0f0f0')
        style.configure('TLabelframe.Label', font=('Arial', 10, 'bold'))

        # 主框架
        main_frame = ttk.Frame(self.master, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 文件选择框架
        file_frame = ttk.LabelFrame(main_frame, text="Data File Selection", padding=10)
        file_frame.pack(fill=tk.X, pady=5)

        self.file_label = ttk.Label(file_frame, text="No files selected", width=50)
        self.file_label.grid(row=0, column=0, padx=5, pady=5, sticky='w')

        self.select_files_btn = ttk.Button(file_frame, text="Select Files", command=self.select_files)
        self.select_files_btn.grid(row=0, column=1, padx=5, pady=5)

        self.select_folder_btn = ttk.Button(file_frame, text="Select Folder", command=self.select_folder)
        self.select_folder_btn.grid(row=0, column=2, padx=5, pady=5)

        # 输出目录框架
        output_frame = ttk.LabelFrame(main_frame, text="Output Settings", padding=10)
        output_frame.pack(fill=tk.X, pady=5)

        self.output_label = ttk.Label(output_frame, text="No output directory selected", width=50)
        self.output_label.grid(row=0, column=0, padx=5, pady=5, sticky='w')

        self.select_output_btn = ttk.Button(output_frame, text="Select Output Directory",
                                            command=self.select_output_dir)
        self.select_output_btn.grid(row=0, column=1, padx=5, pady=5, columnspan=2)

        # 参数设置框架
        param_frame = ttk.LabelFrame(main_frame, text="Parameter Settings", padding=10)
        param_frame.pack(fill=tk.X, pady=5)

        # 最大RC元件数量
        ttk.Label(param_frame, text="Max RC Elements:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.max_n_var = tk.StringVar(value="20")
        self.max_n_entry = ttk.Entry(param_frame, textvariable=self.max_n_var, width=5)
        self.max_n_entry.grid(row=0, column=1, padx=5, pady=5, sticky='w')

        # 低频电容开关
        ttk.Label(param_frame, text="Include C0:").grid(row=0, column=2, padx=5, pady=5, sticky='w')
        self.c_switch_var = tk.StringVar(value="on")
        self.c_switch_menu = ttk.Combobox(param_frame, textvariable=self.c_switch_var,
                                          values=['on', 'off'], width=5)
        self.c_switch_menu.grid(row=0, column=3, padx=5, pady=5, sticky='w')

        # mu阈值
        ttk.Label(param_frame, text="μ Threshold:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
        self.c_threshold_var = tk.StringVar(value="0.8")
        self.c_threshold_entry = ttk.Entry(param_frame, textvariable=self.c_threshold_var, width=5)
        self.c_threshold_entry.grid(row=1, column=1, padx=5, pady=5, sticky='w')

        # 数据分隔符
        ttk.Label(param_frame, text="Data Delimiter:").grid(row=1, column=2, padx=5, pady=5, sticky='w')
        self.delimiter_var = tk.StringVar(value=",")
        self.delimiter_options = [',', ';', '\t', ' ']
        self.delimiter_menu = ttk.Combobox(param_frame, textvariable=self.delimiter_var,
                                           values=self.delimiter_options, width=5)
        self.delimiter_menu.grid(row=1, column=3, padx=5, pady=5, sticky='w')

        # 执行按钮
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)

        self.run_btn = ttk.Button(button_frame, text="Start Batch Validation",
                                  command=self.start_processing)
        self.run_btn.pack(pady=5)

        # 日志区域
        log_frame = ttk.LabelFrame(main_frame, text="Processing Log", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.log_text = tk.Text(log_frame, height=10, width=80)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)

        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(main_frame, orient=tk.HORIZONTAL,
                                            length=650, mode='determinate',
                                            variable=self.progress_var)
        ttk.Label(main_frame, text="Progress:").pack(anchor='w', padx=5)
        self.progress_bar.pack(fill=tk.X, pady=5, padx=5)

    def select_files(self):
        filetypes = [("CSV files", "*.csv"), ("TXT files", "*.txt"), ("All files", "*.*")]
        files = filedialog.askopenfilenames(title="Select EIS Data Files", filetypes=filetypes)
        if files:
            self.data_files = list(files)
            if len(self.data_files) > 1:
                self.file_label.config(text=f"Selected {len(self.data_files)} files")
            else:
                self.file_label.config(text=os.path.basename(self.data_files[0]))
            self.log_message(f"Selected {len(self.data_files)} files for processing")

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select Folder with EIS Data")
        if folder:
            # 搜索文件夹中的CSV和TXT文件
            csv_files = glob.glob(os.path.join(folder, "*.csv"))
            txt_files = glob.glob(os.path.join(folder, "*.txt"))
            self.data_files = csv_files + txt_files
            if self.data_files:
                self.file_label.config(
                    text=f"Selected folder: {os.path.basename(folder)} ({len(self.data_files)} files)")
                self.log_message(f"Found {len(self.data_files)} data files in folder '{folder}'")
            else:
                messagebox.showwarning("Warning", f"No CSV or TXT files found in the selected folder")
                self.file_label.config(text="No files selected")

    def select_output_dir(self):
        output_dir = filedialog.askdirectory(title="Select Output Directory")
        if output_dir:
            self.output_dir = output_dir
            self.output_label.config(text=self.output_dir)
            self.log_message(f"Output directory set to: {self.output_dir}")

    def log_message(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
        # 确保GUI更新
        self.master.update_idletasks()

    def start_processing(self):
        if not self.data_files:
            messagebox.showwarning("Warning", "Please select data files first")
            return

        if not self.output_dir:
            messagebox.showwarning("Warning", "Please select output directory first")
            return

        try:
            # 验证并获取参数
            self.max_n = int(self.max_n_var.get())
            if self.max_n <= 0 or self.max_n > 100:
                raise ValueError("Max RC elements must be between 1 and 100")

            self.c_switch = self.c_switch_var.get()
            if self.c_switch not in ['on', 'off']:
                raise ValueError("Include C0 must be 'on' or 'off'")

            self.c_threshold = float(self.c_threshold_var.get())
            if self.c_threshold < 0 or self.c_threshold > 1:
                raise ValueError("μ threshold must be between 0 and 1")

            self.data_delimiter = self.delimiter_var.get()
            if self.data_delimiter == '\\t':
                self.data_delimiter = '\t'

        except ValueError as e:
            messagebox.showerror("Error", f"Parameter setting error: {str(e)}")
            return

        # 创建结果目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.result_dir = os.path.join(self.output_dir, f"KK_Results_{timestamp}")
        os.makedirs(self.result_dir, exist_ok=True)

        # 禁用按钮
        self.disable_buttons()

        # 启动处理线程
        self.processing = True
        threading.Thread(target=self.process_files, daemon=True).start()

    def disable_buttons(self):
        self.select_files_btn.config(state=tk.DISABLED)
        self.select_folder_btn.config(state=tk.DISABLED)
        self.select_output_btn.config(state=tk.DISABLED)
        self.run_btn.config(state=tk.DISABLED)
        self.max_n_entry.config(state=tk.DISABLED)
        self.c_switch_menu.config(state=tk.DISABLED)
        self.c_threshold_entry.config(state=tk.DISABLED)
        self.delimiter_menu.config(state=tk.DISABLED)

    def enable_buttons(self):
        self.select_files_btn.config(state=tk.NORMAL)
        self.select_folder_btn.config(state=tk.NORMAL)
        self.select_output_btn.config(state=tk.NORMAL)
        self.run_btn.config(state=tk.NORMAL)
        self.max_n_entry.config(state=tk.NORMAL)
        self.c_switch_menu.config(state=tk.NORMAL)
        self.c_threshold_entry.config(state=tk.NORMAL)
        self.delimiter_menu.config(state=tk.NORMAL)

    def process_files(self):
        """批量处理文件"""

        self.log_message(f"Starting batch KK validation with max {self.max_n} RC elements")
        self.log_message(f"Include C0: {self.c_switch}, μ threshold: {self.c_threshold}")
        self.log_message(f"Results will be saved to: {self.result_dir}")

        # 创建汇总结果文件
        summary_file = os.path.join(self.result_dir, "kk_summary_results.csv")
        with open(summary_file, 'w', encoding='utf-8-sig') as f:
            f.write("Filename,N,Chi-Squared,μ,KK Compliance,Percentage of Residuals within ±5%\n")

        # 创建验证器实例
        validator = LINKKValidator(max_n=self.max_n, c_switch=self.c_switch, c=self.c_threshold)

        # 处理每个文件
        total_files = len(self.data_files)
        successful_files = 0
        failed_files = 0
        all_results = []

        for i, file_path in enumerate(self.data_files):
            if not self.processing:
                break

            file_name = os.path.basename(file_path)
            self.log_message(f"Processing file ({i + 1}/{total_files}): {file_name}")

            try:
                # 更新进度条
                progress = (i / total_files) * 100
                self.progress_var.set(progress)
                self.master.update_idletasks()

                # 加载数据
                freq, z_real, z_imag = DataLoader.load_data(file_path, self.data_delimiter)
                self.log_message(f"  Data loaded: {len(freq)} frequency points")

                # 执行KK验证
                result = validator.validate(freq, z_real, z_imag)
                chi_squared = result['chi_squared']
                quality = result['quality']
                percentage_in_range = result['percentage_in_range']
                n_used = result['n']
                mu = result['mu']

                self.log_message(f"  Using {n_used} RC elements, μ = {mu:.4f}")
                self.log_message(f"  Chi-Squared: {chi_squared:.6f}")
                self.log_message(f"  Assessment: {quality}")

                # 创建结果文件名
                base_name = os.path.splitext(file_name)[0]
                result_file_base = os.path.join(self.result_dir, f"kk_test_{base_name}")

                # 绘制结果图表
                ResultVisualizer.create_plots(
                    freq, z_real, z_imag, result,
                    file_name, f"{result_file_base}.png"
                )

                # 保存结果数据
                result_data = pd.DataFrame({
                    'frequency': freq,
                    'z_real_measured': z_real,
                    'z_imag_measured': z_imag,
                    'z_real_fitted': result['z_fit_real'],
                    'z_imag_fitted': result['z_fit_imag'],
                    'residual_real_percent': result['rel_res_real'],
                    'residual_imag_percent': result['rel_res_imag']
                })
                result_data.to_csv(f"{result_file_base}_data.csv", index=False, encoding='utf-8')

                # 写入汇总结果
                with open(summary_file, 'a', encoding='utf-8') as f:
                    f.write(f"{file_name},{n_used},{chi_squared:.6f},{mu:.4f},{quality},{percentage_in_range:.2f}\n")

                # 保存详细报告
                with open(f"{result_file_base}_report.txt", 'w', encoding='utf-8') as f:
                    f.write(f"KK Validation Results Report - {file_name}\n")
                    f.write("=" * 60 + "\n")
                    f.write(f"Validation Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"Number of RC Elements Used: {n_used} (max: {self.max_n})\n")
                    f.write(f"μ Factor: {mu:.4f} (threshold: {self.c_threshold})\n\n")
                    f.write(f"Chi-Squared Value: {chi_squared:.6f}\n")
                    f.write(f"KK Validation Result: {quality}\n")
                    f.write(f"Percentage of Residuals within ±5% Range: {percentage_in_range:.2f}%\n\n")

                    # 输出电路元件值
                    f.write("Circuit Element Values:\n")
                    f.write(f"R0: {result['elements']['R0']:.6e} Ω\n")
                    f.write(f"L0: {result['elements']['L0']:.6e} H\n")

                    if self.c_switch == 'on':
                        f.write(f"C0: {1 / result['elements']['C0inv']:.6e} F\n")

                    f.write("\nRC Element Values:\n")
                    for j, r in enumerate(result['elements']['Rn']):
                        f.write(f"R{j + 1}: {r:.6e} Ω\n")

                    if chi_squared > 1e-2:
                        f.write("\nWarning Notes:\n")
                        f.write("1. Data may exhibit non-linearity, instability or non-causality issues\n")
                        f.write("2. Consider checking measurement conditions to ensure system stability\n")
                        f.write("3. You may need to increase the maximum number of RC elements\n")

                # 记录结果
                all_results.append({
                    'filename': file_name,
                    'n': n_used,
                    'chi2': chi_squared,
                    'mu': mu,
                    'quality': quality,
                    'percentage_in_range': percentage_in_range
                })

                self.log_message(f"  Results saved successfully")
                successful_files += 1

            except Exception as e:
                self.log_message(f"Error processing file {file_name}: {str(e)}")
                # 记录详细错误信息
                error_details = traceback.format_exc()
                error_file = os.path.join(self.result_dir, f"error_{base_name}.txt")
                with open(error_file, 'w', encoding='utf-8') as f:
                    f.write(f"Error processing file: {file_name}\n")
                    f.write("=" * 60 + "\n")
                    f.write(f"Error message: {str(e)}\n\n")
                    f.write("Detailed traceback:\n")
                    f.write(error_details)
                failed_files += 1

        # 使用pandas创建一个额外的汇总文件
        if all_results:
            try:
                df_summary = pd.DataFrame(all_results)
                df_summary.to_csv(os.path.join(self.result_dir, "kk_summary_results_full.csv"),
                                  index=False, encoding='utf-8')
            except Exception as e:
                self.log_message(f"Error creating summary file: {str(e)}")

        # 重新启用按钮并显示完成消息
        self.master.after(0, self.enable_buttons)
        self.progress_var.set(100)

        completion_message = (f"Batch KK validation completed!\n"
                              f"Successful: {successful_files}, Failed: {failed_files}\n"
                              f"Results saved to: {self.result_dir}")

        self.log_message("Batch KK validation completed!")
        self.log_message(f"Successful: {successful_files}, Failed: {failed_files}")

        messagebox.showinfo("Complete", completion_message)
        self.processing = False

    def stop_processing(self):
        if self.processing:
            self.processing = False
            self.log_message("Stopping processing...")


if __name__ == "__main__":
    try:
        # 创建主窗口
        root = tk.Tk()
        app = KKValidationApp(root)


        # 窗口关闭处理
        def on_closing():
            if app.processing:
                if messagebox.askyesno("Confirm Exit", "Processing is in progress. Are you sure you want to exit?"):
                    app.stop_processing()
                    root.destroy()
            else:
                root.destroy()


        root.protocol("WM_DELETE_WINDOW", on_closing)
        root.mainloop()
    except Exception as e:
        error_details = traceback.format_exc()
        messagebox.showerror("Error", f"Application error: {str(e)}\n\nDetails:\n{error_details}")