import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tkinter import Tk, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import ttk, messagebox

class EISVisualizer:
    def __init__(self, root):
        self.root = root
        self.root.title("EIS Visualization Tool")
        self.root.geometry("1000x750")

        # 全局设置Matplotlib样式 - 添加这段代码
        plt.rcParams.update({
            'font.family': 'Arial',
            'font.weight': 'bold',
            'axes.titlesize': 14,  # 标题大小
            'axes.labelsize': 12,  # 坐标轴标签大小
            'xtick.labelsize': 10,  # X轴刻度标签大小
            'ytick.labelsize': 10,  # Y轴刻度标签大小
            'axes.titleweight': 'bold',  # 标题加粗
            'axes.labelweight': 'bold',  # 坐标轴标签加粗
            'figure.titleweight': 'bold',
            'figure.titlesize': 14
        })

        # 存储数据
        self.csv_files = []
        self.current_data = None
        self.plot_type = tk.StringVar(value="Nyquist Plot")
        self.folder_path = None  # 存储当前文件夹路径
        self.save_path = None  # 存储保存图片的文件夹路径

        # 图像格式选项
        self.image_format = tk.StringVar(value="png")
        self.available_formats = ["png", "jpg", "svg", "pdf", "eps"]

        # 用于筛选数据的变量
        self.cell_var = tk.StringVar()
        self.available_cells = []

        # 轴自动缩放选项
        self.auto_scale = tk.BooleanVar(value=True)

        # 创建界面组件
        self.create_widgets()

    def create_widgets(self):
        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 创建控制框架
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # 第一行：文件夹选择
        folder_frame = ttk.Frame(control_frame)
        folder_frame.pack(fill=tk.X, pady=5)

        ttk.Button(folder_frame, text="Select Folder", command=self.select_folder).pack(side=tk.LEFT, padx=5)
        ttk.Button(folder_frame, text="Set Save Location", command=self.select_save_location).pack(side=tk.LEFT, padx=5)

        # 图像格式选择
        ttk.Label(folder_frame, text="Image Format:").pack(side=tk.LEFT, padx=5)
        format_combobox = ttk.Combobox(folder_frame, textvariable=self.image_format,
                                       values=self.available_formats, state="readonly", width=5)
        format_combobox.pack(side=tk.LEFT, padx=5)

        # 自动缩放选项
        ttk.Checkbutton(folder_frame, text="Auto Scale Axes", variable=self.auto_scale,
                        command=self.plot_selected).pack(side=tk.LEFT, padx=10)

        # 保存按钮
        self.save_button = ttk.Button(folder_frame, text="Save Figure", command=self.save_figure, state=tk.DISABLED)
        self.save_button.pack(side=tk.RIGHT, padx=5)

        # 第二行：筛选选项
        filter_frame = ttk.Frame(control_frame)
        filter_frame.pack(fill=tk.X, pady=5)

        # Cell选择
        ttk.Label(filter_frame, text="Cell:").pack(side=tk.LEFT, padx=5)
        self.cell_combobox = ttk.Combobox(filter_frame, textvariable=self.cell_var, state="readonly", width=10)
        self.cell_combobox.pack(side=tk.LEFT, padx=5)
        self.cell_combobox.bind("<<ComboboxSelected>>", self.filter_files)

        # 图表类型选择
        ttk.Label(filter_frame, text="Plot Type:").pack(side=tk.LEFT, padx=5)
        plot_types = ["Nyquist Plot", "Bode Plot", "Integrated EIS"]
        plot_type_combobox = ttk.Combobox(filter_frame, textvariable=self.plot_type,
                                          values=plot_types, state="readonly", width=15)
        plot_type_combobox.pack(side=tk.LEFT, padx=5)
        plot_type_combobox.bind("<<ComboboxSelected>>", self.plot_selected)

        # 第三行：文件列表
        files_frame = ttk.Frame(control_frame)
        files_frame.pack(fill=tk.X, pady=5)

        ttk.Label(files_frame, text="RPT Cycle Data:").pack(side=tk.LEFT, padx=5)
        self.files_listbox = tk.Listbox(files_frame, height=5, selectmode=tk.EXTENDED)
        self.files_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.files_listbox.bind("<<ListboxSelect>>", self.on_file_select)

        # 滚动条
        scrollbar = ttk.Scrollbar(files_frame, orient="vertical", command=self.files_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.files_listbox.configure(yscrollcommand=scrollbar.set)

        # 按钮：绘制选中文件和集成EIS图
        button_frame = ttk.Frame(files_frame)
        button_frame.pack(side=tk.RIGHT)

        ttk.Button(button_frame, text="Plot Selected Files", command=self.plot_selected).pack(side=tk.TOP, padx=5,
                                                                                              pady=2)
        ttk.Button(button_frame, text="Plot All Files", command=self.plot_all_files).pack(side=tk.BOTTOM, padx=5,
                                                                                          pady=2)

        # 创建图表区域
        self.figure = plt.Figure(figsize=(8, 6), dpi=100)  # 4:3 aspect ratio
        self.canvas = FigureCanvasTkAgg(self.figure, master=main_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=5)

        # 添加matplotlib导航工具栏
        self.toolbar_frame = ttk.Frame(main_frame)
        self.toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.toolbar_frame)
        self.toolbar.update()

    def get_color_gradient(self, num_points):
        """创建从紫蓝色(#697FD7)到薄荷绿(#6DFACD)的颜色渐变"""
        colors = []
        # 定义起始和结束颜色的RGB值
        start_color = (0.412, 0.498, 0.843)  # #697FD7
        end_color = (0.427, 0.980, 0.804)  # #6DFACD

        for i in range(num_points):
            # 将index映射到0-1之间
            t = i / max(1, num_points - 1)
            # 线性插值两个颜色
            r = start_color[0] + (end_color[0] - start_color[0]) * t
            g = start_color[1] + (end_color[1] - start_color[1]) * t
            b = start_color[2] + (end_color[2] - start_color[2]) * t
            colors.append((r, g, b))

        return colors

    def get_color_map(self):
        """返回从紫蓝色到薄荷绿的颜色映射"""
        return mcolors.LinearSegmentedColormap.from_list('custom_gradient',
                                                         [(0.412, 0.498, 0.843),  # #697FD7
                                                          (0.427, 0.980, 0.804)])  # #6DFACD

    def select_folder(self):
        folder_path = filedialog.askdirectory(title="Select Folder with CSV Files")
        if folder_path:
            self.folder_path = folder_path  # 保存文件夹路径
            # 获取文件夹中的所有CSV文件
            self.csv_files = [f for f in os.listdir(folder_path)
                              if f.lower().endswith('.csv')]

            if self.csv_files:
                # 显示找到的文件
                print(f"Found {len(self.csv_files)} CSV files:")
                for file in self.csv_files[:10]:  # 只显示前10个文件
                    print(f"  - {file}")
                if len(self.csv_files) > 10:
                    print(f"  ... and {len(self.csv_files) - 10} more files")

                # 提取文件名中的电池单元信息
                self.extract_metadata()
                # 更新下拉菜单
                self.update_comboboxes()
            else:
                self.show_message("No CSV files found in the selected folder")

    def select_save_location(self):
        """选择保存图片的文件夹位置"""
        save_path = filedialog.askdirectory(title="Select Folder to Save Images")
        if save_path:
            self.save_path = save_path
            self.save_button.config(state=tk.NORMAL)
            self.show_message(f"Images will be saved to: {save_path}")

    def save_figure(self):
        """保存当前图片到指定文件夹"""
        if not self.save_path:
            self.select_save_location()
            if not self.save_path:
                return

        try:
            # 生成文件名
            cell = self.cell_var.get()

            if self.plot_type.get() == "Nyquist Plot":
                plot_type = "Nyquist"
            elif self.plot_type.get() == "Bode Plot":
                plot_type = "Bode"
            else:
                plot_type = "Integrated_EIS"

            # 获取选中的RPT值
            selected_indices = self.files_listbox.curselection()
            if not selected_indices:
                rpt_info = "all"
            elif len(selected_indices) == 1:
                # 如果只选了一个文件，提取RPT值
                full_text = self.files_listbox.get(selected_indices[0])
                rpt_match = re.search(r'RPT (\d+)', full_text)
                rpt_info = rpt_match.group(1) if rpt_match else "unknown"
            else:
                # 如果选了多个文件，使用范围
                rpt_info = f"multiple"

            # 构建文件名
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{cell}_{plot_type}_{rpt_info}_{timestamp}.{self.image_format.get()}"
            file_path = os.path.join(self.save_path, filename)

            # 保存图片，强制4:3比例
            self.figure.set_size_inches(8, 6)  # 4:3 aspect ratio
            self.figure.savefig(file_path, dpi=300, bbox_inches='tight')
            self.show_message(f"Figure saved as: {filename}")

        except Exception as e:
            self.show_message(f"Error saving figure: {str(e)}")

    def extract_metadata(self):
        """从文件名中提取电池代码信息"""
        self.available_cells = set()

        # 文件名格式匹配模式: sub511_1.csv
        pattern = r'sub(\d+)_(\d+)\.csv'

        for filename in self.csv_files:
            match = re.match(pattern, filename.lower())
            if match:
                cell_code = match.group(1)  # 511, 521, 531等
                cell_name = f"Cell {cell_code}"

                self.available_cells.add(cell_name)
                print(f"Matched file: {filename} -> {cell_name}")
            else:
                print(f"No match for file: {filename}")

    def update_comboboxes(self):
        """更新下拉菜单选项"""
        self.cell_combobox['values'] = sorted(list(self.available_cells))
        if self.available_cells:
            self.cell_combobox.current(0)

        # 初始筛选
        self.filter_files()

    def filter_files(self, event=None):
        """根据选择的电池代码筛选文件"""
        if not self.csv_files:
            return

        selected_cell = self.cell_var.get()

        if not selected_cell:
            return

        # 清空列表框
        self.files_listbox.delete(0, tk.END)

        # 获取Cell代码
        cell_code = selected_cell.replace("Cell ", "").strip()

        # 用于匹配的模式字符串
        pattern_str = fr'sub{cell_code}_(\d+)\.csv'
        pattern = re.compile(pattern_str, re.IGNORECASE)

        # 调试信息
        print(f"Filter pattern: {pattern_str}")

        # 存储匹配的文件和对应的RPT值
        matched_files = []

        for filename in self.csv_files:
            match = pattern.match(filename.lower())
            if match:
                rpt = int(match.group(1))
                matched_files.append((filename, rpt))
                print(f"Matched file for filter: {filename} (RPT {rpt})")

        # 按RPT值排序
        matched_files.sort(key=lambda x: x[1])

        # 添加到列表框
        for filename, rpt in matched_files:
            self.files_listbox.insert(tk.END, f"RPT {rpt}: {filename}")

        # 自动选择第一个文件并绘制
        if matched_files:
            self.files_listbox.selection_set(0)  # 选中第一个文件
            self.plot_selected()  # 绘制选中的文件
        else:
            print(f"No files matched for {selected_cell}")
            self.show_message(f"No matching files found for {selected_cell}")

    def on_file_select(self, event):
        """当从列表框中选择文件时触发"""
        if not self.files_listbox.curselection():
            return

        # 用户手动选择文件时绘制
        self.plot_selected()

    def plot_all_files(self):
        """绘制所有筛选出的文件"""
        # 选择所有文件
        if self.files_listbox.size() > 0:
            self.files_listbox.selection_set(0, tk.END)
            self.plot_selected()
        else:
            self.show_message("No files available to plot")

    def plot_selected(self, event=None):
        """绘制选中的文件"""
        selected_indices = self.files_listbox.curselection()
        if not selected_indices:
            # 没有选中文件时不显示错误信息，只是返回
            return

        # 获取选中的文件名
        selected_files = []
        for idx in selected_indices:
            full_text = self.files_listbox.get(idx)
            # 从显示文本中提取文件名
            filename = full_text.split(": ")[1]
            selected_files.append(filename)

        # 清除图形
        self.figure.clear()

        # 设置图像比例为4:3
        self.figure.set_size_inches(8, 6)

        # 读取和绘制数据
        if self.plot_type.get() == "Nyquist Plot":
            self.plot_nyquist(selected_files)
        elif self.plot_type.get() == "Bode Plot":
            self.plot_bode(selected_files)
        else:  # Integrated EIS
            self.plot_integrated_eis(selected_files)

    def optimize_axis_limits(self, ax, x_data_list, y_data_list, padding=0.05):
        """优化坐标轴范围，使数据更好地填充图表空间"""
        if not self.auto_scale.get():
            return  # 如果未启用自动缩放，则返回

        # 找出所有数据点的范围
        all_x = np.concatenate(x_data_list)
        all_y = np.concatenate(y_data_list)

        # 计算数据范围
        x_min, x_max = np.min(all_x), np.max(all_x)
        y_min, y_max = np.min(all_y), np.max(all_y)

        # 添加一点点空白边距
        x_range = x_max - x_min
        y_range = y_max - y_min

        # 设置新的轴范围
        ax.set_xlim(x_min - x_range * padding, x_max + x_range * padding)
        ax.set_ylim(y_min - y_range * padding, y_max + y_range * padding)

    def plot_nyquist(self, filenames):
        """绘制奈奎斯特图"""
        ax = self.figure.add_subplot(111)

        # 获取颜色渐变
        num_files = len(filenames)
        colors = self.get_color_gradient(num_files)

        # 存储所有数据点用于后续轴范围优化
        x_data_list = []
        y_data_list = []

        # 提取所有RPT值用于颜色条
        rpt_values = []

        for i, filename in enumerate(filenames):
            try:
                file_path = os.path.join(self.folder_path, filename)
                data = pd.read_csv(file_path)

                # 提取数据列
                real_part = data.iloc[:, 1]  # 第二列：实部
                imag_part = -data.iloc[:, 2]  # 第三列：虚部，负号用于反转

                # 存储数据用于轴范围优化
                x_data_list.append(real_part.values)
                y_data_list.append(imag_part.values)

                # 提取RPT值
                match = re.search(r'_(\d+)\.csv', filename)
                rpt = int(match.group(1)) if match else 0
                rpt_values.append(rpt)

                # 使用自定义颜色渐变
                color = colors[i]

                # 绘制数据 - 不再为每条线添加标签
                ax.plot(real_part, imag_part, 'o-', markersize=3, color=color)

            except Exception as e:
                self.show_message(f"Error processing file {filename}: {str(e)}")
                print(f"Detailed error: {e}")

        # 优化轴范围
        if x_data_list and y_data_list:
            self.optimize_axis_limits(ax, x_data_list, y_data_list)

        # 设置图表属性
        ax.set_xlabel("Z' (Ω)", fontsize=12)
        ax.set_ylabel("-Z'' (Ω)", fontsize=12)
        # title = f"{self.cell_var.get()} - Nyquist Plot"
        # ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)

        # 如果有多个文件，添加颜色条代替图例
        if num_files > 1:
            # 在图的右侧添加颜色条
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)

            # 获取RPT的最小值和最大值
            min_rpt = min(rpt_values)
            max_rpt = max(rpt_values)

            # 创建颜色映射和规范化器
            cmap = self.get_color_map()
            norm = mcolors.Normalize(vmin=min_rpt, vmax=max_rpt)

            # 创建颜色条
            cbar = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
            cbar.set_label('RPT Cycle', fontsize=10, weight='bold')

            # 如果RPT数量较多，减少刻度数量
            if max_rpt - min_rpt > 10:
                # 显示首尾和一些中间值
                ticks = np.linspace(min_rpt, max_rpt, min(5, max_rpt - min_rpt + 1))
                cbar.set_ticks(ticks)
                cbar.set_ticklabels([f"{int(x)}" for x in ticks])

        # 调整布局并绘制
        self.figure.tight_layout()
        self.canvas.draw()

    def plot_bode(self, filenames):
        """绘制波德图"""
        # 创建上下两个子图
        ax1 = self.figure.add_subplot(211)
        ax2 = self.figure.add_subplot(212, sharex=ax1)

        # 获取颜色渐变
        num_files = len(filenames)
        colors = self.get_color_gradient(num_files)

        # 提取所有RPT值用于颜色条
        rpt_values = []

        # 存储所有数据点用于后续轴范围优化
        freq_data_list = []
        mag_data_list = []
        phase_data_list = []

        for i, filename in enumerate(filenames):
            try:
                file_path = os.path.join(self.folder_path, filename)
                data = pd.read_csv(file_path)

                # 提取数据列
                frequency = data.iloc[:, 0]  # 第一列：频率
                real_part = data.iloc[:, 1]  # 第二列：实部
                imag_part = data.iloc[:, 2]  # 第三列：虚部

                # 过滤掉非正频率值（用于对数图）
                valid_indices = frequency > 0
                freq_filtered = frequency[valid_indices]
                real_filtered = real_part[valid_indices]
                imag_filtered = imag_part[valid_indices]

                # 计算阻抗大小和相位角
                impedance_mag = np.sqrt(real_filtered ** 2 + imag_filtered ** 2)
                phase = np.arctan2(-imag_filtered, real_filtered) * 180 / np.pi

                # 存储数据用于轴范围优化
                freq_data_list.append(freq_filtered.values)
                mag_data_list.append(impedance_mag.values)
                phase_data_list.append(phase.values)

                # 提取RPT值
                match = re.search(r'_(\d+)\.csv', filename)
                rpt = int(match.group(1)) if match else 0
                rpt_values.append(rpt)

                # 使用自定义颜色渐变
                color = colors[i]

                # 绘制阻抗大小 - 不再为每条线添加标签
                ax1.loglog(freq_filtered, impedance_mag, 'o-', markersize=3, color=color)

                # 绘制相位角
                ax2.semilogx(freq_filtered, phase, 'o-', markersize=3, color=color)

            except Exception as e:
                self.show_message(f"Error processing file {filename}: {str(e)}")
                print(f"Detailed error: {e}")

        # 设置图表属性
        # title = f"{self.cell_var.get()} - Bode Plot"
        # ax1.set_title(title, fontsize=14)
        ax1.set_ylabel("|Z| (Ω)", fontsize=12)
        ax1.grid(True, which="both", alpha=0.3)

        ax2.set_xlabel("Frequency (Hz)", fontsize=12)
        ax2.set_ylabel("Φ (°)", fontsize=12)
        ax2.grid(True, which="both", alpha=0.3)

        # 如果有多个文件，添加颜色条在整个图表的右侧
        if num_files > 1:
            # 获取RPT的最小值和最大值
            min_rpt = min(rpt_values)
            max_rpt = max(rpt_values)

            # 创建颜色映射和规范化器
            cmap = self.get_color_map()
            norm = mcolors.Normalize(vmin=min_rpt, vmax=max_rpt)

            # 创建一个单独的颜色条轴，位于整个图表的右侧
            cbar_ax = self.figure.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]

            # 创建颜色条
            cbar = self.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                                        cax=cbar_ax)
            cbar.set_label('RPT Cycle', fontsize=10, weight='bold')

            # 如果RPT数量较多，减少刻度数量
            if max_rpt - min_rpt > 10:
                # 显示首尾和一些中间值
                ticks = np.linspace(min_rpt, max_rpt, min(5, max_rpt - min_rpt + 1))
                cbar.set_ticks(ticks)
                cbar.set_ticklabels([f"{int(x)}" for x in ticks])

        # 调整布局并绘制
        # 使用tight_layout，但保留右侧空间给颜色条
        if num_files > 1:
            self.figure.tight_layout(rect=[0, 0, 0.9, 1])  # [left, bottom, right, top]
        else:
            self.figure.tight_layout()
        self.canvas.draw()

    def plot_integrated_eis(self, filenames):
        """绘制集成EIS图"""
        ax = self.figure.add_subplot(111)

        # 获取颜色渐变
        num_files = len(filenames)
        colors = self.get_color_gradient(num_files)

        # 添加一个矩形作为颜色条
        if num_files > 1:
            # 位置在右下角: [left, bottom, width, height]
            cbar_ax = self.figure.add_axes([0.15, 0.8, 0.4, 0.05])
            # 使用自定义颜色映射
            cmap = self.get_color_map()

            # 创建颜色条
            norm = mcolors.Normalize(vmin=0, vmax=num_files - 1)
            cb = self.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                                      cax=cbar_ax, orientation='horizontal')

            # 设置颜色条标签
            cb.set_label('Cycle Number', fontsize=10)

            # 在颜色条的两端添加"Fresh"和"Aged"标签
            cbar_ax.text(0, 1.5, 'Fresh', ha='left', va='center', transform=cbar_ax.transAxes, fontsize=10)
            cbar_ax.text(1, 1.5, 'Aged', ha='right', va='center', transform=cbar_ax.transAxes, fontsize=10)

        # 存储所有数据点用于后续轴范围优化
        x_data_list = []
        y_data_list = []

        # 绘制所有数据
        for i, filename in enumerate(filenames):
            try:
                file_path = os.path.join(self.folder_path, filename)
                data = pd.read_csv(file_path)

                # 提取数据列
                real_part = data.iloc[:, 1]  # 第二列：实部
                imag_part = -data.iloc[:, 2]  # 第三列：虚部，添加负号

                # 存储数据用于轴范围优化
                x_data_list.append(real_part.values)
                y_data_list.append(imag_part.values)

                # 用自定义颜色渐变
                color = colors[i]

                # 绘制数据
                ax.plot(real_part, imag_part, '-', linewidth=1.5, color=color)

            except Exception as e:
                self.show_message(f"Error processing file {filename}: {str(e)}")
                print(f"Detailed error: {e}")

        # 优化轴范围
        if x_data_list and y_data_list:
            self.optimize_axis_limits(ax, x_data_list, y_data_list)

        # 如果有足够的文件，可以添加示意线显示半圆重叠
        if num_files > 3:
            # 找到所有文件中x坐标的最小值和最大值的平均
            min_x_vals = []
            max_x_vals = []

            for filename in filenames:
                file_path = os.path.join(self.folder_path, filename)
                data = pd.read_csv(file_path)
                real_part = data.iloc[:, 1]
                min_x_vals.append(real_part.min())
                max_x_vals.append(real_part.max())

            # 计算平均值，用于放置示意线
            avg_min_x = np.mean(min_x_vals)
            avg_max_x = np.mean(max_x_vals)

            # 计算半圆的中心点（近似）
            center_x = (avg_min_x + avg_max_x) / 2

            # # 添加示意线，指向半圆重叠的部分
            # y_pos = np.mean(y_data_list[0])  # 用第一个文件的y值作为参考
            # ax.annotate('Overlapped\nsemicircles',
            #             xy=(center_x, y_pos),
            #             xytext=(center_x * 0.8, y_pos * 1.5),
            #             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
            #             fontsize=10, color='black')

        # 设置图表属性
        ax.set_xlabel("Z' (Ω)", fontsize=12)
        ax.set_ylabel("-Z'' (Ω)", fontsize=12)
        # title = f"{self.cell_var.get()} - Integrated EIS"
        # ax.set_title(title, fontsize=14)
        # ax.grid(True, alpha=0.3)

        # 调整布局并绘制
        self.figure.tight_layout()
        self.canvas.draw()

    def show_message(self, message):
        print(message)  # 在控制台输出信息
        # 只对重要消息显示对话框，避免过多干扰
        if "Error" in message or "No matching files" in message:
            messagebox.showinfo("Information", message)


if __name__ == "__main__":
    root = tk.Tk()
    app = EISVisualizer(root)
    root.mainloop()