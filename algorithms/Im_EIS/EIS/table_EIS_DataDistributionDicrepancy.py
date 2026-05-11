# ==========================================
# 功能: EIS数据整合 + 自动计算公共频率范围 + 截断 + 插值 + 导出CSV
# 合成表格格式：Sample_ID  Domain  Calibration_Index  SOC  SOH  所有实部  所有虚部
# ==========================================
import os
import pandas as pd
import numpy as np
import re
import tkinter as tk
from tkinter import filedialog, messagebox
from scipy import interpolate


def get_user_inputs():
    root = tk.Tk();
    root.withdraw()
    paths = {}
    print("1. [源域] EIS 文件夹...")
    paths['src_dir'] = filedialog.askdirectory()
    if not paths['src_dir']: return None
    print("2. [源域] SOH 表...")
    paths['src_soh'] = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if not paths['src_soh']: return None
    print("3. [目标域] EIS 文件夹...")
    paths['tgt_dir'] = filedialog.askdirectory()
    if not paths['tgt_dir']: return None
    print("4. [目标域] SOH 表...")
    paths['tgt_soh'] = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if not paths['tgt_soh']: return None
    print("5. 保存位置...")
    paths['out_file'] = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="Aligned_EIS_Data.csv")
    return paths


def load_soh(filepath):
    try:
        df = pd.read_csv(filepath, header=None)
        if not str(df.iloc[0, 0]).replace('.', '', 1).isdigit(): df = df.iloc[1:]
        idx = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna().astype(int)
        val = pd.to_numeric(df.iloc[df.index.isin(idx.index), 1], errors='coerce')
        val = val.apply(lambda x: x / 100.0 if x > 2.0 else x)
        return dict(zip(idx, val))
    except:
        return {}


def parse_name(fname, domain):
    idx = -1;
    soc = 100.0
    if domain == 'Source':
        m = re.search(r'_(\d+)\.csv$', fname)
        if m: idx = int(m.group(1))
    else:
        m = re.search(r'_(\d+)_(\d+)\s*SOC', fname)
        if m: idx = int(m.group(1)); soc = float(m.group(2))
    return idx, soc


# === 核心算法：基于范围截断的插值 ===
def align_impedance(target_freq_axis, curr_freq, curr_real, curr_imag):
    """
    只在频率范围重叠的区域进行插值。
    """
    # 1. 确定当前文件的频率范围
    min_f, max_f = min(curr_freq), max(curr_freq)

    # 2. 筛选出 target_freq_axis 中落在 [min_f, max_f] 内的点
    # 注意：为了容错，允许 1% 的误差边界
    mask = (target_freq_axis >= min_f * 0.99) & (target_freq_axis <= max_f * 1.01)
    valid_target_freq = target_freq_axis[mask]

    if len(valid_target_freq) == 0:
        return None, None, mask  # 无重叠，返回空

    # 3. 创建插值函数
    # 即使范围重叠，点的位置可能不同，所以仍需插值
    f_real = interpolate.interp1d(curr_freq, curr_real, kind='linear', fill_value="extrapolate")
    f_imag = interpolate.interp1d(curr_freq, curr_imag, kind='linear', fill_value="extrapolate")

    new_real = f_real(valid_target_freq)
    new_imag = f_imag(valid_target_freq)

    return new_real, new_imag, mask


def get_common_freq_range(src_dir, tgt_dir):
    """预扫描：找到所有文件的公共频率交集"""
    print("正在扫描频率范围...")
    # 读取源域第一个文件
    f1 = [f for f in os.listdir(src_dir) if f.endswith('.csv')][0]
    df1 = pd.read_csv(os.path.join(src_dir, f1), header=None)
    src_freq = pd.to_numeric(df1.iloc[:, 0], errors='coerce').dropna().values

    # 读取目标域第一个文件
    f2 = [f for f in os.listdir(tgt_dir) if f.endswith('.csv')][0]
    df2 = pd.read_csv(os.path.join(tgt_dir, f2), header=None)
    tgt_freq = pd.to_numeric(df2.iloc[:, 0], errors='coerce').dropna().values

    # 计算交集范围
    common_min = max(min(src_freq), min(tgt_freq))
    common_max = min(max(src_freq), max(tgt_freq))

    print(f"  源域范围: {min(src_freq):.2f} - {max(src_freq):.2f} Hz")
    print(f"  目标域范围: {min(tgt_freq):.2f} - {max(tgt_freq):.2f} Hz")
    print(f"  [锁定交集]: {common_min:.2f} - {common_max:.2f} Hz")

    # 从源域频率中筛选出属于交集的部分作为“标准轴”
    mask = (src_freq >= common_min) & (src_freq <= common_max)
    standard_axis = src_freq[mask]

    print(f"  最终特征维度: {len(standard_axis)} 个频率点 (x2 实虚部 = {len(standard_axis) * 2} 特征)")
    return standard_axis


def process_folder(dr, soh_d, dom, std_ax):
    data = []
    files = [f for f in os.listdir(dr) if f.endswith('.csv')]
    for fn in files:
        try:
            ix, sc = parse_name(fn, dom)
            if ix not in soh_d: continue

            df = pd.read_csv(os.path.join(dr, fn), header=None).dropna()
            cf = pd.to_numeric(df.iloc[:, 0], errors='coerce').values
            cr = pd.to_numeric(df.iloc[:, 1], errors='coerce').values
            ci = pd.to_numeric(df.iloc[:, 2], errors='coerce').values

            # 对齐插值
            nr, ni, _ = align_impedance(std_ax, cf, cr, ci)

            if nr is None: continue  # 频率完全不匹配

            feat = np.concatenate([nr, ni])
            rec = {'Sample_ID': fn, 'Domain': dom, 'Calibration_Index': ix, 'SOC': sc, 'SOH': soh_d[ix]}
            for i, v in enumerate(feat): rec[f'Feat_{i}'] = v
            data.append(rec)
        except:
            pass
    return data


if __name__ == "__main__":
    p = get_user_inputs()
    if p and p['out_file']:
        # 1. 确定公共频率轴 (关键步骤)
        std_freq_axis = get_common_freq_range(p['src_dir'], p['tgt_dir'])

        # 2. 处理数据
        src_map = load_soh(p['src_soh'])
        tgt_map = load_soh(p['tgt_soh'])

        src_data = process_folder(p['src_dir'], src_map, 'Source', std_freq_axis)
        tgt_data = process_folder(p['tgt_dir'], tgt_map, 'Target', std_freq_axis)

        # 3. 保存
        df = pd.DataFrame(src_data + tgt_data).dropna()
        if not df.empty:
            df.sort_values(['Domain', 'Calibration_Index', 'SOC'], inplace=True)
            df.to_csv(p['out_file'], index=False)
            messagebox.showinfo("成功", f"数据对齐完成！\n保留频率范围: {min(std_freq_axis):.2f}-{max(std_freq_axis):.2f} Hz")