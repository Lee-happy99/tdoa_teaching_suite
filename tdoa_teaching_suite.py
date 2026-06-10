# -*- coding: utf-8 -*-
"""
Created on Wed Jun 10 15:30:35 2026

@author: ASUS
"""

# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import matplotlib.font_manager as fm
import os

# ------------------- 全局中文字体配置 -------------------
font_path = os.path.join(os.path.dirname(__file__), 'simhei.ttf')
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    plt.rcParams['font.family'] = fm.FontProperties(fname=font_path).get_name()
else:
    st.warning("字体文件 simhei.ttf 未找到，将使用默认字体（可能显示方块）")
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.default'] = 'regular'

# ------------------- 页面配置 -------------------
st.set_page_config(page_title="TDOA定位教学系统", layout="wide")
st.markdown("""
<style>
    .main .block-container { padding-top: 1rem !important; }
    h1 { font-size: 1.8rem !important; text-align: center !important; margin: 0rem 0rem 0.2rem 0rem; line-height: 1.2; }
    .stMarkdown p { text-align: center !important; margin-top: 0rem; margin-bottom: 0.5rem; line-height: 1.2; }
    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlock"] { gap: 0.2rem; }
    .stSlider { margin-top: -0.5rem; margin-bottom: -0.2rem; }
</style>
""", unsafe_allow_html=True)

st.title("📡 TDOA定位教学系统：从双曲线定义到相交定位")
st.markdown("**切换上方选项卡，理解双曲线几何定义 → 观察TDOA双曲线相交确定目标**")

# ========================== 选项卡1：双曲线几何定义 ==========================
tab1, tab2 = st.tabs(["📐 双曲线几何定义 (|PF₁-PF₂|=常数)", "📍 TDOA双曲线定位 (三站相交)"])

with tab1:
    st.header("双曲线几何定义：到两定点距离差为常数")
    st.markdown("**调整参数，观察动点P移动时|PF₁-PF₂|始终等于常数，逐步画出双曲线**")
    
    # 参数控件（放在tab内）
    col1, col2 = st.columns(2)
    with col1:
        distance_diff = st.slider("距离差常数 |PF₁-PF₂| (km)", 0.5, 12.0, 6.0, 0.1, key="tab1_diff")
    with col2:
        progress = st.slider("绘制进度 (t 参数)", 0.0, 1.0, 0.0, 0.01, key="tab1_progress")
    
    col1, col2 = st.columns(2)
    with col1:
        x1 = st.slider("焦点 F₁ x", -10.0, 10.0, -5.0, 0.5, key="tab1_x1")
        y1 = st.slider("焦点 F₁ y", -10.0, 10.0, 0.0, 0.5, key="tab1_y1")
    with col2:
        x2 = st.slider("焦点 F₂ x", -10.0, 10.0, 5.0, 0.5, key="tab1_x2")
        y2 = st.slider("焦点 F₂ y", -10.0, 10.0, 0.0, 0.5, key="tab1_y2")
    
    show_axes = st.checkbox("显示实轴和虚轴", value=True, key="tab1_axes")
    
    # 几何计算
    F1 = np.array([x1, y1])
    F2 = np.array([x2, y2])
    center = (F1 + F2) / 2
    c = np.linalg.norm(F2 - F1) / 2
    a = distance_diff / 2
    valid = a < c and a > 0
    
    direction = (F2 - F1) / (2 * c) if c > 0 else np.array([1, 0])
    rot = np.array([[direction[0], -direction[1]], [direction[1], direction[0]]])
    
    def std_to_world(points_std):
        return (rot @ points_std.T).T + center
    
    if valid:
        b = np.sqrt(c**2 - a**2)
        t_max = 3.0
        t_vals = np.linspace(-t_max, t_max, 400)
        # 右支
        x_right = a * np.cosh(t_vals)
        y_right = b * np.sinh(t_vals)
        right_branch = std_to_world(np.vstack((x_right, y_right)).T)
        # 左支
        x_left = -a * np.cosh(t_vals)
        y_left = b * np.sinh(t_vals)
        left_branch = std_to_world(np.vstack((x_left, y_left)).T)
        
        n = len(t_vals)
        idx = int(n * progress)
        right_part = right_branch[:idx]
        left_part = left_branch[:idx]
        
        if progress > 0:
            t_curr = t_vals[idx-1] if idx>0 else t_vals[0]
            p_std = np.array([a * np.cosh(t_curr), b * np.sinh(t_curr)])
            P = std_to_world(p_std.reshape(1,2))[0]
            d1 = np.linalg.norm(P - F1)
            d2 = np.linalg.norm(P - F2)
            actual_diff = abs(d1 - d2)
        else:
            P = None
            actual_diff = None
    else:
        b = None
        right_branch = left_branch = right_part = left_part = None
        P = None
    
    # 动态坐标轴范围
    all_x = [x1, x2]
    all_y = [y1, y2]
    if valid:
        if len(right_branch) > 0:
            all_x.extend(right_branch[:,0])
            all_y.extend(right_branch[:,1])
        if len(left_branch) > 0:
            all_x.extend(left_branch[:,0])
            all_y.extend(left_branch[:,1])
    if P is not None:
        all_x.append(P[0])
        all_y.append(P[1])
    if all_x:
        x_min, x_max = np.min(all_x), np.max(all_x)
        y_min, y_max = np.min(all_y), np.max(all_y)
        margin_x = max(1.0, (x_max - x_min) * 0.15)
        margin_y = max(1.0, (y_max - y_min) * 0.15)
        xlim = (x_min - margin_x, x_max + margin_x)
        ylim = (y_min - margin_y, y_max + margin_y)
    else:
        xlim, ylim = (-10, 10), (-8, 8)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # 焦点
    ax.plot(F1[0], F1[1], 'bo', markersize=5)
    ax.plot(F2[0], F2[1], 'bo', markersize=5)
    ax.text(F1[0] - 1.2, F1[1] - 2.5, r"$F_1$", color='blue', fontsize=10, ha='center', weight='bold')
    ax.text(F2[0] + 1.2, F2[1] - 2.5, r"$F_2$", color='blue', fontsize=10, ha='center', weight='bold')
    
    if valid:
        if len(right_part) > 0:
            ax.plot(right_part[:,0], right_part[:,1], 'r-', linewidth=2, label='双曲线 (右支, 实线)')
        if len(left_part) > 0:
            ax.plot(left_part[:,0], left_part[:,1], 'r--', linewidth=2, label='双曲线 (左支, 虚线)')
        if progress < 1.0:
            if len(right_branch) > 0:
                ax.plot(right_branch[:,0], right_branch[:,1], 'gray', linewidth=1, alpha=0.3, linestyle='--')
            if len(left_branch) > 0:
                ax.plot(left_branch[:,0], left_branch[:,1], 'gray', linewidth=1, alpha=0.3, linestyle='--')
        if show_axes:
            v_right_std = np.array([a, 0])
            v_left_std = np.array([-a, 0])
            v_right = std_to_world(v_right_std.reshape(1,2))[0]
            v_left = std_to_world(v_left_std.reshape(1,2))[0]
            ax.plot([v_left[0], v_right[0]], [v_left[1], v_right[1]], 'k-', linewidth=1.5, alpha=0.7, label='实轴')
            perp = np.array([-direction[1], direction[0]])
            end1 = center + perp * b
            end2 = center - perp * b
            ax.plot([end1[0], end2[0]], [end1[1], end2[1]], 'k--', linewidth=1.2, alpha=0.7, label='虚轴')
            ax.plot(v_right[0], v_right[1], 'ko', markersize=4)
            ax.plot(v_left[0], v_left[1], 'ko', markersize=4)
            ax.plot(center[0], center[1], 'k+', markersize=8, mew=1.5)
        if P is not None:
            ax.plot(P[0], P[1], 'go', markersize=6, label='动点 P')
            ax.text(P[0]+0.3, P[1]+0.3, "P", color='green', fontsize=10, weight='bold')
            ax.plot([P[0], F1[0]], [P[1], F1[1]], 'g--', linewidth=1.5, alpha=0.8)
            ax.plot([P[0], F2[0]], [P[1], F2[1]], 'g--', linewidth=1.5, alpha=0.8)
            ax.text(P[0] + 1.8, P[1] + 1.5, r"$|PF_1-PF_2| = {:.2f}$ km".format(actual_diff),
                    color='green', fontsize=9, ha='left',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        info_text = f"距离差常数 = {distance_diff:.2f} km\n半实轴 a = {a:.2f}"
        ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        ax.text(0.1, 0.5, "参数不合理：距离差 ≥ 两焦点距离，无法形成双曲线", transform=ax.transAxes, color='red')
    
    ax.legend(loc='upper right', fontsize=8)
    st.pyplot(fig, use_container_width=True)
    
    with st.expander("📖 双曲线几何定义（点击展开）"):
        st.markdown(r"""
        - **双曲线定义**：平面内到两个定点（焦点）的距离之差的绝对值为常数（$2a$，且 $2a < |F_1F_2|$）的点的轨迹。  
        - **实轴**：连接两顶点的线段，长度 $2a$。  
        - **虚轴**：通过中心垂直于实轴的线段，长度 $2b$，满足 $c^2 = a^2 + b^2$。  
        - **线型说明**：右支用**红色实线**，左支用**红色虚线**。  
        - **操作提示**：调整距离差常数观察双曲线形状变化；拖动绘制进度观察动点P满足距离差恒等于常数。
        """)

# ========================== 选项卡2：TDOA双曲线定位 ==========================
with tab2:
    st.header("TDOA时差定位：三条双曲线相交锁定目标")
    st.markdown("**调整三个侦察站坐标和真实目标位置，观察两条双曲线交点逼近目标**")
    
    # 控件放在tab2内
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("侦察站1")
        x1 = st.slider("站1 x", -20.0, 20.0, -8.0, 0.5, key="tab2_x1")
        y1 = st.slider("站1 y", -20.0, 20.0, 0.0, 0.5, key="tab2_y1")
    with col2:
        st.subheader("侦察站2")
        x2 = st.slider("站2 x", -20.0, 20.0, 8.0, 0.5, key="tab2_x2")
        y2 = st.slider("站2 y", -20.0, 20.0, 0.0, 0.5, key="tab2_y2")
    with col3:
        st.subheader("侦察站3")
        x3 = st.slider("站3 x", -20.0, 20.0, 0.0, 0.5, key="tab2_x3")
        y3 = st.slider("站3 y", -20.0, 20.0, 12.0, 0.5, key="tab2_y3")
    
    col1, col2 = st.columns(2)
    with col1:
        true_x = st.slider("🎯 真实目标 x", -20.0, 20.0, 5.0, 0.5, key="tab2_true_x")
    with col2:
        true_y = st.slider("🎯 真实目标 y", -20.0, 20.0, 5.0, 0.5, key="tab2_true_y")
    
    # TDOA 计算函数
    def distance(p1, p2):
        return np.hypot(p1[0]-p2[0], p1[1]-p2[1])
    
    def tdoa_dist_diff(target, s1, s2):
        return distance(target, s2) - distance(target, s1)
    
    def hyperbola_equation(p, s1, s2, delta_d):
        return abs(distance(p, s2) - distance(p, s1) - delta_d)
    
    def find_hyperbola_intersection(s1, s2, s3, delta_d12, delta_d13, bounds=(-20,20)):
        def objective(p):
            return hyperbola_equation(p, s1, s2, delta_d12) + hyperbola_equation(p, s1, s3, delta_d13)
        best_x, best_val = None, np.inf
        for x0 in np.linspace(bounds[0], bounds[1], 15):
            for y0 in np.linspace(bounds[0], bounds[1], 15):
                res = minimize(objective, [x0, y0], bounds=[bounds, bounds], method='L-BFGS-B')
                if res.fun < best_val:
                    best_val = res.fun
                    best_x = res.x
        return best_x
    
    # 计算
    s1 = np.array([x1, y1])
    s2 = np.array([x2, y2])
    s3 = np.array([x3, y3])
    target_true = np.array([true_x, true_y])
    delta_d12 = tdoa_dist_diff(target_true, s1, s2)
    delta_d13 = tdoa_dist_diff(target_true, s1, s3)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # 侦察站
    ax.plot(x1, y1, 'o', color='blue', markersize=6)
    ax.plot(x2, y2, 'o', color='blue', markersize=6)
    ax.plot(x3, y3, 'o', color='blue', markersize=6)
    ax.text(x1, y1-1.2, "站1", color='blue', fontsize=9, ha='center')
    ax.text(x2, y2-1.2, "站2", color='blue', fontsize=9, ha='center')
    ax.text(x3, y3-1.2, "站3", color='blue', fontsize=9, ha='center')
    
    # 真实目标
    ax.plot(true_x, true_y, 'r*', markersize=18, label='_nolegend_')
    ax.text(true_x + 1.0, true_y + 1.2, "目标点", color='red', fontsize=10, ha='left', weight='bold')
    
    # 双曲线
    grid_res = 100
    x_grid = np.linspace(-20, 20, grid_res)
    y_grid = np.linspace(-20, 20, grid_res)
    X, Y = np.meshgrid(x_grid, y_grid)
    dist_diff12 = np.hypot(X - s2[0], Y - s2[1]) - np.hypot(X - s1[0], Y - s1[1])
    dist_diff13 = np.hypot(X - s3[0], Y - s3[1]) - np.hypot(X - s1[0], Y - s1[1])
    ax.contour(X, Y, dist_diff12, levels=[delta_d12], colors='red', linewidths=2, linestyles='-')
    ax.contour(X, Y, dist_diff13, levels=[delta_d13], colors='green', linewidths=2, linestyles='-')
    
    # 估计点
    est_pos = find_hyperbola_intersection(s1, s2, s3, delta_d12, delta_d13)
    if est_pos is not None:
        ax.plot(est_pos[0], est_pos[1], 'o', color='purple', markersize=8, label='_nolegend_')
        ax.text(est_pos[0] - 1.2, est_pos[1] - 1.2, "估计点", color='purple', fontsize=9, ha='center')
        error = np.hypot(est_pos[0]-true_x, est_pos[1]-true_y)
        st.metric("📍 定位误差", f"{error:.2f} km")
    else:
        st.warning("⚠️ 未找到交点，请调整站址避免三站共线")
    
    # 图例
    ax.plot([], [], color='red', linewidth=2, label=f'双曲线 (站1-站2) Δd={delta_d12:.1f}km')
    ax.plot([], [], color='green', linewidth=2, label=f'双曲线 (站1-站3) Δd={delta_d13:.1f}km')
    ax.plot([], [], 'bo', label='侦察站')
    ax.plot([], [], 'r*', markersize=8, label='目标点')
    ax.plot([], [], 'o', color='purple', markersize=6, label='TDOA估计点')
    ax.legend(loc='upper right', fontsize=8)
    
    st.pyplot(fig, use_container_width=True)
    
    with st.expander("📖 TDOA定位原理（点击展开）"):
        st.markdown(r"""
        - **到达时间差（TDOA）** → **距离差**：$\Delta d = c \cdot \Delta t$（本演示中设 $c=1 km/\mu s$）。  
        - **双曲线**：到两个侦察站距离差为定值的点的轨迹。  
        - **定位**：两条双曲线的交点即为目标估计位置。  
        - **操作提示**：调整三个站坐标或目标位置，观察双曲线交点变化，估计点（紫色圆）应逼近真实目标（红色星）。
        """)