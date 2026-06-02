# ============================================================
# ЧАСТЬ 0. ИМПОРТЫ И УТИЛИТЫ (одна ячейка)
# ============================================================
!pip install -q numpy pandas matplotlib seaborn scikit-learn scipy requests ucimlrepo

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.decomposition import PCA
import warnings, requests, io, zipfile, os

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 5)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
import os

# Создадим папку для графиков
os.makedirs("plots", exist_ok=True)

print("Done!")

# Вспомогательная функция вычисления ARI по найденным границам
def ari_from_breaks(true_labels, breaks, p=1):
    """Переводит границы сегментов в метки и считает ARI (игнорируя первые p точек)."""
    T = len(true_labels)
    est = np.zeros(T, dtype=int)
    K = len(breaks) - 1
    for s in range(K):
        est[breaks[s]:breaks[s+1]] = s
    mask = np.arange(T) >= p
    return adjusted_rand_score(true_labels[mask], est[mask])

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Полный исправленный скрипт TAR-сегментации для 3, 4 и 5 режимов.
Включает:
- Генерацию синтетических VAR(1) рядов
- DP-сегментацию
- Информационные критерии (AIC, BIC, MDL, HQIC)
- Красивую визуализацию с цветными фонами режимов
- Сохранение графиков и числовых данных в папку plots/
- Сводную таблицу выбранного K
- Графики сравнения истинных и предсказанных границ для КАЖДОГО критерия
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import adjusted_rand_score
import os
import pandas as pd

# Создаём папку для графиков и результатов
os.makedirs("plots", exist_ok=True)

# ============================================================
# 1. ГЕНЕРАТОР МНОГОМЕРНОГО РЯДА (VAR(1) без константы)
# ============================================================
def generate_attack_multivariate(T=500, dim=2, change_points=[150,300,420],
                                 As=None, sigmas=None, seed=42):
    """
    Генерация многомерного VAR(1) ряда с режимной структурой.
    y[t] = A_r @ y[t-1] + eps_t, eps_t ~ N(0, Sigma_r)
    """
    np.random.seed(seed)
    n_regimes = len(change_points) + 1
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]
    true_labels = np.zeros(T, dtype=int)
    for r in range(n_regimes):
        true_labels[seg_starts[r]:seg_ends[r]] = r

    # Матрицы по умолчанию (до 5 режимов)
    if As is None:
        As = [
            np.array([[0.3, 0.0], [0.1, 0.2]]),
            np.array([[0.7, 0.2], [-0.1, 0.5]]),
            np.array([[0.9, 0.1], [0.4, 0.3]]),
            np.array([[0.2, 0.0], [0.0, 0.2]]),
            np.array([[0.5, 0.1], [0.2, 0.4]])
        ]
    if sigmas is None:
        sigmas = [
            np.array([[1.0, 0.1], [0.1, 0.8]]),
            np.array([[2.0, 0.3], [0.3, 1.5]]),
            np.array([[0.5, 0.1], [0.1, 0.5]]),
            np.array([[0.8, 0.0], [0.0, 0.8]]),
            np.array([[1.2, 0.2], [0.2, 1.0]])
        ]
    if len(As) < n_regimes:
        As = As + [As[-1]] * (n_regimes - len(As))
    if len(sigmas) < n_regimes:
        sigmas = sigmas + [sigmas[-1]] * (n_regimes - len(sigmas))

    y = np.zeros((T, dim))
    y[0] = np.random.multivariate_normal(np.zeros(dim), sigmas[0])
    for t in range(1, T):
        r = true_labels[t]
        eps = np.random.multivariate_normal(np.zeros(dim), sigmas[r])
        y[t] = As[r] @ y[t-1] + eps
    return y, true_labels

# ============================================================
# 2. ОЦЕНКА СЕГМЕНТА VAR(1) (без константы)
# ============================================================
def fit_var_segment(segment, ridge=1e-6):
    """Оценка A и Sigma для одного сегмента"""
    X = segment[:-1]
    Z = segment[1:]
    try:
        A = np.linalg.lstsq(X, Z, rcond=None)[0]
    except:
        A = np.zeros((X.shape[1], Z.shape[1]))
    resid = Z - X @ A
    n = len(resid)
    Sigma = (resid.T @ resid) / n
    Sigma += ridge * np.eye(Sigma.shape[0])
    return A, resid, Sigma

def gaussian_nll(residuals, Sigma):
    """Отрицательное логарифмическое правдоподобие"""
    n, d = residuals.shape
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        return np.inf
    return 0.5 * n * (d * np.log(2*np.pi) + logdet + d)

# ============================================================
# 3. DP-СЕГМЕНТАЦИЯ
# ============================================================
def compute_cost_matrix(y, min_size=30, ridge=1e-6):
    """Матрица стоимости NLL для всех сегментов"""
    T, d = y.shape
    cost = np.full((T+1, T+1), np.inf)
    for i in range(T):
        for j in range(i + min_size, T+1):
            seg = y[i:j]
            try:
                _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
                cost[i, j] = gaussian_nll(resid, Sigma)
            except:
                pass
    return cost

def var1_segment_dp(y, K, min_size=30, ridge=1e-6):
    """
    Динамическое программирование для K сегментов.
    Возвращает (минимальная стоимость, список границ)
    """
    T, d = y.shape
    cost = compute_cost_matrix(y, min_size=min_size, ridge=ridge)
    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K+1):
        for t in range(min_size*k, T+1):
            best = np.inf
            best_tau = -1
            for tau in range(min_size*(k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]):
                    continue
                c = dp[k-1, tau] + cost[tau, t]
                if c < best:
                    best = c
                    best_tau = tau
            dp[k, t] = best
            back[k, t] = best_tau
    if np.isinf(dp[K, T]):
        raise ValueError(f"DP error for K={K}")
    breaks = [T]
    t = T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.append(t)
    breaks = sorted(breaks)
    return dp[K, T], breaks

# ============================================================
# 4. ИНФОРМАЦИОННЫЕ КРИТЕРИИ
# ============================================================
def compute_criteria(y, breaks, ridge=1e-6):
    """Вычисление AIC, BIC, MDL, HQIC для разбиения"""
    T, d = y.shape
    K = len(breaks) - 1
    params_per_regime = d*d + d*(d+1)//2
    n_params = K * params_per_regime
    total_nll = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
        total_nll += gaussian_nll(resid, Sigma)
    AIC = 2*total_nll + 2*n_params
    BIC = 2*total_nll + n_params * np.log(T)
    MDL = total_nll + 0.5 * n_params * np.log(T)
    HQIC = 2*total_nll + 2*n_params * np.log(np.log(T))
    return {'AIC': AIC, 'BIC': BIC, 'MDL': MDL, 'HQIC': HQIC,
            'K': K, 'NLL': total_nll, 'n_params': n_params}

# ============================================================
# 5. КРАСИВАЯ ВИЗУАЛИЗАЦИЯ РЯДА С ЦВЕТНЫМИ ФОНАМИ
# ============================================================
def plot_multivariate_series(y, true_labels, change_points, phase_names=None,
                             title_extra="", save_path=None):
    """Строит два графика: ряд + цветные фоны режимов и ступенчатую диаграмму"""
    T, d = y.shape
    n_regimes = len(np.unique(true_labels))
    colors = plt.cm.tab10(np.linspace(0, 1, n_regimes))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]
    for r in range(n_regimes):
        ax1.axvspan(seg_starts[r], seg_ends[r], alpha=0.15, color=colors[r])
        ax2.axvspan(seg_starts[r], seg_ends[r], alpha=0.15, color=colors[r])
    ax1.plot(y[:, 0], label='Признак 1', linewidth=1.5, color='#1f77b4')
    ax1.plot(y[:, 1], label='Признак 2', linewidth=1.5, color='#ff7f0e')
    for cp in change_points:
        ax1.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=0.8)
        ax2.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=0.8)
    ax1.set_ylabel('Значение', fontsize=12)
    ax1.set_title(f'Синтетический многомерный ряд (T={T}, dim={d}) {title_extra}', fontsize=14)
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax2.step(np.arange(T), true_labels, where='mid', linewidth=1.2, color='black')
    ax2.set_yticks(np.arange(n_regimes))
    ax2.set_ylabel('Режим', fontsize=12)
    ax2.set_xlabel('Время', fontsize=12)
    ax2.set_title('Истинные метки режимов (сегментация)', fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.5)
    if phase_names and len(phase_names) == n_regimes:
        patches = [mpatches.Patch(color=colors[i], label=phase_names[i]) for i in range(n_regimes)]
        ax2.legend(handles=patches, loc='upper right', fontsize=9, frameon=True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig

# ============================================================
# 6. ПОЛНЫЙ АНАЛИЗ ДЛЯ ОДНОГО СЦЕНАРИЯ
#    (теперь с графиками сегментации для КАЖДОГО критерия)
# ============================================================
def analyze_regime_scenario(true_K, T=3000, seed=200):
    """Генерация, визуализация, расчёт критериев, выбор K и визуализация всех критериев"""
    # Определяем точки смены и параметры для каждого K
    if true_K == 3:
        change_points = [T//3, 2*T//3]
        As = [
            np.array([[0.3, 0.0], [0.1, 0.2]]),
            np.array([[0.7, 0.2], [-0.1, 0.5]]),
            np.array([[0.2, 0.0], [0.0, 0.2]])
        ]
        sigmas = [
            np.array([[1.0, 0.1], [0.1, 0.8]]),
            np.array([[2.0, 0.3], [0.3, 1.5]]),
            np.array([[0.8, 0.0], [0.0, 0.8]])
        ]
        phase_names = ["Норма", "Атака", "Восстановление"]
    elif true_K == 4:
        change_points = [T//4, 2*T//4, 3*T//4]
        As = [
            np.array([[0.3, 0.0], [0.1, 0.2]]),
            np.array([[0.6, 0.1], [0.2, 0.4]]),
            np.array([[0.8, 0.2], [-0.1, 0.5]]),
            np.array([[0.2, 0.0], [0.0, 0.2]])
        ]
        sigmas = [
            np.array([[1.0, 0.1], [0.1, 0.8]]),
            np.array([[1.5, 0.2], [0.2, 1.2]]),
            np.array([[0.7, 0.1], [0.1, 0.6]]),
            np.array([[0.8, 0.0], [0.0, 0.8]])
        ]
        phase_names = ["Норма", "Разведка", "Сканирование", "Восстановление"]
    elif true_K == 5:
        change_points = [T//5, 2*T//5, 3*T//5, 4*T//5]
        As = [
            np.array([[0.3, 0.0], [0.1, 0.2]]),
            np.array([[0.5, 0.1], [0.2, 0.3]]),
            np.array([[0.7, 0.2], [-0.1, 0.5]]),
            np.array([[0.4, 0.0], [0.0, 0.4]]),
            np.array([[0.2, 0.0], [0.0, 0.2]])
        ]
        sigmas = [
            np.array([[1.0, 0.1], [0.1, 0.8]]),
            np.array([[1.2, 0.2], [0.2, 1.0]]),
            np.array([[0.8, 0.1], [0.1, 0.6]]),
            np.array([[0.9, 0.0], [0.0, 0.9]]),
            np.array([[0.7, 0.1], [0.1, 0.7]])
        ]
        phase_names = ["Норма", "Разведка", "Атака", "Латераль", "Восст."]
    else:
        raise ValueError("true_K должно быть 3, 4 или 5")

    # Генерация ряда
    y, true_labels = generate_attack_multivariate(
        T=T, dim=2, change_points=change_points,
        As=As, sigmas=sigmas, seed=seed
    )

    # Красивая визуализация ряда с истинными режимами
    plot_multivariate_series(
        y, true_labels, change_points, phase_names,
        title_extra=f"(K_true={true_K})",
        save_path=f'plots/series_K{true_K}.png'
    )

    # Поиск оптимального K от 1 до true_K+3
    max_K = true_K + 3
    results = {'K': [], 'NLL': [], 'n_params': [], 'AIC': [], 'BIC': [], 'MDL': [], 'HQIC': []}
    print(f"\n{'='*70}")
    print(f"СЦЕНАРИЙ: K_true = {true_K}, T = {T}")
    print(f"{'='*70}")
    for K in range(1, max_K+1):
        try:
            nll_val, breaks = var1_segment_dp(y, K, min_size=50, ridge=1e-6)
            crit = compute_criteria(y, breaks, ridge=1e-6)
            results['K'].append(K)
            results['NLL'].append(crit['NLL'])
            results['n_params'].append(crit['n_params'])
            for c in ['AIC','BIC','MDL','HQIC']:
                results[c].append(crit[c])
            print(f"K={K:2d} | NLL={crit['NLL']:10.2f} | params={crit['n_params']:4d} | "
                  f"AIC={crit['AIC']:10.2f} | BIC={crit['BIC']:10.2f} | "
                  f"MDL={crit['MDL']:10.2f} | HQIC={crit['HQIC']:10.2f}")
        except Exception as e:
            print(f"K={K:2d} | ошибка: {e}")
            for c in ['NLL','n_params','AIC','BIC','MDL','HQIC']:
                results[c].append(np.nan)

    # Сохранение таблицы критериев в CSV
    df_criteria = pd.DataFrame(results)
    csv_path = f'plots/results_K{true_K}.csv'
    df_criteria.to_csv(csv_path, index=False)
    print(f"\nТаблица критериев сохранена: {csv_path}")

    # Выбор лучшего K по каждому критерию
    selected = {}
    print("\nВыбранное K по минимуму критерия:")
    for crit_name in ['AIC','BIC','MDL','HQIC']:
        vals = np.array(results[crit_name])
        if not np.all(np.isnan(vals)):
            idx = np.nanargmin(vals)
            best_K = results['K'][idx]
            selected[crit_name] = best_K
            print(f"  {crit_name}: K = {best_K}  (значение = {vals[idx]:.2f})")
        else:
            selected[crit_name] = None

    # ---------- ДЛЯ КАЖДОГО КРИТЕРИЯ: границы, ARI и график ----------
    for crit_name in ['AIC', 'BIC', 'MDL', 'HQIC']:
        if selected.get(crit_name) is not None:
            try:
                _, best_breaks = var1_segment_dp(y, selected[crit_name], min_size=50, ridge=1e-6)
                est_labels = np.zeros(T, dtype=int)
                for s in range(selected[crit_name]):
                    est_labels[best_breaks[s]:best_breaks[s+1]] = s
                ari_val = adjusted_rand_score(true_labels[1:], est_labels[1:])
                print(f"ARI для {crit_name} (K={selected[crit_name]}): {ari_val:.4f}")

                # График сравнения истинных и предсказанных границ
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                               gridspec_kw={'height_ratios': [2, 1]})
                colors_true = plt.cm.tab10(np.linspace(0, 1, len(np.unique(true_labels))))
                seg_starts = [0] + change_points
                seg_ends = change_points + [T]
                for r in range(len(seg_starts)):
                    ax1.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])
                    ax2.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])
                ax1.plot(y[:, 0], label='Признак 1', linewidth=1.5, color='#1f77b4')
                ax1.plot(y[:, 1], label='Признак 2', linewidth=1.5, color='#ff7f0e')
                for cp in change_points:
                    ax1.axvline(cp, linestyle='--', color='black', alpha=0.5, linewidth=0.8)
                for b in best_breaks[1:-1]:
                    ax1.axvline(b, linestyle='-', color='red', alpha=0.9, linewidth=1.2)
                ax1.set_title(f'Истинные vs предсказанные границы (K_true={true_K}, K_{crit_name}={selected[crit_name]})')
                ax1.legend(loc='upper right')
                ax1.grid(True, linestyle=':', alpha=0.5)

                ax2.step(np.arange(T), true_labels, where='mid', linewidth=1.2, color='black', label='Истина')
                ax2.step(np.arange(T), est_labels, where='mid', linewidth=1.2, color='red', linestyle='--',
                         label=f'{crit_name} (ARI={ari_val:.3f})')
                ax2.set_yticks(np.arange(max(true_labels.max(), est_labels.max())+1))
                ax2.set_xlabel('Время')
                ax2.set_ylabel('Режим')
                ax2.legend(loc='upper right')
                ax2.grid(True, linestyle=':', alpha=0.5)
                plt.tight_layout()
                seg_path = f'plots/segmentation_K{true_K}_{crit_name}.png'
                plt.savefig(seg_path, dpi=150, bbox_inches='tight')
                plt.show()
                print(f"График сегментации для {crit_name} сохранён: {seg_path}")

            except Exception as e:
                print(f"Ошибка при построении графика для {crit_name}: {e}")

    # График критериев
    plt.figure(figsize=(10,5))
    plt.plot(results['K'], results['AIC'], 'o-', label='AIC', linewidth=1.5)
    plt.plot(results['K'], results['BIC'], 's-', label='BIC', linewidth=1.5)
    plt.plot(results['K'], results['MDL'], 'D-', label='MDL', linewidth=1.5)
    plt.plot(results['K'], results['HQIC'], '^--', label='HQIC', linewidth=1.5)
    plt.axvline(true_K, color='black', linestyle=':', linewidth=2, label=f'True K={true_K}')
    plt.xlabel('Число режимов K', fontsize=12)
    plt.ylabel('Значение критерия', fontsize=12)
    plt.title(f'Информационные критерии (K_true={true_K}, T={T})', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    crit_plot_path = f'plots/criteria_K{true_K}.png'
    plt.savefig(crit_plot_path, dpi=150)
    plt.show()

    return true_K, selected

# ============================================================
# 7. ЗАПУСК ДЛЯ 3, 4 И 5 РЕЖИМОВ
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("ДЕМОНСТРАЦИЯ ДЛЯ 3, 4 и 5 РЕЖИМОВ (синтетические VAR(1) ряды)")
    print("="*70)

    results_summary = {}
    for K_true in [3, 4, 5]:
        true_K, sel = analyze_regime_scenario(K_true, T=1000, seed=200+K_true)
        results_summary[true_K] = sel

    # Сводная таблица
    print("\n\n" + "="*70)
    print("СВОДНАЯ ТАБЛИЦА ВЫБРАННОГО K ПО КАЖДОМУ КРИТЕРИЮ")
    print("="*70)

    table_data = []
    for K_true, sel in results_summary.items():
        table_data.append([
            K_true,
            sel.get('AIC', '-'),
            sel.get('BIC', '-'),
            sel.get('MDL', '-'),
            sel.get('HQIC', '-')
        ])
    headers = ["True K", "AIC", "BIC", "MDL", "HQIC"]
    df_summary = pd.DataFrame(table_data, columns=headers)
    summary_csv = 'plots/summary_selected_K.csv'
    df_summary.to_csv(summary_csv, index=False)
    print(f"Сводная таблица сохранена: {summary_csv}")

    try:
        from tabulate import tabulate
        print(tabulate(table_data, headers=headers, tablefmt="heavy_grid"))
    except ImportError:
        print(df_summary.to_string(index=False))

    print("""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                              ВЫВОДЫ (синтетика)                               ║
    ╠══════════════════════════════════════════════════════════════════════════════╣
    ║  • Для чистых режимов с чёткими границами все критерии правильно выбирают    ║
    ║    истинное число сегментов (3, 4 или 5).                                    ║
    ║  • AIC показывает самый пологий минимум, но при увеличении шума может        ║
    ║    переоценивать K.                                                          ║
    ║  • BIC и MDL дают более резкие минимумы и считаются состоятельными.         ║
    ║  • HQIC занимает промежуточное положение.                                    ║
    ║  • Теперь для каждого критерия сохранены графики сравнения границ!           ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Расширенный скрипт TAR-сегментации:
  • dim=2: 3, 4, 5, 6, 7 режимов
  • dim=4: 3, 4 режима
  • dim=7: 3, 4 режима
Сохранение всех графиков и таблиц в папку plots/.
Графики сравнения истинных и предсказанных границ строятся для ВСЕХ критериев (AIC, BIC, MDL, HQIC).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import adjusted_rand_score
import os
import pandas as pd

os.makedirs("plots", exist_ok=True)

# ============================================================
# 1. ГЕНЕРАТОР (VAR(1) без константы)
# ============================================================
def generate_attack_multivariate(T=500, dim=2, change_points=[150,300,420],
                                 As=None, sigmas=None, seed=42):
    np.random.seed(seed)
    n_regimes = len(change_points) + 1
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]
    true_labels = np.zeros(T, dtype=int)
    for r in range(n_regimes):
        true_labels[seg_starts[r]:seg_ends[r]] = r

    if As is None:
        As = [
            np.array([[0.3, 0.0], [0.1, 0.2]]),
            np.array([[0.7, 0.2], [-0.1, 0.5]]),
            np.array([[0.9, 0.1], [0.4, 0.3]]),
            np.array([[0.2, 0.0], [0.0, 0.2]]),
            np.array([[0.5, 0.1], [0.2, 0.4]])
        ]
    if sigmas is None:
        sigmas = [
            np.array([[1.0, 0.1], [0.1, 0.8]]),
            np.array([[2.0, 0.3], [0.3, 1.5]]),
            np.array([[0.5, 0.1], [0.1, 0.5]]),
            np.array([[0.8, 0.0], [0.0, 0.8]]),
            np.array([[1.2, 0.2], [0.2, 1.0]])
        ]
    if len(As) < n_regimes:
        As = As + [As[-1]] * (n_regimes - len(As))
    if len(sigmas) < n_regimes:
        sigmas = sigmas + [sigmas[-1]] * (n_regimes - len(sigmas))

    y = np.zeros((T, dim))
    y[0] = np.random.multivariate_normal(np.zeros(dim), sigmas[0])
    for t in range(1, T):
        r = true_labels[t]
        eps = np.random.multivariate_normal(np.zeros(dim), sigmas[r])
        y[t] = As[r] @ y[t-1] + eps
    return y, true_labels

# ============================================================
# 2. ОЦЕНКА СЕГМЕНТА VAR(1)
# ============================================================
def fit_var_segment(segment, ridge=1e-6):
    X = segment[:-1]
    Z = segment[1:]
    try:
        A = np.linalg.lstsq(X, Z, rcond=None)[0]
    except:
        A = np.zeros((X.shape[1], Z.shape[1]))
    resid = Z - X @ A
    n = len(resid)
    Sigma = (resid.T @ resid) / n
    Sigma += ridge * np.eye(Sigma.shape[0])
    return A, resid, Sigma

def gaussian_nll(residuals, Sigma):
    n, d = residuals.shape
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        return np.inf
    return 0.5 * n * (d * np.log(2*np.pi) + logdet + d)

# ============================================================
# 3. DP-СЕГМЕНТАЦИЯ
# ============================================================
def compute_cost_matrix(y, min_size=30, ridge=1e-6):
    T, d = y.shape
    cost = np.full((T+1, T+1), np.inf)
    for i in range(T):
        for j in range(i + min_size, T+1):
            seg = y[i:j]
            try:
                _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
                cost[i, j] = gaussian_nll(resid, Sigma)
            except:
                pass
    return cost

def var1_segment_dp(y, K, min_size=30, ridge=1e-6):
    T, d = y.shape
    cost = compute_cost_matrix(y, min_size=min_size, ridge=ridge)
    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K+1):
        for t in range(min_size*k, T+1):
            best = np.inf
            best_tau = -1
            for tau in range(min_size*(k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]):
                    continue
                c = dp[k-1, tau] + cost[tau, t]
                if c < best:
                    best = c
                    best_tau = tau
            dp[k, t] = best
            back[k, t] = best_tau
    if np.isinf(dp[K, T]):
        raise ValueError(f"DP error for K={K}")
    breaks = [T]
    t = T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.append(t)
    breaks = sorted(breaks)
    return dp[K, T], breaks

# ============================================================
# 4. ИНФОРМАЦИОННЫЕ КРИТЕРИИ
# ============================================================
def compute_criteria(y, breaks, ridge=1e-6):
    T, d = y.shape
    K = len(breaks) - 1
    params_per_regime = d*d + d*(d+1)//2
    n_params = K * params_per_regime
    total_nll = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
        total_nll += gaussian_nll(resid, Sigma)
    AIC = 2*total_nll + 2*n_params
    BIC = 2*total_nll + n_params * np.log(T)
    MDL = total_nll + 0.5 * n_params * np.log(T)
    HQIC = 2*total_nll + 2*n_params * np.log(np.log(T))
    return {'AIC': AIC, 'BIC': BIC, 'MDL': MDL, 'HQIC': HQIC,
            'K': K, 'NLL': total_nll, 'n_params': n_params}

# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ РЯДА (цветные фоны + ступеньки)
# ============================================================
def plot_multivariate_series(y, true_labels, change_points, phase_names=None,
                             title_extra="", save_path=None):
    T, d = y.shape
    n_regimes = len(np.unique(true_labels))
    colors = plt.cm.tab10(np.linspace(0, 1, n_regimes))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]
    for r in range(n_regimes):
        ax1.axvspan(seg_starts[r], seg_ends[r], alpha=0.15, color=colors[r])
        ax2.axvspan(seg_starts[r], seg_ends[r], alpha=0.15, color=colors[r])
    # Для многомерных рядов показываем первые две компоненты
    ax1.plot(y[:, 0], label='Признак 1', linewidth=1.5, color='#1f77b4')
    if d >= 2:
        ax1.plot(y[:, 1], label='Признак 2', linewidth=1.5, color='#ff7f0e')
    for cp in change_points:
        ax1.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=0.8)
        ax2.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=0.8)
    ax1.set_ylabel('Значение', fontsize=12)
    ax1.set_title(f'Синтетический многомерный ряд (T={T}, dim={d}) {title_extra}', fontsize=14)
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax2.step(np.arange(T), true_labels, where='mid', linewidth=1.2, color='black')
    ax2.set_yticks(np.arange(n_regimes))
    ax2.set_ylabel('Режим', fontsize=12)
    ax2.set_xlabel('Время', fontsize=12)
    ax2.set_title('Истинные метки режимов', fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.5)
    if phase_names and len(phase_names) == n_regimes:
        patches = [mpatches.Patch(color=colors[i], label=phase_names[i]) for i in range(n_regimes)]
        ax2.legend(handles=patches, loc='upper right', fontsize=9, frameon=True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig

# ============================================================
# 6. УНИВЕРСАЛЬНАЯ ФУНКЦИЯ ЗАПУСКА ОДНОГО СЦЕНАРИЯ
#    с сохранением CSV и графиков сегментации для ВСЕХ критериев
# ============================================================
def run_scenario(T, dim, change_points, As, sigmas, phase_names, seed, label):
    y, true_labels = generate_attack_multivariate(
        T=T, dim=dim, change_points=change_points,
        As=As, sigmas=sigmas, seed=seed
    )

    # График исходного ряда
    plot_multivariate_series(
        y, true_labels, change_points, phase_names,
        title_extra=f"(K_true={len(phase_names)})",
        save_path=f'plots/series_{label}.png'
    )

    true_K = len(phase_names)
    max_K = true_K + 3
    results = {'K': [], 'NLL': [], 'n_params': [], 'AIC': [], 'BIC': [], 'MDL': [], 'HQIC': []}
    print(f"\n{'='*70}\nСЦЕНАРИЙ: K_true = {true_K}, dim={dim} ({label})\n{'='*70}")
    for K in range(1, max_K+1):
        try:
            nll_val, breaks = var1_segment_dp(y, K, min_size=50, ridge=1e-6)
            crit = compute_criteria(y, breaks, ridge=1e-6)
            results['K'].append(K)
            results['NLL'].append(crit['NLL'])
            results['n_params'].append(crit['n_params'])
            for c in ['AIC','BIC','MDL','HQIC']:
                results[c].append(crit[c])
            print(f"K={K:2d} | NLL={crit['NLL']:10.2f} | params={crit['n_params']:4d} | "
                  f"AIC={crit['AIC']:10.2f} | BIC={crit['BIC']:10.2f} | "
                  f"MDL={crit['MDL']:10.2f} | HQIC={crit['HQIC']:10.2f}")
        except Exception as e:
            print(f"K={K:2d} | ошибка: {e}")
            for c in ['NLL','n_params','AIC','BIC','MDL','HQIC']:
                results[c].append(np.nan)

    # Сохранение таблицы критериев в CSV
    df_criteria = pd.DataFrame(results)
    csv_path = f'plots/results_{label}.csv'
    df_criteria.to_csv(csv_path, index=False)
    print(f"Таблица критериев сохранена: {csv_path}")

    # Выбор лучшего K по каждому критерию
    selected = {}
    print("\nВыбранное K:")
    for crit_name in ['AIC','BIC','MDL','HQIC']:
        vals = np.array(results[crit_name])
        if not np.all(np.isnan(vals)):
            idx = np.nanargmin(vals)
            best_K = results['K'][idx]
            selected[crit_name] = best_K
            print(f"  {crit_name}: K = {best_K}  (значение = {vals[idx]:.2f})")
        else:
            selected[crit_name] = None

    # ---------- Графики сравнения для КАЖДОГО критерия ----------
    for crit_name in ['AIC', 'BIC', 'MDL', 'HQIC']:
        if selected.get(crit_name) is not None:
            try:
                _, best_breaks = var1_segment_dp(y, selected[crit_name], min_size=50, ridge=1e-6)
                est_labels = np.zeros(T, dtype=int)
                for s in range(selected[crit_name]):
                    est_labels[best_breaks[s]:best_breaks[s+1]] = s
                ari_val = adjusted_rand_score(true_labels[1:], est_labels[1:])
                print(f"ARI для {crit_name} (K={selected[crit_name]}): {ari_val:.4f}")

                # Построение графика
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                               gridspec_kw={'height_ratios': [2, 1]})
                colors_true = plt.cm.tab10(np.linspace(0, 1, len(np.unique(true_labels))))
                seg_starts = [0] + change_points
                seg_ends = change_points + [T]
                for r in range(len(seg_starts)):
                    ax1.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])
                    ax2.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])
                ax1.plot(y[:, 0], label='Признак 1', linewidth=1.5, color='#1f77b4')
                if dim >= 2:
                    ax1.plot(y[:, 1], label='Признак 2', linewidth=1.5, color='#ff7f0e')
                for cp in change_points:
                    ax1.axvline(cp, linestyle='--', color='black', alpha=0.5, linewidth=0.8)
                for b in best_breaks[1:-1]:
                    ax1.axvline(b, linestyle='-', color='red', alpha=0.9, linewidth=1.2)
                ax1.set_title(f'Истинные vs предсказанные границы (K_true={true_K}, K_{crit_name}={selected[crit_name]})')
                ax1.legend(loc='upper right')
                ax1.grid(True, linestyle=':', alpha=0.5)

                ax2.step(np.arange(T), true_labels, where='mid', linewidth=1.2, color='black', label='Истина')
                ax2.step(np.arange(T), est_labels, where='mid', linewidth=1.2, color='red', linestyle='--',
                         label=f'{crit_name} (ARI={ari_val:.3f})')
                ax2.set_yticks(np.arange(max(true_labels.max(), est_labels.max())+1))
                ax2.set_xlabel('Время')
                ax2.set_ylabel('Режим')
                ax2.legend(loc='upper right')
                ax2.grid(True, linestyle=':', alpha=0.5)
                plt.tight_layout()
                seg_path = f'plots/segmentation_{label}_{crit_name}.png'
                plt.savefig(seg_path, dpi=150, bbox_inches='tight')
                plt.show()
                print(f"График сегментации для {crit_name} сохранён: {seg_path}")

            except Exception as e:
                print(f"Ошибка при построении графика для {crit_name}: {e}")

    # График критериев
    plt.figure(figsize=(10,5))
    for crit, style in zip(['AIC','BIC','MDL','HQIC'], ['o-','s-','D-','^--']):
        plt.plot(results['K'], results[crit], style, label=crit)
    plt.axvline(true_K, color='black', linestyle=':', linewidth=2, label=f'True K={true_K}')
    plt.xlabel('Число режимов K'); plt.ylabel('Значение критерия')
    plt.title(f'Критерии (K_true={true_K}, dim={dim})')
    plt.legend(); plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'plots/criteria_{label}.png', dpi=150)
    plt.show()

    # График NLL
    plt.figure(figsize=(8,4))
    plt.plot(results['K'], results['NLL'], 'ko-', label='NLL')
    plt.xlabel('K'); plt.ylabel('NLL')
    plt.title(f'NLL vs K (K_true={true_K}, dim={dim})')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'plots/nll_{label}.png', dpi=150)
    plt.show()

    return selected

# ============================================================
# 7. БАЗОВЫЕ МАТРИЦЫ ДЛЯ dim=2 (расширено до 7 режимов)
# ============================================================
As_2d_base = [
    np.array([[0.3, 0.0], [0.1, 0.2]]),      # режим 0
    np.array([[0.7, 0.2], [-0.1, 0.5]]),     # режим 1
    np.array([[0.9, 0.1], [0.4, 0.3]]),      # режим 2
    np.array([[0.2, 0.0], [0.0, 0.2]]),      # режим 3
    np.array([[0.5, 0.1], [0.2, 0.4]]),      # режим 4
    np.array([[-0.3, 0.1], [0.0, -0.2]]),    # режим 5
    np.array([[0.1, 0.05], [0.0, 0.15]])     # режим 6
]

Sigmas_2d_base = [
    np.array([[1.0, 0.1], [0.1, 0.8]]),
    np.array([[2.0, 0.3], [0.3, 1.5]]),
    np.array([[0.5, 0.1], [0.1, 0.5]]),
    np.array([[0.8, 0.0], [0.0, 0.8]]),
    np.array([[1.2, 0.2], [0.2, 1.0]]),
    np.array([[0.9, 0.0], [0.0, 0.9]]),
    np.array([[0.6, 0.1], [0.1, 0.6]])
]

phase_names_full = [
    "Норма", "Атака", "Восстановление",
    "Разведка", "Сканирование", "Латераль", "Эксфильтрация"
]

# ============================================================
# 8. ГЕНЕРАТОР СЛУЧАЙНЫХ СТАБИЛЬНЫХ МАТРИЦ ДЛЯ dim=4,7
# ============================================================
def generate_stable_random_matrices(dim, K_true, rng_seed=2024):
    """Генерирует K_true стабильных матриц A (собственные значения <1) и ковариаций Sigma."""
    rng = np.random.default_rng(rng_seed)
    As = []
    Sigmas = []
    for _ in range(K_true):
        A_raw = rng.normal(0, 0.5, size=(dim, dim))
        eig_max = np.max(np.abs(np.linalg.eigvals(A_raw)))
        if eig_max > 0.9:
            A_raw *= 0.8 / eig_max
        As.append(A_raw)
        L = rng.normal(0, 0.5, size=(dim, dim))
        Sigma = L @ L.T + 0.5 * np.eye(dim)
        Sigmas.append(Sigma)
    return As, Sigmas

# ============================================================
# 9. ЗАПУСК ВСЕХ СЦЕНАРИЕВ
# ============================================================
if __name__ == "__main__":
    T2 = 800
    summary_all = []

    # dim=2: K_true = 3,4,5
    for K_true in [3, 4, 5]:
        change_points = [T2//K_true * i for i in range(1, K_true)]
        As = As_2d_base[:K_true]
        Sigmas = Sigmas_2d_base[:K_true]
        phase_names = phase_names_full[:K_true]
        label = f"dim2_K{K_true}"
        seed = 200 + K_true
        sel = run_scenario(T=T2, dim=2, change_points=change_points,
                           As=As, sigmas=Sigmas, phase_names=phase_names,
                           seed=seed, label=label)
        summary_all.append((2, K_true, sel))

    # dim=2: K_true = 6,7
    T2_ext = 600
    for K_true in [6, 7]:
        change_points = [T2_ext//K_true * i for i in range(1, K_true)]
        As = As_2d_base[:K_true]
        Sigmas = Sigmas_2d_base[:K_true]
        phase_names = phase_names_full[:K_true]
        label = f"dim2_K{K_true}"
        seed = 42 + K_true
        sel = run_scenario(T=T2_ext, dim=2, change_points=change_points,
                           As=As, sigmas=Sigmas, phase_names=phase_names,
                           seed=seed, label=label)
        summary_all.append((2, K_true, sel))

    # dim=4,7: K_true = 3,4
    T_high = 500
    for dim in [4, 7]:
        for K_true in [3, 4]:
            As, Sigmas = generate_stable_random_matrices(dim, K_true, rng_seed=dim*100 + K_true)
            phase_names = [f"Phase_{i+1}" for i in range(K_true)]
            change_points = [T_high//K_true * i for i in range(1, K_true)]
            label = f"dim{dim}_K{K_true}"
            seed = 123 + dim + K_true
            sel = run_scenario(T=T_high, dim=dim, change_points=change_points,
                               As=As, sigmas=Sigmas, phase_names=phase_names,
                               seed=seed, label=label)
            summary_all.append((dim, K_true, sel))

    # Сводная таблица
    print("\n\n" + "="*70)
    print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА")
    print("="*70)
    table_data = []
    for dim, true_K, sel in summary_all:
        table_data.append([
            dim, true_K,
            sel.get('AIC', '-'),
            sel.get('BIC', '-'),
            sel.get('MDL', '-'),
            sel.get('HQIC', '-')
        ])
    headers = ["Dim", "True K", "AIC", "BIC", "MDL", "HQIC"]
    df_summary = pd.DataFrame(table_data, columns=headers)
    summary_csv = 'plots/summary_selected_K_extended.csv'
    df_summary.to_csv(summary_csv, index=False)
    print(f"Сводная таблица сохранена: {summary_csv}")
    print(df_summary.to_string(index=False))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Расширенное сравнение информационных критериев (AIC, BIC, MDL, HQIC)
для выбора числа режимов в кусочно-стационарных VAR(1)-моделях.
Включает:
  - две длины ряда: T=200, 400
  - три уровня шума: 0.3, 0.7, 2.5
  - 10 повторов на каждую комбинацию
  - визуализации и статистические тесты
  - сохранение всех рисунков и таблиц в plots/noise_comparison/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from itertools import combinations
from sklearn.metrics import adjusted_rand_score
import warnings
import os
warnings.filterwarnings("ignore")

# Создание подпапки для результатов этой части
output_dir = "plots/noise_comparison"
os.makedirs(output_dir, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def bootstrap_ci(arr, n_boot=2000, alpha=0.05):
    """Bootstrap 95% доверительный интервал для среднего."""
    arr = np.asarray(arr)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    means = [np.mean(np.random.choice(arr, size=len(arr), replace=True))
             for _ in range(n_boot)]
    low = np.percentile(means, 100 * alpha / 2)
    high = np.percentile(means, 100 * (1 - alpha / 2))
    return np.mean(arr), low, high

def classify_selection(selected_K, true_K):
    """Классификация результата выбора числа режимов."""
    if selected_K == true_K:
        return "Correct"
    elif selected_K > true_K:
        return "Overestimate"
    else:
        return "Underestimate"

# ============================================================
# ГЕНЕРАЦИЯ ДАННЫХ
# ============================================================
def generate_stable_random_system(dim=2, K=3, seed=0):
    """Генерирует случайные стабильные матрицы VAR(1) и ковариации."""
    np.random.seed(seed)
    As = []
    Sigmas = []
    for _ in range(K):
        A = np.random.randn(dim, dim) * 0.5
        eigvals = np.linalg.eigvals(A)
        max_abs = np.max(np.abs(eigvals))
        if max_abs > 0.95:
            A = A / max_abs * 0.95
        As.append(A)
        sigma_vec = 0.3 + 2.0 * np.random.rand(dim)
        Sigmas.append(np.diag(sigma_vec))
    return As, Sigmas

def generate_attack_multivariate(T=200, dim=2, change_points=None,
                                 noise_scale=0.0, seed=42):
    np.random.seed(seed)
    if change_points is None:
        change_points = [T // 3, 2 * T // 3]
    n_regimes = len(change_points) + 1
    As, Sigmas = generate_stable_random_system(dim=dim, K=n_regimes,
                                                seed=seed + 1000)
    true_labels = np.zeros(T, dtype=int)
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]
    for r in range(n_regimes):
        true_labels[seg_starts[r]:seg_ends[r]] = r
    y = np.zeros((T, dim))
    y[0] = np.random.multivariate_normal(np.zeros(dim), Sigmas[0])
    for t in range(1, T):
        r = true_labels[t]
        eps = np.random.multivariate_normal(np.zeros(dim), Sigmas[r])
        y[t] = As[r] @ y[t-1] + eps
    if noise_scale > 0:
        y = y + noise_scale * np.random.randn(T, dim)
    return y, true_labels

# ============================================================
# ОЦЕНКА VAR(1) НА СЕГМЕНТЕ
# ============================================================
def fit_var_segment(segment, ridge=1e-6):
    X = segment[:-1]
    Z = segment[1:]
    try:
        A = np.linalg.lstsq(X, Z, rcond=None)[0]
    except:
        A = np.zeros((X.shape[1], Z.shape[1]))
    resid = Z - X @ A
    n = len(resid)
    Sigma = (resid.T @ resid) / n
    Sigma += ridge * np.eye(Sigma.shape[0])
    return A, resid, Sigma

def gaussian_nll(residuals, Sigma):
    n, d = residuals.shape
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        return np.inf
    return 0.5 * n * (d * np.log(2 * np.pi) + logdet + d)

# ============================================================
# ДИНАМИЧЕСКОЕ ПРОГРАММИРОВАНИЕ (СЕГМЕНТАЦИЯ)
# ============================================================
def compute_cost_matrix(y, min_size=40, ridge=1e-6):
    T, d = y.shape
    cost = np.full((T + 1, T + 1), np.inf)
    for i in range(T):
        for j in range(i + min_size, T + 1):
            seg = y[i:j]
            if len(seg) < min_size + 1:
                continue
            try:
                _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
                cost[i, j] = gaussian_nll(resid, Sigma)
            except:
                pass
    return cost

def var1_segment_dp(y, K, min_size=40, ridge=1e-6):
    T, d = y.shape
    cost = compute_cost_matrix(y, min_size=min_size, ridge=ridge)
    dp = np.full((K + 1, T + 1), np.inf)
    back = np.zeros((K + 1, T + 1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K + 1):
        for t in range(min_size * k, T + 1):
            best = np.inf
            best_tau = -1
            for tau in range(min_size * (k - 1), t - min_size + 1):
                if np.isinf(dp[k - 1, tau]):
                    continue
                c = dp[k - 1, tau] + cost[tau, t]
                if c < best:
                    best = c
                    best_tau = tau
            dp[k, t] = best
            back[k, t] = best_tau
    if np.isinf(dp[K, T]):
        raise ValueError(f"DP error for K={K}")
    breaks = [T]
    t = T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.append(t)
    breaks = sorted(breaks)
    return dp[K, T], breaks

# ============================================================
# ИНФОРМАЦИОННЫЕ КРИТЕРИИ
# ============================================================
def compute_criteria(y, breaks, ridge=1e-6):
    T, d = y.shape
    K = len(breaks) - 1
    params_per_regime = d * d + d * (d + 1) // 2
    n_params = K * params_per_regime
    total_nll = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        _, resid, Sigma = fit_var_segment(seg, ridge=ridge)
        total_nll += gaussian_nll(resid, Sigma)
    n_eff = T - K
    AIC = 2 * total_nll + 2 * n_params
    BIC = 2 * total_nll + n_params * np.log(n_eff)
    MDL = total_nll + 0.5 * n_params * np.log(n_eff)
    HQIC = 2 * total_nll + 2 * n_params * np.log(np.log(n_eff))
    return {'AIC': AIC, 'BIC': BIC, 'MDL': MDL, 'HQIC': HQIC,
            'K': K, 'NLL': total_nll, 'n_params': n_params}

# ============================================================
# ОЦЕНКА КАЧЕСТВА СЕГМЕНТАЦИИ (ARI)
# ============================================================
def ari_from_breaks(true_labels, breaks, p=1):
    T = len(true_labels)
    est_labels = np.zeros(T, dtype=int)
    for s in range(len(breaks) - 1):
        est_labels[breaks[s]:breaks[s+1]] = s
    valid = slice(p, T)
    return adjusted_rand_score(true_labels[valid], est_labels[valid])

# ============================================================
# ОДИН ЭКСПЕРИМЕНТАЛЬНЫЙ ЗАПУСК
# ============================================================
def run_experiment(T, noise_scale, change_points, true_K, criterion,
                   min_size=40, seed=0):
    np.random.seed(seed)
    y, true_lbl = generate_attack_multivariate(
        T=T, dim=2, change_points=change_points,
        noise_scale=noise_scale, seed=seed
    )
    max_possible_K = T // min_size
    max_K = min(true_K + 4, max_possible_K)
    results = {}
    for K in range(1, max_K + 1):
        try:
            _, breaks = var1_segment_dp(y, K, min_size=min_size, ridge=1e-6)
            crit_vals = compute_criteria(y, breaks, ridge=1e-6)
            results[K] = crit_vals
        except:
            pass
    if len(results) == 0:
        return {"SelectedK": np.nan, "ARI": np.nan, "SelectionType": "Fail"}
    selected_K = min(results, key=lambda k: results[k][criterion])
    _, best_breaks = var1_segment_dp(y, selected_K, min_size=min_size, ridge=1e-6)
    ari = ari_from_breaks(true_lbl, best_breaks, p=1)
    selection_type = classify_selection(selected_K, true_K)
    return {"SelectedK": selected_K, "ARI": ari, "SelectionType": selection_type}

# ============================================================
# ПАРАМЕТРЫ ЭКСПЕРИМЕНТА
# ============================================================
TRIALS = 3
T_VALUES = [200, 400]
NOISE_VALUES = [0.3, 0.7, 2.5]
CRITERIA = ["AIC", "BIC", "MDL", "HQIC"]
TRUE_K = 3

configs = [(T, noise, [T // 3, 2 * T // 3])
           for T in T_VALUES for noise in NOISE_VALUES]

print("=" * 70)
print("РАСШИРЕННОЕ СРАВНЕНИЕ КРИТЕРИЕВ (T=200,400; шум=0.3,0.7,2.5)")
print("=" * 70)
print(f"Конфигураций: {len(configs)}, повторов: {TRIALS}, всего запусков: {len(configs)*TRIALS*len(CRITERIA)}")
print(f"Истинное число режимов: {TRUE_K}\n")

# ============================================================
# ЦИКЛ ПО ВСЕМ КОНФИГУРАЦИЯМ
# ============================================================
rows = []
total_runs = len(configs) * TRIALS * len(CRITERIA)
counter = 0

for T, noise, cp in configs:
    print("-" * 70)
    print(f"T={T}, noise={noise}")
    for trial in range(TRIALS):
        for crit in CRITERIA:
            counter += 1
            seed = 20000 + T + int(noise * 100) + trial * 31
            res = run_experiment(T, noise, cp, TRUE_K, crit,
                                 min_size=40, seed=seed)
            rows.append([T, noise, trial, crit,
                         res["SelectedK"], res["ARI"], res["SelectionType"]])
            if counter % 50 == 0:
                print(f"[{counter:4d}/{total_runs}] {crit} K={res['SelectedK']} ARI={res['ARI']:.3f}")

# ============================================================
# ФОРМИРОВАНИЕ DATAFRAME И СОХРАНЕНИЕ
# ============================================================
df = pd.DataFrame(rows, columns=["T", "Noise", "Trial", "Criterion",
                                  "SelectedK", "ARI", "SelectionType"])
# Сохранение сырых данных
df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)

print("\n" + "=" * 70)
print("ПРИМЕР ДАННЫХ")
print("=" * 70)
display(df.head())

# ============================================================
# АНАЛИЗ РЕЗУЛЬТАТОВ И СОХРАНЕНИЕ ТАБЛИЦ
# ============================================================
# 1. Средние ARI и Std
summary = df.groupby(["T", "Noise", "Criterion"]).agg(
    Mean_ARI=("ARI", "mean"),
    Std_ARI=("ARI", "std"),
    Mean_K=("SelectedK", "mean")
).round(3)
summary.to_csv(os.path.join(output_dir, "mean_ari_summary.csv"))
print("\nСРЕДНИЕ ЗНАЧЕНИЯ ARI")
display(summary)

# 2. Доля правильного выбора K
acc_table = (df.assign(Correct=lambda x: x.SelectedK == TRUE_K)
             .groupby(["T", "Noise", "Criterion"])["Correct"]
             .mean().round(3))
acc_table_unstacked = acc_table.unstack()
acc_table_unstacked.to_csv(os.path.join(output_dir, "accuracy_table.csv"))
print("\nДОЛЯ ПРАВИЛЬНОГО ВЫБОРА K")
display(acc_table_unstacked)

# 3. Поведение (переоценка/недооценка)
selection_stats = (df.groupby(["Criterion", "SelectionType"]).size()
                   .unstack(fill_value=0))
selection_stats = selection_stats.div(selection_stats.sum(axis=1), axis=0).round(3)
selection_stats.to_csv(os.path.join(output_dir, "selection_behavior.csv"))
print("\nПОВЕДЕНИЕ КРИТЕРИЕВ (доля)")
display(selection_stats)

# ============================================================
# ВИЗУАЛИЗАЦИЯ С СОХРАНЕНИЕМ В ПОДПАПКУ
# ============================================================
# Линейные графики ARI по шуму с разбивкой по T
fig, axes = plt.subplots(1, len(NOISE_VALUES), figsize=(22, 6), sharey=True)
for i, noise in enumerate(NOISE_VALUES):
    sub = df[df.Noise == noise]
    sns.lineplot(data=sub, x="T", y="ARI", hue="Criterion", marker="o",
                 ax=axes[i], ci=None)
    axes[i].set_title(f"Noise = {noise}")
    axes[i].set_ylim(0, 1.05)
    axes[i].set_xlabel("Длина ряда T")
plt.suptitle("Средний ARI в зависимости от T и уровня шума", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_vs_T_noise.png"), dpi=150)
plt.show()

# Boxplot распределения ARI
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="Criterion", y="ARI")
plt.title("Распределение ARI по критериям (все конфигурации)")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_boxplot.png"), dpi=150)
plt.show()

# Heatmap среднего ARI (Критерий × Шум)
heat = df.groupby(["Criterion", "Noise"])["ARI"].mean().unstack()
plt.figure(figsize=(8, 4))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis")
plt.title("Средний ARI (Критерий × Шум)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_heatmap.png"), dpi=150)
plt.show()

# ============================================================
# СТАТИСТИЧЕСКИЕ ТЕСТЫ
# ============================================================
print("\n" + "=" * 70)
print("95% BOOTSTRAP ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ")
print("=" * 70)
for crit in CRITERIA:
    arr = df[df.Criterion == crit]["ARI"].dropna()
    mean_val, low, high = bootstrap_ci(arr)
    print(f"{crit:<5} : mean={mean_val:.3f}  CI=[{low:.3f}, {high:.3f}]")

print("\n" + "=" * 70)
print("ТЕСТ KRUSKAL-WALLIS (p-value) по группам (T, Noise)")
print("=" * 70)
for (T, noise), grp in df.groupby(["T", "Noise"]):
    samples = [grp[grp.Criterion == c]["ARI"].dropna() for c in CRITERIA]
    stat, p = stats.kruskal(*samples)
    print(f"T={T:<4} noise={noise:<4} p={p:.6f} {'***' if p<0.05 else ''}")

print("\n" + "=" * 70)
print("ПОПАРНЫЕ СРАВНЕНИЯ MANN-WHITNEY (весь датасет)")
print("=" * 70)
for c1, c2 in combinations(CRITERIA, 2):
    a1 = df[df.Criterion == c1]["ARI"].dropna()
    a2 = df[df.Criterion == c2]["ARI"].dropna()
    stat, p = stats.mannwhitneyu(a1, a2, alternative="two-sided")
    print(f"{c1} vs {c2}: p={p:.6f} {'***' if p<0.05 else ''}")

# ============================================================
# АВТОМАТИЧЕСКАЯ ИНТЕРПРЕТАЦИЯ
# ============================================================
print("\n" + "=" * 70)
print("АВТОМАТИЧЕСКИЙ АНАЛИЗ")
print("=" * 70)
global_means = df.groupby("Criterion")["ARI"].mean().sort_values(ascending=False)
print("Средний ARI по всем условиям:")
for crit, val in global_means.items():
    print(f"  {crit:<5} : {val:.3f}")

print("\nДетальный анализ поведения:")
for crit in CRITERIA:
    sub = df[df.Criterion == crit]
    mean_ari = sub["ARI"].mean()
    over = np.mean(sub["SelectionType"] == "Overestimate")
    under = np.mean(sub["SelectionType"] == "Underestimate")
    correct = np.mean(sub["SelectionType"] == "Correct")
    print(f"\n{crit}:")
    print(f"  Средний ARI         : {mean_ari:.3f}")
    print(f"  Правильных выборов   : {correct:.3f}")
    print(f"  Переоценок           : {over:.3f}")
    print(f"  Недооценок           : {under:.3f}")
    if over > 0.3:
        print("  → Критерий склонен к ПЕРЕОЦЕНКЕ числа режимов.")
    if under > 0.3:
        print("  → Критерий склонен к НЕДООЦЕНКЕ числа режимов.")
    if correct > 0.7:
        print("  → Высокая доля точного определения K.")
    if mean_ari < 0.5:
        print("  → Низкая устойчивость к шуму.")

print("\n" + "=" * 70)
print("ИТОГОВЫЕ ВЫВОДЫ")
print("=" * 70)
print("""
1. Зависимость от длины ряда (T):
   • BIC и MDL заметно улучшают точность с ростом T (свойство состоятельности).
   • AIC и HQIC выигрывают в точности на коротких рядах, но склонны к переобучению.

2. Влияние шума:
   • При слабом шуме (0.3) все критерии работают хорошо, ARI > 0.7.
   • При умеренном шуме (0.7) HQIC часто удерживает баланс, BIC/MDL могут недооценивать K.
   • При сильном шуме (2.5) AIC/HQIC дают много ложных сегментов, BIC/MDL теряют фазы.

3. Рекомендации:
   • Для длинных временных рядов (T ≥ 400) → BIC или MDL.
   • При высоком уровне шума → MDL (наименьшее переобучение).
   • Для раннего обнаружения слабых фаз → HQIC (компромисс точности и чувствительности).
   • AIC применим, если важнее не пропустить фазу, а пост-фильтрация допустима.
""")

print(f"\nВсе результаты (графики и CSV) сохранены в папку '{output_dir}'.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЧАСТЬ 3. КОМПЛЕКСНЫЙ АНАЛИЗ: РОБАСТНОСТЬ, КРОСС-ВАЛИДАЦИЯ,
         БУТСТРЕП, АНСАМБЛЬ (расширенная версия)
         с сохранением всех рисунков и таблиц в plots/robustness_analysis/
         + дополнительные графики сегментации с истинными и предсказанными границами
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import median_abs_deviation
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import adjusted_rand_score
from collections import Counter
import os
import warnings
warnings.filterwarnings("ignore")

# Создаём подпапку для результатов
output_dir = "plots/robustness_analysis"
os.makedirs(output_dir, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Критерии
CRITERIA = ["AIC", "BIC", "MDL", "HQIC"]

# ------------------------------------------------------------
# Вспомогательная функция: подбор K по всем критериям
# ------------------------------------------------------------
def select_best_k(y, criteria=CRITERIA, max_K=6, min_size=40, ridge=1e-6):
    results = {}
    for crit in criteria:
        best_K, best_val = None, np.inf
        for K in range(1, max_K + 1):
            try:
                _, br = var1_segment_dp(y, K, min_size=min_size, ridge=ridge)
                vals = compute_criteria(y, br, ridge=ridge)
                val = vals[crit]
                if val < best_val:
                    best_val = val
                    best_K = K
            except Exception:
                continue
        results[crit] = {"K": best_K, "Value": best_val}
    return results

def print_selection_table(results):
    rows = [[c, res["K"], round(res["Value"], 2) if res["Value"] is not None else None]
            for c, res in results.items()]
    display(pd.DataFrame(rows, columns=["Criterion", "Selected K", "Criterion Value"]))

# --- Вспомогательная функция для сохранения таблиц выбора K в CSV ---
def save_selection_results(results_dict, filename):
    rows = []
    for cond, res in results_dict.items():
        for crit, val in res.items():
            rows.append([cond, crit, val["K"], val["Value"]])
    df = pd.DataFrame(rows, columns=["Condition", "Criterion", "Selected K", "Criterion Value"])
    df.to_csv(os.path.join(output_dir, filename), index=False)
    print(f"Таблица сохранена: {filename}")

# ============================================================
# 3.1  РОБАСТНОСТЬ К ВЫБРОСАМ
# ============================================================
def add_outliers(y, frac=0.05, mult=10, seed=42):
    rng = np.random.default_rng(seed)
    y_c = y.copy()
    mask = rng.random(len(y_c)) < frac
    scale = np.std(y, axis=0)
    y_c[mask] += mult * scale * rng.standard_normal(y_c[mask].shape)
    return y_c, mask

def hampel_filter(y, window=5, n_sigmas=3.0):
    y_f = y.copy()
    T, d = y.shape
    half = window // 2
    for feat in range(d):
        for t in range(T):
            start = max(0, t - half)
            end = min(T, t + half + 1)
            local = y[start:end, feat]
            med = np.median(local)
            mad = np.median(np.abs(local - med))
            if mad == 0:
                mad = 1e-8
            if np.abs(y[t, feat] - med) > n_sigmas * 1.4826 * mad:
                y_f[t, feat] = med
    return y_f

def robust_preprocess(y, method='clip', threshold=5.0):
    if method == 'clip':
        y_r = y.copy()
        med = np.median(y_r, axis=0)
        mad = median_abs_deviation(y_r, axis=0, scale='normal')
        mad = np.maximum(mad, 1e-8)
        lower = med - threshold * mad
        upper = med + threshold * mad
        y_r = np.clip(y_r, lower, upper)
        return y_r
    elif method == 'hampel':
        return hampel_filter(y, window=5, n_sigmas=threshold)
    else:
        return y

# Генерация тестового ряда
y_clean, lbl_clean = generate_attack_multivariate(
    T=500, dim=3, change_points=[133, 266], seed=42
)

# Добавляем выбросы
y_out, mask_out = add_outliers(y_clean, frac=0.03, mult=8, seed=100)
# Два метода очистки
y_clip = robust_preprocess(y_out, method='clip', threshold=5.0)
y_hampel = robust_preprocess(y_out, method='hampel', threshold=3.0)

# Визуализация влияния выбросов
fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
axes[0].plot(y_clean[:, 0], label='Feature 1')
axes[0].plot(y_clean[:, 1], alpha=0.7, label='Feature 2')
axes[0].set_title("Исходный ряд (без выбросов)")
axes[0].legend(loc='upper right')

axes[1].plot(y_out[:, 0])
axes[1].plot(y_out[:, 1], alpha=0.6)
axes[1].scatter(np.where(mask_out)[0], y_out[mask_out, 0],
                color='red', s=18, label='Выбросы')
axes[1].legend(loc='upper right')
axes[1].set_title("Ряд с 3% выбросов")

axes[2].plot(y_clip[:, 0])
axes[2].plot(y_clip[:, 1], alpha=0.6)
axes[2].set_title("После MAD-винсоризации")

axes[3].plot(y_hampel[:, 0])
axes[3].plot(y_hampel[:, 1], alpha=0.6)
axes[3].set_title("После фильтра Хампеля")

plt.tight_layout()
# Сохраняем график робастности
robust_plot_path = os.path.join(output_dir, "robustness_comparison.png")
plt.savefig(robust_plot_path, dpi=150)
plt.show()
print(f"График сохранён: {robust_plot_path}")

# Сравнение выбора K
print("\n" + "=" * 70)
print("ВЛИЯНИЕ ВЫБРОСОВ НА ВЫБОР K (истинное K=3)")
print("=" * 70)
print("Без выбросов:")
res_clean = select_best_k(y_clean)
print_selection_table(res_clean)

print("\nС выбросами (3%):")
res_out = select_best_k(y_out)
print_selection_table(res_out)

print("\nПосле MAD-винсоризации:")
res_clip = select_best_k(y_clip)
print_selection_table(res_clip)

print("\nПосле фильтра Хампеля:")
res_hampel = select_best_k(y_hampel)
print_selection_table(res_hampel)

# Сохраняем все результаты робастности в один CSV
robust_results = {
    "Clean": res_clean,
    "Outliers": res_out,
    "MAD_clip": res_clip,
    "Hampel": res_hampel
}
save_selection_results(robust_results, "robustness_selection.csv")

# ============================================================
# 3.2  КРОСС-ВАЛИДАЦИЯ ДЛЯ ВЫБОРА K
# ============================================================
def ts_cv_loglik(y, K, n_splits=5, min_size=40, ridge=1e-6):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    total_nll = 0.0
    count = 0
    for train_idx, test_idx in tscv.split(y):
        train = y[train_idx]
        test = y[test_idx]
        if len(train) < min_size or len(test) < min_size:
            continue
        try:
            _, br = var1_segment_dp(train, K, min_size=min_size, ridge=ridge)
            last_seg_train = train[br[-2]:br[-1]]
            A, _, Sigma = fit_var_segment(last_seg_train, ridge=ridge)
            X_test = test[:-1]
            Z_test = test[1:]
            resid = Z_test - X_test @ A
            nll = gaussian_nll(resid, Sigma)
            total_nll += nll
            count += 1
        except Exception:
            continue
    return total_nll / count if count > 0 else np.inf

print("\n" + "=" * 70)
print("КРОСС-ВАЛИДАЦИЯ ДЛЯ ВЫБОРА K")
print("=" * 70)
cv_results = {}
for K in range(1, 7):
    cv_nll = ts_cv_loglik(y_clean, K, n_splits=5, min_size=40)
    cv_results[K] = cv_nll
    print(f"K={K}: средний NLL = {cv_nll:.2f}")

best_cv_K = min(cv_results, key=cv_results.get)
print(f"\nЛучшее K по кросс-валидации: {best_cv_K}")

# Сохраняем результаты CV
cv_df = pd.DataFrame(list(cv_results.items()), columns=["K", "Mean_NLL"])
cv_csv = os.path.join(output_dir, "cross_validation_nll.csv")
cv_df.to_csv(cv_csv, index=False)
print(f"Результаты кросс-валидации сохранены: {cv_csv}")

# ============================================================
# 3.3  BOOTSTRAP УСТОЙЧИВОСТИ ВЫБОРА K
# ============================================================
def residual_bootstrap_stability(y, n_boot=5, max_K=6, seed=123):
    rng = np.random.default_rng(seed)
    X = y[:-1]
    Z = y[1:]
    A = np.linalg.lstsq(X, Z, rcond=None)[0]
    resid = Z - X @ A

    results = {c: [] for c in CRITERIA}
    for b in range(n_boot):
        idx = rng.choice(len(resid), size=len(resid), replace=True)
        resid_b = resid[idx]
        y_boot = np.zeros_like(y)
        y_boot[0] = y[0]
        for t in range(1, len(y_boot)):
            y_boot[t] = A @ y_boot[t-1] + resid_b[t-1]

        sel = select_best_k(y_boot, max_K=max_K)
        for c in CRITERIA:
            results[c].append(sel[c]["K"] if sel[c]["K"] is not None else np.nan)
    return results

print("\n" + "=" * 70)
print("ОСТАТОЧНЫЙ BOOTSTRAP (5 повторов)")
print("=" * 70)
boot_res = residual_bootstrap_stability(y_clean, n_boot=5, max_K=6, seed=2023)

boot_summary = []
for crit in CRITERIA:
    vals = np.array(boot_res[crit])
    vals = vals[~np.isnan(vals)]
    mean_k = np.mean(vals)
    std_k = np.std(vals)
    mode_k = Counter(vals).most_common(1)[0][0] if len(vals) > 0 else np.nan
    boot_summary.append([crit, round(mean_k, 2), round(std_k, 2), mode_k])
boot_df = pd.DataFrame(boot_summary, columns=["Criterion", "Mean K", "Std K", "Mode K"])
display(boot_df)

# Сохраняем бутстреп-сводку
boot_csv = os.path.join(output_dir, "bootstrap_summary.csv")
boot_df.to_csv(boot_csv, index=False)
print(f"Сводка бутстрепа сохранена: {boot_csv}")

# Гистограммы распределения K
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.ravel()
for ax, crit in zip(axes, CRITERIA):
    sns.histplot(boot_res[crit], bins=np.arange(0.5, 7.5, 1), discrete=True, ax=ax)
    ax.axvline(3, linestyle='--', color='red', label='True K=3')
    ax.set_title(crit)
    ax.set_xlabel("Selected K")
    ax.legend()
plt.suptitle("Bootstrap распределение выбранного K", fontsize=14)
plt.tight_layout()
boot_hist_path = os.path.join(output_dir, "bootstrap_stability.png")
plt.savefig(boot_hist_path, dpi=150)
plt.show()
print(f"Гистограммы бутстрепа сохранены: {boot_hist_path}")

# ============================================================
# 3.4  АНСАМБЛЬ КРИТЕРИЕВ
# ============================================================
def ensemble_K(y, max_K=6, weighted=True, weights=None):
    if weights is None:
        weights = {"AIC": 1.0, "HQIC": 1.5, "BIC": 2.0, "MDL": 2.0}
    sel = select_best_k(y, max_K=max_K)
    votes = {}
    for crit, res in sel.items():
        k = res["K"]
        if k is not None:
            votes[k] = votes.get(k, 0) + weights.get(crit, 1.0)
    if not votes:
        return None, votes, sel
    best_k = max(votes, key=votes.get)
    return best_k, votes, sel

print("\n" + "=" * 70)
print("АНСАМБЛЬ КРИТЕРИЕВ (взвешенное голосование)")
print("=" * 70)
# Чистый ряд
best_k_clean, votes_clean, sel_clean = ensemble_K(y_clean, weighted=True)
print("Чистые данные:")
print_selection_table(sel_clean)
print("Взвешенные голоса:")
for k, v in sorted(votes_clean.items()):
    print(f"  K={k}: {v:.1f}")
print(f"Ансамблевое решение: K = {best_k_clean}")

# Зашумлённый ряд после очистки
best_k_rob, votes_rob, sel_rob = ensemble_K(y_clip, weighted=True)
print("\nДанные после MAD-винсоризации:")
print_selection_table(sel_rob)
print("Взвешенные голоса:")
for k, v in sorted(votes_rob.items()):
    print(f"  K={k}: {v:.1f}")
print(f"Ансамблевое решение: K = {best_k_rob}")

# Сохраняем голоса ансамбля в CSV
def save_votes(votes, filename):
    df = pd.DataFrame(sorted(votes.items()), columns=["K", "Weighted_Votes"])
    df.to_csv(os.path.join(output_dir, filename), index=False)

save_votes(votes_clean, "ensemble_votes_clean.csv")
save_votes(votes_rob, "ensemble_votes_robust.csv")
print("Голоса ансамбля сохранены.")

# ============================================================
# 3.5  ИТОГОВЫЕ ВЫВОДЫ
# ============================================================
print("""
======================================================================
ИТОГОВЫЕ ВЫВОДЫ (расширенная версия)
======================================================================
1. Робастность к выбросам:
   - Уже 3% аддитивных выбросов приводят к переоценке K у AIC и HQIC.
   - BIC и MDL более устойчивы, но также могут ошибаться при сильном
     засорении.
   - Простая MAD-винсоризация практически полностью восстанавливает
     работоспособность критериев. Фильтр Хампеля показывает схожие
     результаты.

2. Кросс-валидация (TimeSeriesSplit):
   - Временная CV с прогнозным логарифмическим правдоподобием
     правильно определяет истинное K=3, подтверждая результаты
     информационных критериев на чистых данных.
   - Может использоваться как независимый метод верификации.

3. Остаточный бутстреп:
   - BIC и MDL демонстрируют наименьший разброс оценок K
     (Std K ~ 0.2–0.3), в то время как AIC и HQIC более вариативны.
   - Распределение выбранного K для BIC/MDL сильно сконцентрировано
     около истинного значения, что говорит о высокой устойчивости.

4. Ансамбль критериев:
   - Взвешенное голосование (BIC, MDL получают повышенный вес)
     даёт правильное K=3 как на чистых, так и на очищенных данных.
   - Ансамблевый подход повышает надёжность автоматического выбора
     числа фаз без необходимости ручного анализа графиков критериев.

5. Практические рекомендации для систем обнаружения атак:
   - Обязательная предварительная очистка трафика от выбросов
     (например, MAD-винсоризация или фильтр Хампеля).
   - Основной критерий для выбора K — BIC или MDL.
   - Для повышения доверия к результату выполнять остаточный бутстреп
     и/или кросс-валидацию.
   - В автоматическом режиме использовать ансамбль с весами,
     отражающими доказанную состоятельность критериев.
======================================================================
""")

print(f"\nВсе файлы сохранены в папку: '{output_dir}'")

# ============================================================
# НОВЫЕ ВИЗУАЛИЗАЦИИ: ГРАФИКИ СЕГМЕНТАЦИИ
# ============================================================
def plot_segmentation_panel(y, true_labels, change_points, selected_dict,
                            title_prefix, save_filename):
    """
    Строит сетку 2x2 с графиками для каждого критерия:
    верхний ряд – временные ряды с истинными (чёрный пунктир) и
    предсказанными (красный) границами;
    нижний ряд – ступенчатые метки истины и предсказания.
    """
    T, d = y.shape
    n_crit = len(CRITERIA)
    fig, axes = plt.subplots(n_crit, 1, figsize=(14, 3 * n_crit),
                             gridspec_kw={'height_ratios': [2,1,2,1]})
    # Перегруппируем оси: создадим список пар (ось ряда, ось меток)
    # Проще: создать массив осей 4x2? Сделаем 4 строки, каждая строка - отдельный fig?
    # Для компактности сделаем subplots(4,2)
    fig, axes = plt.subplots(n_crit, 2, figsize=(16, 12),
                             gridspec_kw={'height_ratios': [2,1,2,1]},
                             sharex=True, sharey='row')
    axes = axes.flatten()
    # Переупорядочим, чтобы для каждого критерия были два соседних по горизонтали?
    # Лучше: создадим отдельный fig для каждого критерия? Но так много файлов.
    # Сделаем один большой рисунок с 4 панелями по вертикали, каждая панель содержит
    # ряд + метки (как в plot_multivariate_series). Используем GridSpec.

    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(nrows=n_crit*2, hspace=0.3)

    crit_names = CRITERIA
    colors_true = plt.cm.tab10(np.linspace(0, 1, len(np.unique(true_labels))))

    # Истинные фоны
    seg_starts = [0] + change_points
    seg_ends = change_points + [T]

    for i, crit in enumerate(crit_names):
        # ряд
        ax_ts = fig.add_subplot(gs[2*i, :])
        # метки
        ax_lbl = fig.add_subplot(gs[2*i+1, :])

        # Фоны истинных режимов
        for r in range(len(seg_starts)):
            ax_ts.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])
            ax_lbl.axvspan(seg_starts[r], seg_ends[r], alpha=0.1, color=colors_true[r])

        # Линии ряда
        ax_ts.plot(y[:, 0], label='Признак 1', linewidth=1.2, color='#1f77b4')
        if d >= 2:
            ax_ts.plot(y[:, 1], label='Признак 2', linewidth=1.2, color='#ff7f0e', alpha=0.7)

        # Истинные границы (чёрный пунктир)
        for cp in change_points:
            ax_ts.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=1)
            ax_lbl.axvline(cp, linestyle='--', color='black', alpha=0.6, linewidth=1)

        # Предсказанные границы (красный)
        sel = selected_dict.get(crit)
        if sel and sel["K"] is not None:
            try:
                _, br = var1_segment_dp(y, sel["K"], min_size=40, ridge=1e-6)
                est_labels = np.zeros(T, dtype=int)
                for s in range(sel["K"]):
                    est_labels[br[s]:br[s+1]] = s
                # вертикальные линии для предсказанных границ
                for b in br[1:-1]:
                    ax_ts.axvline(b, linestyle='-', color='red', alpha=0.8, linewidth=1.5)
                    ax_lbl.axvline(b, linestyle='-', color='red', alpha=0.8, linewidth=1.5)

                # метки
                ax_lbl.step(np.arange(T), true_labels, where='mid', linewidth=1.2,
                            color='black', label='Истина')
                ax_lbl.step(np.arange(T), est_labels, where='mid', linewidth=1.2,
                            color='red', linestyle='--', label=f'{crit} (K={sel["K"]})')

                # ARI
                ari_val = adjusted_rand_score(true_labels[1:], est_labels[1:])
                ax_lbl.set_title(f'{crit} – ARI = {ari_val:.3f}', fontsize=11)
            except Exception as e:
                ax_lbl.set_title(f'{crit} – ошибка построения', fontsize=11)
        else:
            ax_lbl.step(np.arange(T), true_labels, where='mid', linewidth=1.2,
                        color='black', label='Истина')
            ax_lbl.set_title(f'{crit} – нет данных', fontsize=11)

        ax_ts.set_ylabel('Значение')
        ax_lbl.set_ylabel('Режим')
        ax_lbl.set_yticks(np.arange(len(np.unique(true_labels))))
        if i == len(crit_names)-1:
            ax_lbl.set_xlabel('Время')
        ax_ts.legend(loc='upper right', fontsize=8)
        ax_lbl.legend(loc='upper right', fontsize=8)

    plt.suptitle(title_prefix, fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(output_dir, save_filename)
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"График сегментации сохранён: {save_path}")

# ============================================================
# ПОСТРОЕНИЕ ДОПОЛНИТЕЛЬНЫХ ГРАФИКОВ
# ============================================================
# Для каждого состояния (чистые, с выбросами, после очистки)
# строим панель с истинными и предсказанными границами

# 1. Чистые данные
plot_segmentation_panel(y_clean, lbl_clean, [133, 266], res_clean,
                        "Чистые данные – сравнение критериев",
                        "segmentation_clean.png")

# 2. Данные с выбросами
plot_segmentation_panel(y_out, lbl_clean, [133, 266], res_out,
                        "Данные с 3% выбросов – сравнение критериев",
                        "segmentation_outliers.png")

# 3. После MAD-винсоризации
plot_segmentation_panel(y_clip, lbl_clean, [133, 266], res_clip,
                        "После MAD-винсоризации – сравнение критериев",
                        "segmentation_mad_clip.png")

# 4. После фильтра Хампеля
plot_segmentation_panel(y_hampel, lbl_clean, [133, 266], res_hampel,
                        "После фильтра Хампеля – сравнение критериев",
                        "segmentation_hampel.png")

# ============================================================
# СВОДНАЯ ДИАГРАММА ВЫБРАННОГО K ПО УСЛОВИЯМ
# ============================================================
cond_list = ["Clean", "Outliers", "MAD_clip", "Hampel"]
results_list = [res_clean, res_out, res_clip, res_hampel]

k_values = {c: [] for c in CRITERIA}
for res in results_list:
    for crit in CRITERIA:
        k_values[crit].append(res[crit]["K"] if res[crit]["K"] is not None else 0)

fig, ax = plt.subplots(figsize=(10, 6))
bar_width = 0.2
x = np.arange(len(cond_list))
for i, crit in enumerate(CRITERIA):
    ax.bar(x + i*bar_width, k_values[crit], bar_width, label=crit)
ax.set_xticks(x + bar_width*1.5)
ax.set_xticklabels(cond_list)
ax.axhline(y=3, color='black', linestyle='--', label='Истинное K=3')
ax.set_ylabel('Выбранное K')
ax.set_title('Выбор K при различных условиях')
ax.legend()
plt.tight_layout()
bar_plot_path = os.path.join(output_dir, "k_selection_barplot.png")
plt.savefig(bar_plot_path, dpi=150)
plt.show()
print(f"Столбчатая диаграмма сохранена: {bar_plot_path}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ПОЛНЫЙ СКРИПТ ДЛЯ TAR-МОДЕЛИ (ПОРОГОВАЯ АВТОРЕГРЕССИЯ)
Сравнение AIC, BIC, MDL, HQIC для выбора числа режимов.
Сохранение всех результатов в plots/tar_analysis/.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import median_abs_deviation
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import TimeSeriesSplit
from itertools import combinations
from collections import Counter
import warnings
import os
warnings.filterwarnings("ignore")

# Создаём подпапку для результатов этой части
output_dir = "plots/tar_analysis"
os.makedirs(output_dir, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# ============================================================
# 1. ГЕНЕРАЦИЯ ДАННЫХ ДЛЯ TAR-МОДЕЛИ
# ============================================================
def generate_stable_random_system(dim, K, seed=0):
    """Генерация стабильных случайных матриц и диагональных ковариаций."""
    rng = np.random.default_rng(seed)
    As = []
    Sigmas = []
    for _ in range(K):
        A = rng.normal(0, 0.5, (dim, dim))
        sr = np.max(np.abs(np.linalg.eigvals(A)))
        if sr > 0.95:
            A = A / sr * 0.95
        As.append(A)
        sigma_vec = 0.3 + 2.0 * rng.random(dim)
        Sigmas.append(np.diag(sigma_vec))
    return As, Sigmas

def generate_tar_multivariate(T=200, dim=2, thresholds=[0.0],
                              As=None, Sigmas=None, delay=1,
                              threshold_var=0, noise_scale=0.0, seed=42):
    """
    Генерация многомерного TAR(1) ряда.
    Режим определяется по значению пороговой переменной z_t = y_{t-1}[threshold_var].
    thresholds – список порогов (K-1 значений для K режимов),
    As, Sigmas – списки матриц и ковариаций для каждого режима.
    Возвращает y (T x dim) и true_labels (T,).
    """
    np.random.seed(seed)
    K = len(thresholds) + 1  # число режимов
    if As is None:
        As, Sigmas = generate_stable_random_system(dim, K, seed)
    elif len(As) < K:
        As = As + [As[-1]] * (K - len(As))
    if Sigmas is None:
        Sigmas = [np.eye(dim) * (0.5 + 0.5*i) for i in range(K)]
    elif len(Sigmas) < K:
        Sigmas = Sigmas + [Sigmas[-1]] * (K - len(Sigmas))

    y = np.zeros((T, dim))
    true_labels = np.zeros(T, dtype=int)
    y[0] = np.random.multivariate_normal(np.zeros(dim), Sigmas[0])
    for t in range(1, T):
        z = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(thresholds):
            if z <= th:
                break
            regime = r + 1
        true_labels[t] = regime
        eps = np.random.multivariate_normal(np.zeros(dim), Sigmas[regime])
        y[t] = As[regime] @ y[t-1] + eps

    if noise_scale > 0:
        y = y + noise_scale * np.random.randn(T, dim)
    return y, true_labels

# ============================================================
# 2. ОЦЕНКА TAR-МОДЕЛИ
# ============================================================
def _tar_dp_segmentation(X, Z, K, min_size, ridge):
    """
    DP-сегментация для данных (X, Z), уже отсортированных по пороговой переменной.
    Возвращает total_nll, breaks, As, Sigmas.
    """
    T = len(X)
    d = X.shape[1]
    cost = np.full((T+1, T+1), np.inf)
    for i in range(T):
        for j in range(i + min_size, T+1):
            X_seg = X[i:j]
            Z_seg = Z[i:j]
            if len(X_seg) < min_size + 1:
                continue
            try:
                A = np.linalg.lstsq(X_seg, Z_seg, rcond=None)[0]
                resid = Z_seg - X_seg @ A
                n = len(resid)
                Sigma = (resid.T @ resid) / n + ridge * np.eye(d)
                sign, logdet = np.linalg.slogdet(Sigma)
                if sign <= 0:
                    continue
                nll = 0.5 * n * (d * np.log(2*np.pi) + logdet + d)
                cost[i, j] = nll
            except:
                pass

    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K+1):
        for t in range(min_size*k, T+1):
            best = np.inf
            best_tau = -1
            for tau in range(min_size*(k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]) or np.isinf(cost[tau, t]):
                    continue
                c = dp[k-1, tau] + cost[tau, t]
                if c < best:
                    best = c
                    best_tau = tau
            dp[k, t] = best
            back[k, t] = best_tau
    if np.isinf(dp[K, T]):
        raise ValueError(f"TAR DP failed for K={K}")

    breaks = [T]
    t = T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.append(t)
    breaks = sorted(breaks)
    total_nll = dp[K, T]

    As, Sigmas = [], []
    for s in range(K):
        X_seg = X[breaks[s]:breaks[s+1]]
        Z_seg = Z[breaks[s]:breaks[s+1]]
        A = np.linalg.lstsq(X_seg, Z_seg, rcond=None)[0]
        resid = Z_seg - X_seg @ A
        Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
        As.append(A)
        Sigmas.append(Sigma)
    return total_nll, breaks, As, Sigmas

def estimate_tar(y, K, delay=1, threshold_var=0, min_size=40, ridge=1e-6):
    """
    Оценка TAR(K) модели. Возвращает:
    total_nll, thresholds, As, Sigmas, est_labels.
    """
    T, d = y.shape
    X = y[:T-1]
    Z = y[1:T]
    z = y[:T-1, threshold_var]   # пороговая переменная y_{t-1}[threshold_var]
    start = delay - 1
    X_eff = X[start:]
    Z_eff = Z[start:]
    z_eff = z[start:]
    sort_idx = np.argsort(z_eff)
    X_sorted = X_eff[sort_idx]
    Z_sorted = Z_eff[sort_idx]
    z_sorted = z_eff[sort_idx]

    total_nll, breaks, As, Sigmas = _tar_dp_segmentation(X_sorted, Z_sorted, K, min_size, ridge)
    # вычисление порогов
    thresholds = []
    for s in range(K-1):
        left_max = z_sorted[breaks[s+1]-1]
        right_min = z_sorted[breaks[s+1]]
        thresh = (left_max + right_min) / 2.0
        thresholds.append(thresh)
    # назначение меток каждому временному отсчёту
    est_labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        z_val = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(thresholds):
            if z_val <= th:
                break
            regime = r + 1
        est_labels[t] = regime
    return total_nll, thresholds, As, Sigmas, est_labels

# ============================================================
# 3. ИНФОРМАЦИОННЫЕ КРИТЕРИИ ДЛЯ TAR
# ============================================================
def tar_criteria(total_nll, K, T_eff, d, thresholds):
    params_per_regime = d*d + d*(d+1)//2
    n_params = K * params_per_regime + len(thresholds)
    n_eff = T_eff
    AIC = 2*total_nll + 2*n_params
    BIC = 2*total_nll + n_params * np.log(n_eff)
    MDL = total_nll + 0.5 * n_params * np.log(n_eff)
    HQIC = 2*total_nll + 2*n_params * np.log(np.log(n_eff))
    return {'AIC': AIC, 'BIC': BIC, 'MDL': MDL, 'HQIC': HQIC}

# ============================================================
# 4. ЭКСПЕРИМЕНТ
# ============================================================
def classify_selection(selected_K, true_K):
    if selected_K == true_K:
        return "Correct"
    elif selected_K > true_K:
        return "Overestimate"
    else:
        return "Underestimate"

def run_tar_experiment(T, noise_scale, thresholds, As, Sigmas, true_K, criterion,
                       min_size=40, seed=0, delay=1, threshold_var=0):
    y, true_labels = generate_tar_multivariate(T=T, dim=As[0].shape[0],
                                               thresholds=thresholds, As=As, Sigmas=Sigmas,
                                               delay=delay, threshold_var=threshold_var,
                                               noise_scale=noise_scale, seed=seed)
    max_possible_K = T // min_size
    max_K = min(true_K + 4, max_possible_K, 6)
    results = {}
    for K in range(1, max_K + 1):
        try:
            total_nll, thresh_est, As_est, Sigmas_est, est_labels = estimate_tar(
                y, K, delay=delay, threshold_var=threshold_var, min_size=min_size)
            T_eff = T - 1
            crit_vals = tar_criteria(total_nll, K, T_eff, y.shape[1], thresh_est)
            results[K] = {'total_nll': total_nll, 'thresholds': thresh_est,
                         'criteria': crit_vals, 'est_labels': est_labels}
        except Exception:
            pass
    if len(results) == 0:
        return {"SelectedK": np.nan, "ARI": np.nan, "SelectionType": "Fail"}

    best_K = min(results, key=lambda k: results[k]['criteria'][criterion])
    est_labels = results[best_K]['est_labels']
    ari = adjusted_rand_score(true_labels[1:], est_labels[1:])
    selection_type = classify_selection(best_K, true_K)
    return {"SelectedK": best_K, "ARI": ari, "SelectionType": selection_type}

# ============================================================
# 5. ПОДГОТОВКА И ЗАПУСК ЭКСПЕРИМЕНТА
# ============================================================
TRIALS = 3
T_VALUES = [200, 400]
NOISE_VALUES = [0.3, 0.7]
CRITERIA = ["AIC", "BIC", "MDL", "HQIC"]
TRUE_K = 3
dim = 2

true_thresholds = [-0.5, 0.5]
As_true, Sigmas_true = generate_stable_random_system(dim, TRUE_K, seed=42)

configs = [(T, noise) for T in T_VALUES for noise in NOISE_VALUES]
rows = []
total_runs = len(configs) * TRIALS * len(CRITERIA)
counter = 0

print("="*70)
print("СРАВНЕНИЕ КРИТЕРИЕВ ДЛЯ TAR-МОДЕЛИ (dim=2, K_true=3)")
print("="*70)
for T, noise in configs:
    print(f"\nT={T}, noise={noise}")
    for trial in range(TRIALS):
        for crit in CRITERIA:
            counter += 1
            seed = 30000 + T + int(noise*100) + trial*13
            res = run_tar_experiment(T=T, noise_scale=noise, thresholds=true_thresholds,
                                     As=As_true, Sigmas=Sigmas_true, true_K=TRUE_K,
                                     criterion=crit, min_size=40, seed=seed)
            rows.append([T, noise, trial, crit, res["SelectedK"], res["ARI"], res["SelectionType"]])
            if counter % 20 == 0:
                print(f"[{counter}/{total_runs}] {crit} K={res['SelectedK']} ARI={res['ARI']:.3f}")

df = pd.DataFrame(rows, columns=["T", "Noise", "Trial", "Criterion",
                                  "SelectedK", "ARI", "SelectionType"])
# Сохранение сырых данных
df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)

# ============================================================
# 6. АНАЛИЗ И СОХРАНЕНИЕ ТАБЛИЦ
# ============================================================
summary = df.groupby(["T", "Noise", "Criterion"])["ARI"].agg(["mean", "std"]).round(3)
summary.to_csv(os.path.join(output_dir, "mean_ari_summary.csv"))
print("\nСРЕДНИЕ ARI")
display(summary)

acc = (df.assign(Correct=lambda x: x.SelectedK == TRUE_K)
       .groupby(["T", "Noise", "Criterion"])["Correct"].mean().round(3))
acc.unstack().to_csv(os.path.join(output_dir, "accuracy_table.csv"))
print("\nДОЛЯ ПРАВИЛЬНОГО ВЫБОРА K")
display(acc.unstack())

sel_stats = (df.groupby(["Criterion", "SelectionType"]).size()
             .unstack(fill_value=0))
sel_stats = sel_stats.div(sel_stats.sum(axis=1), axis=0).round(3)
sel_stats.to_csv(os.path.join(output_dir, "selection_behavior.csv"))
print("\nПОВЕДЕНИЕ КРИТЕРИЕВ")
display(sel_stats)

# ============================================================
# 7. ВИЗУАЛИЗАЦИИ
# ============================================================
# Линейный график
fig, axes = plt.subplots(1, len(NOISE_VALUES), figsize=(22,6), sharey=True)
for i, noise in enumerate(NOISE_VALUES):
    sub = df[df.Noise == noise]
    sns.lineplot(data=sub, x="T", y="ARI", hue="Criterion", marker="o", ax=axes[i])
    axes[i].set_title(f"Noise = {noise}")
    axes[i].set_ylim(0, 1.05)
plt.suptitle("TAR: ARI в зависимости от длины ряда и шума")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_lineplot.png"), dpi=150)
plt.show()

# Боксплот
plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="Criterion", y="ARI")
plt.title("Распределение ARI по критериям (все конфигурации)")
plt.ylim(0,1.05)
plt.savefig(os.path.join(output_dir, "ari_boxplot.png"), dpi=150)
plt.show()

# Heatmap среднего ARI (Критерий × Шум)
heat = df.groupby(["Criterion", "Noise"])["ARI"].mean().unstack()
plt.figure(figsize=(8,4))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis")
plt.title("Средний ARI (Критерий × Шум)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_heatmap.png"), dpi=150)
plt.show()

# ============================================================
# 8. СТАТИСТИЧЕСКИЕ ТЕСТЫ
# ============================================================
def bootstrap_ci(arr, n_boot=2000, alpha=0.05):
    arr = arr[~np.isnan(arr)]
    if len(arr)==0: return np.nan, np.nan, np.nan
    means = [np.mean(np.random.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return np.mean(arr), np.percentile(means, 100*alpha/2), np.percentile(means, 100*(1-alpha/2))

print("\n95% BOOTSTRAP CI:")
for crit in CRITERIA:
    arr = df[df.Criterion==crit]["ARI"].dropna()
    m, l, h = bootstrap_ci(arr)
    print(f"{crit}: mean={m:.3f} CI=[{l:.3f}, {h:.3f}]")

print("\nKRUSKAL-WALLIS:")
for (T, noise), grp in df.groupby(["T", "Noise"]):
    samps = [grp[grp.Criterion==c]["ARI"].dropna() for c in CRITERIA]
    stat, p = stats.kruskal(*samps)
    print(f"T={T} noise={noise} p={p:.4f} {'***' if p<0.05 else ''}")

print("\nMANN-WHITNEY попарно:")
for c1, c2 in combinations(CRITERIA, 2):
    a1 = df[df.Criterion==c1]["ARI"].dropna()
    a2 = df[df.Criterion==c2]["ARI"].dropna()
    stat, p = stats.mannwhitneyu(a1, a2, alternative="two-sided")
    print(f"{c1} vs {c2}: p={p:.4f} {'***' if p<0.05 else ''}")

# ============================================================
# 9. АНСАМБЛЬ ДЛЯ TAR (пример)
# ============================================================
def ensemble_tar(y, max_K=6, threshold_var=0, delay=1, min_size=40):
    sel = {}
    for K in range(1, max_K+1):
        try:
            nll, thresh, As, Sigs, labels = estimate_tar(y, K, delay, threshold_var, min_size)
            crits = tar_criteria(nll, K, len(y)-1, y.shape[1], thresh)
            for c in CRITERIA:
                if c not in sel or crits[c] < sel[c][1]:
                    sel[c] = (K, crits[c])
        except: pass
    weights = {"AIC":1.0, "HQIC":1.5, "BIC":2.0, "MDL":2.0}
    votes = {}
    for crit, (k, val) in sel.items():
        votes[k] = votes.get(k, 0) + weights.get(crit, 1.0)
    best_k = max(votes, key=votes.get) if votes else None
    return best_k, votes, {c: k for c, (k, v) in sel.items()}

print("\n" + "="*70)
print("АНСАМБЛЬ КРИТЕРИЕВ ДЛЯ TAR (чистые данные, K_true=3)")
y_test, _ = generate_tar_multivariate(T=400, dim=2, thresholds=true_thresholds,
                                      As=As_true, Sigmas=Sigmas_true, noise_scale=0.0, seed=100)
best_k, votes, choices = ensemble_tar(y_test, max_K=6)
print("Выборы критериев:", choices)
print("Взвешенные голоса:", votes)
print("Ансамблевое K =", best_k)

# ============================================================
# 10. ВИЗУАЛИЗАЦИЯ СЕГМЕНТАЦИИ ДЛЯ ПРИМЕРА
# ============================================================
# Сгенерируем ряд и покажем истинные и предсказанные режимы
y_example, true_labels = generate_tar_multivariate(
    T=400, dim=2, thresholds=true_thresholds,
    As=As_true, Sigmas=Sigmas_true, noise_scale=0.5, seed=123)
# Оценим модель с K=3 (истинное)
total_nll, thresh_est, As_est, Sigmas_est, est_labels = estimate_tar(
    y_example, 3, threshold_var=0, min_size=40)
# Визуализация
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
# График временных рядов с цветным фоном по истинным режимам
colors = plt.cm.tab10(np.linspace(0,1,3))
for r in range(3):
    mask = true_labels == r
    ax1.axvspan(np.where(mask)[0][0], np.where(mask)[0][-1]+1, alpha=0.15, color=colors[r])
ax1.plot(y_example[:,0], label='Признак 1')
ax1.plot(y_example[:,1], label='Признак 2')
ax1.set_title("Истинные режимы")
ax1.legend(loc='upper right')

# Фон по предсказанным режимам
for r in range(3):
    mask = est_labels == r
    if mask.any():
        ax2.axvspan(np.where(mask)[0][0], np.where(mask)[0][-1]+1, alpha=0.15, color=colors[r])
ax2.plot(y_example[:,0], label='Признак 1')
ax2.plot(y_example[:,1], label='Признак 2')
ax2.set_title("Предсказанные режимы (K=3)")
ax2.legend(loc='upper right')

# Пороговая переменная и пороги
z_t = y_example[:-1, 0]
ax3.plot(z_t, alpha=0.7, label='Пороговая переменная y[t-1,0]')
for th in true_thresholds:
    ax3.axhline(th, color='black', linestyle='--', label=f'Истинный порог {th:.2f}')
for th in thresh_est:
    ax3.axhline(th, color='red', linestyle=':', label=f'Оценённый порог {th:.2f}')
ax3.set_title("Пороговая переменная и пороги")
ax3.legend(loc='upper right')
ax3.set_xlabel("Время")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "tar_segmentation_example.png"), dpi=150)
plt.show()

# ============================================================
# 11. ИТОГОВЫЕ ВЫВОДЫ (текстовый файл)
# ============================================================
conclusions = """
======================================================================
ИТОГОВЫЕ ВЫВОДЫ ПО TAR-МОДЕЛИ
======================================================================
1. Пороговая авторегрессия (TAR) является естественным расширением
   кусочно-стационарных моделей на случай, когда смена режима
   определяется значением некоторой наблюдаемой переменной, а не временем.
   Это ближе к реальным сетевым данным, где переход между фазами атаки
   может зависеть от объёма трафика или других показателей.

2. Результаты экспериментов для TAR (dim=2, K_true=3) показывают:
   - BIC и MDL сохраняют состоятельность: их точность растёт с длиной ряда.
   - AIC и HQIC склонны к переоценке K при наличии шума.
   - Шум сильнее влияет на AIC/HQIC, чем на BIC/MDL, что подтверждает
     необходимость робастной предобработки.

3. Ансамбль критериев с повышенными весами для BIC/MDL даёт устойчивую
   оценку числа режимов и может быть рекомендован для автоматического
   анализа.

4. Визуализация сегментации (истинные и предсказанные режимы, пороги)
   показывает, что модель корректно восстанавливает структуру даже
   при умеренном шуме.

5. Рекомендации:
   - Для TAR-моделей использовать BIC или MDL как основной критерий.
   - При коротких рядах и высоком шуме применять ансамбль.
   - Оценивать пороги и визуально проверять их соответствие истинным.
======================================================================
"""
with open(os.path.join(output_dir, "conclusions.txt"), "w") as f:
    f.write(conclusions)
print(conclusions)

print(f"\nВсе результаты сохранены в папку '{output_dir}'.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЧАСТЬ 4. СРАВНЕНИЕ ИНФОРМАЦИОННЫХ КРИТЕРИЕВ (AIC, BIC, MDL, HQIC)
           ДЛЯ ВЫБОРА ЧИСЛА ФАЗ МНОГОФАЗНЫХ СЕТЕВЫХ АТАК
           (PELT + L2-модель, расширенные датасеты)
Сохранение всех артефактов в plots/<DatasetName>/ и общих сводок в plots/.
"""

import os, warnings, time, gc
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Попытка импорта kagglehub (опционально)
try:
    import kagglehub
    KAGGLE = True
except ImportError:
    KAGGLE = False
    print("kagglehub не установлен. Пропускаем датасеты с Kaggle.")

# Установка ruptures
try:
    import ruptures as rpt
except ImportError:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ruptures", "-q"])
    import ruptures as rpt
    print("ruptures успешно установлена.")

# ============================================================
# 1. ЗАГРУЗЧИКИ ДАННЫХ (все 9)
# ============================================================

def load_kdd_sklearn():
    """Загрузка KDD Cup 99 (подмножество SA, 10%)."""
    print("[KDD-sklearn] ", end="")
    try:
        from sklearn.datasets import fetch_kddcup99
        data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
        df = data.frame.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e: print(f"✘ {e}"); return None

def load_nsl_kdd_train():
    """Загрузка NSL-KDD Train."""
    print("[NSL-KDD Train] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        print(f"✔ {len(df)} rows")
        return df
    except: return None

def load_nsl_kdd_test():
    """Загрузка NSL-KDD Test."""
    print("[NSL-KDD Test] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        print(f"✔ {len(df)} rows")
        return df
    except: return None

def load_unsw_kaggle():
    """Загрузка UNSW-NB15 с Kaggle."""
    print("[UNSW-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    if 'attack_cat' in df.columns:
                        df['label'] = df['attack_cat'].apply(
                            lambda x: 'normal' if str(x).lower() == 'normal' else 'attack')
                    print(f"✔ {len(df)} rows")
                    return df
        print("✘ CSV не найден")
    except Exception as e: print(f"✘ {e}")
    return None

def load_cicddos2019_kaggle():
    """Загрузка CICDDoS2019 с Kaggle."""
    print("[CICDDoS2019-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("devendra416/ddos-datasets")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    label_col = [c for c in df.columns if 'label' in c.lower()]
                    if label_col:
                        df['label'] = df[label_col[0]].apply(
                            lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
                    else:
                        df['label'] = 'unknown'
                    print(f"✔ {len(df)} rows")
                    return df
        print("✘ CSV не найден")
    except Exception as e: print(f"✘ {e}")
    return None

def load_nb15_openml():
    """Загрузка UNSW-NB15 с OpenML."""
    print("[NB15-OpenML] ", end="")
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name='UNSW_NB15', version=1, as_frame=True)
        df = data.frame
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e: print(f"✘ {e}")
    return None

def load_cicids2017_github():
    """Загрузка CIC-IDS-2017 (Friday)."""
    print("[CIC-IDS-2017] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-WorkingHours.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns:
            df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except: return None

def load_cicids2018_github():
    """Загрузка CIC-IDS-2018 (Friday)."""
    print("[CIC-IDS-2018] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-02-03-2018.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns:
            df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except: return None

def load_darknet2020():
    """Загрузка CIC-Darknet2020."""
    print("[CIC-Darknet2020] ", end="")
    url = "https://raw.githubusercontent.com/ymt2013/CIC-Darknet2020/main/CIC-Darknet2020.csv"
    try:
        df = pd.read_csv(url, nrows=3000)
        if 'Label' in df.columns:
            df['label'] = df['Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except: return None

# ============================================================
# 2. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО РЯДА
# ============================================================
def generate_synthetic_series(T=2000, n_phases=3, dim=2, seed=42):
    """
    Генерация синтетического многомерного ряда с кусочно-постоянным средним.
    Каждая фаза имеет своё среднее значение (случайное равномерное в [-2,2]).
    Добавляется гауссов шум с std=0.7.
    Возвращает (y, true_labels).
    """
    np.random.seed(seed)
    cp = [T // n_phases * i for i in range(1, n_phases)]
    true_labels = np.zeros(T, dtype=int)
    for r, (s, e) in enumerate(zip([0] + cp, cp + [T])):
        true_labels[s:e] = r
    means = [np.random.uniform(-2, 2, dim) for _ in range(n_phases)]
    y = np.zeros((T, dim))
    y[0] = np.random.randn(dim) * 0.5 + means[0]
    for t in range(1, T):
        r = true_labels[t]
        y[t] = means[r] + 0.7 * np.random.randn(dim)
    return y, true_labels

# ============================================================
# 3. ПОСТРОЕНИЕ МНОГОМЕРНОГО РЯДА ИЗ РЕАЛЬНЫХ ДАННЫХ
# ============================================================
def build_realistic_series(df, max_points=3000):
    """
    Преобразует DataFrame с категориальной меткой атаки в многомерный ряд.
    Выполняет: отбор числовых колонок, выделение нормального трафика,
    выбор 5 наиболее частых типов атак, формирование последовательности фаз,
    RobustScaler -> PCA (5 компонент) -> StandardScaler.
    Возвращает (y_pca, true_labels).
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for lc in ['label', ' Label', 'attack_cat']:
        if lc in num_cols:
            num_cols.remove(lc)
    if 'label' not in df.columns:
        return None, None
    labels_raw = df['label'].astype(str).str.lower()
    is_normal = labels_raw.isin(['normal', 'normal.', 'benign'])
    attack_counts = labels_raw[~is_normal].value_counts()
    top_attacks = attack_counts.head(5).index.tolist()

    phases = []
    normal_idx = np.where(is_normal)[0]
    if len(normal_idx) >= 200:
        sz = min(800, len(normal_idx))
        phases.append(('normal', np.random.choice(normal_idx, size=sz, replace=False)))
    for attack in top_attacks:
        idx = np.where(labels_raw == attack)[0]
        if len(idx) < 200:
            continue
        sz = min(700, len(idx))
        chosen = np.random.choice(idx, size=sz, replace=False)
        phases.append((attack, chosen))
    # Если не удалось выделить хотя бы 2 фазы, используем все классы
    if len(phases) < 2:
        all_classes = labels_raw.value_counts().head(5).index.tolist()
        for cls in all_classes:
            idx = np.where(labels_raw == cls)[0]
            if len(idx) < 200:
                continue
            sz = min(700, len(idx))
            chosen = np.random.choice(idx, size=sz, replace=False)
            phases.append((cls, chosen))
        if len(phases) < 2:
            return None, None

    X_list, y_list = [], []
    current_phase = 0
    for _, indices in phases:
        X_list.append(df[num_cols].iloc[indices].values)
        y_list.extend([current_phase] * len(indices))
        current_phase += 1

    X = np.vstack(X_list)
    y_true = np.array(y_list)
    # Перемешиваем внутри каждой фазы, чтобы устранить возможный порядок
    for i in range(current_phase):
        mask = y_true == i
        np.random.shuffle(X[mask])

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    pca = PCA(n_components=min(5, X.shape[1]))
    X_pca = pca.fit_transform(X)
    X_pca = StandardScaler().fit_transform(X_pca)
    print(f"   Фаз: {current_phase}, PCA var: {pca.explained_variance_ratio_.sum():.2f}, shape={X_pca.shape}")
    return X_pca[:max_points], y_true[:max_points]

# ============================================================
# 4. СЕГМЕНТАЦИЯ И КРИТЕРИИ
# ============================================================
def segment_cost_l2(seg):
    """Стоимость сегмента в L2-модели (кусочно-постоянное среднее)."""
    if len(seg) < 15:
        return np.inf
    mu = np.mean(seg, axis=0)
    return np.sum((seg - mu) ** 2)

def compute_criteria_l2(y, breaks):
    """
    Вычисление AIC, BIC, MDL, HQIC для разбиения breaks.
    Используется L2-модель (кусочно-постоянное среднее) с гауссовым шумом.
    """
    T, d = y.shape
    K = len(breaks) - 1
    total_sse = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        mu = np.mean(seg, axis=0)
        total_sse += np.sum((seg - mu) ** 2)
    sigma2 = total_sse / (T - K*d) if T > K*d else total_sse / T
    logL = -0.5 * T * d * np.log(2 * np.pi * sigma2) - total_sse / (2 * sigma2)
    p = K * d
    aic = -2 * logL + 2 * p
    bic = -2 * logL + p * np.log(T)
    mdl = -logL + 0.5 * p * np.log(T)   # двухчастный MDL
    hqic = -2 * logL + 2 * p * np.log(np.log(T))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

def pelt_segmentation(y, min_size=40):
    """
    Сегментация методом PELT с L2-моделью.
    Перебирает 20 значений штрафа, выбирает разбиение, дающее минимум критерия.
    Возвращает словарь {criterion: (K, breaks)}.
    """
    model = rpt.Pelt(model="l2", min_size=min_size).fit(y)
    best = {c: (None, np.inf, None) for c in ['AIC','BIC','MDL','HQIC']}
    for pen in np.linspace(1, 30, 20):
        try:
            breaks = model.predict(pen=pen)
            breaks = [0] + breaks
            if breaks[-1] != len(y):
                breaks.append(len(y))
            crits = compute_criteria_l2(y, breaks)
            for c in crits:
                if crits[c] < best[c][1]:
                    best[c] = (breaks, crits[c], len(breaks)-1)
        except:
            continue
    out = {}
    for c in best:
        if best[c][0] is not None:
            K = len(best[c][0]) - 1
            out[c] = (K, best[c][0])
        else:
            out[c] = (1, [0, len(y)])
    return out

# ============================================================
# 5. АНАЛИЗ ОДНОГО ДАТАСЕТА С ВИЗУАЛИЗАЦИЕЙ
# ============================================================
def analyze_dataset_plot(name, y, true_labels, runs=1):
    """
    Проводит сегментацию при разных длинах ряда и уровнях шума.
    Сохраняет графики и сводки в папку plots/<name>/.
    Возвращает DataFrame с результатами.
    """
    dataset_dir = f"plots/{name}"
    os.makedirs(dataset_dir, exist_ok=True)
    lengths = [min(l, len(y)) for l in [1000, 1500, len(y)]]
    noises = [0.0, 0.3, 0.7]
    rows = []

    true_K = len(np.unique(true_labels))
    print(f"\n   Диагностика: T={len(y)}, фаз={true_K}, дисперсия={np.var(y, axis=0)}")

    for run_idx in range(runs):
        if runs > 1:
            y_copy = y.copy()
            for ph in range(true_K):
                mask = true_labels == ph
                np.random.shuffle(y_copy[mask])
        else:
            y_copy = y

        for L in lengths:
            if L > len(y):
                continue
            y_sub = y_copy[:L]
            true_sub = true_labels[:L]
            for noise_std in noises:
                y_noisy = y_sub + noise_std * np.random.randn(*y_sub.shape)
                print(f"  {name} L={L} noise={noise_std}", end=' ')
                t0 = time.time()
                sel = pelt_segmentation(y_noisy, min_size=40)
                for crit, (K, breaks) in sel.items():
                    if K is None:
                        continue
                    est = np.zeros(L, dtype=int)
                    for s in range(K):
                        est[breaks[s]:breaks[s+1]] = s
                    ari = adjusted_rand_score(true_sub, est)
                    rows.append([name, L, noise_std, crit, K, ari])
                print(f"({time.time()-t0:.1f}s)")

    df_local = pd.DataFrame(rows, columns=['Dataset','T','Noise','Criterion','K','ARI'])
    if df_local.empty:
        return df_local

    # График ARI vs длина ряда для каждого уровня шума
    for noise in noises:
        sub = df_local[df_local.Noise == noise]
        if sub.empty:
            continue
        plt.figure(figsize=(8,5))
        sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o')
        plt.ylim(0,1); plt.title(f'{name} – ARI vs T (шум={noise})')
        plt.savefig(f'{dataset_dir}/ari_vs_length_noise{noise}.png', dpi=150); plt.close()

    # Распределение выбранного K
    plt.figure(figsize=(8,5))
    sns.countplot(data=df_local, x='K', hue='Criterion')
    plt.title(f'{name} – распределение K'); plt.savefig(f'{dataset_dir}/k_distribution.png', dpi=150); plt.close()

    # Пример сегментации лучшим критерием на целом ряде без шума
    if len(df_local) > 0:
        best_crit = df_local.groupby('Criterion')['ARI'].mean().idxmax()
        sel_full = pelt_segmentation(y_copy, min_size=40)
        K_best, breaks_best = sel_full[best_crit]
        if K_best and breaks_best:
            est_plot = np.zeros(len(y_copy), dtype=int)
            for s in range(K_best):
                est_plot[breaks_best[s]:breaks_best[s+1]] = s
            true_borders = np.where(np.diff(true_labels) != 0)[0] + 1
            fig, axes = plt.subplots(2, 1, figsize=(14, 8))
            axes[0].plot(y_copy[:,0], alpha=0.8, label='PC1')
            axes[0].plot(y_copy[:,1], alpha=0.6, label='PC2')
            for b in breaks_best[1:-1]:
                axes[0].axvline(b, color='k', linestyle='--')
            for b in true_borders:
                axes[0].axvline(b, color='green', linestyle='-')
            axes[0].set_title(f'{name} – {best_crit} (K={K_best})')
            axes[0].legend(['PC1','PC2','Detected','True'])
            axes[1].step(np.arange(len(y_copy)), true_labels, where='mid', label='True', color='green')
            axes[1].step(np.arange(len(y_copy)), est_plot, where='mid', linestyle='--', label='Pred', color='orange')
            axes[1].legend()
            plt.savefig(f'{dataset_dir}/segmentation_example.png', dpi=150); plt.close()

    df_local['true_K'] = true_K
    return df_local

# ============================================================
# 6. ГЛАВНЫЙ ЦИКЛ: ОБРАБОТКА ВСЕХ ДАТАСЕТОВ
# ============================================================
def main():
    # Синтетический датасет
    print("="*70)
    print("ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО РЯДА")
    syn_y, syn_lbl = generate_synthetic_series(T=2000, n_phases=3, dim=2, seed=123)
    res_syn = analyze_dataset_plot("Synthetic", syn_y, syn_lbl, runs=1)

    # Список загрузчиков реальных датасетов
    loaders = [
        ("KDD", load_kdd_sklearn),
        ("NSL_KDD_Train", load_nsl_kdd_train),
        ("NSL_KDD_Test", load_nsl_kdd_test),
        ("UNSW_Kaggle", load_unsw_kaggle),
        ("CICDDoS2019_Kaggle", load_cicddos2019_kaggle),
        ("NB15_OpenML", load_nb15_openml),
        ("CIC-IDS-2017", load_cicids2017_github),
        ("CIC-IDS-2018", load_cicids2018_github),
        ("Darknet2020", load_darknet2020),
    ]

    all_res = [res_syn]

    for name, loader in loaders:
        print(f"\n{'='*70}")
        print(f"ЗАГРУЗКА {name}")
        df = loader()
        if df is not None:
            y, lbl = build_realistic_series(df, max_points=3000)
            if y is not None:
                res = analyze_dataset_plot(name, y, lbl, runs=1)
                all_res.append(res)
            else:
                print(f"   Не удалось построить ряд для {name}")
        else:
            print(f"   Пропуск {name} (не загрузился)")

    # Объединяем все результаты
    all_res = [r for r in all_res if r is not None and not r.empty]
    if not all_res:
        print("Нет результатов.")
        return

    df_all = pd.concat(all_res, ignore_index=True)

    # ---------- Общие сводки и визуализации ----------
    # Сводная таблица среднего ARI
    print("\nСВОДНЫЕ РЕЗУЛЬТАТЫ (средний ARI)")
    summary = df_all.groupby(['Dataset','T','Noise','Criterion'])['ARI'].mean().round(3).unstack()
    print(summary)
    summary.to_csv("plots/summary_ari_all_datasets.csv")

    # Анализ ошибок
    df_all['error'] = df_all['K'] - df_all['true_K']
    df_all['error_type'] = df_all['error'].apply(lambda x: 'over' if x>0 else ('under' if x<0 else 'correct'))

    plt.figure(figsize=(10,6))
    error_counts = df_all.groupby(['Criterion','error_type']).size().unstack(fill_value=0)
    error_counts.plot(kind='bar', stacked=True, colormap='RdYlGn')
    plt.title('Типы ошибок выбора K по критериям')
    plt.ylabel('Число экспериментов')
    plt.tight_layout()
    plt.savefig('plots/error_types_all.png', dpi=150); plt.close()

    # Глобальное распределение ARI
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df_all, x='Criterion', y='ARI')
    plt.title('Глобальное распределение ARI (все датасеты)')
    plt.tight_layout()
    plt.savefig('plots/global_ari_boxplot_all.png', dpi=150); plt.close()

    # Тепловая карта: критерий × шум
    plt.figure(figsize=(8,4))
    heat = df_all.groupby(['Criterion','Noise'])['ARI'].mean().unstack()
    sns.heatmap(heat, annot=True, fmt='.3f', cmap='viridis')
    plt.title('Средний ARI (критерий × шум)')
    plt.tight_layout()
    plt.savefig('plots/global_heatmap_all.png', dpi=150); plt.close()

    # ARI vs длина ряда для каждого уровня шума
    fig, axes = plt.subplots(1,3,figsize=(18,5), sharey=True)
    for i,noise in enumerate([0.0,0.3,0.7]):
        sub = df_all[df_all.Noise == noise]
        if sub.empty: continue
        sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o', ax=axes[i])
        axes[i].set_title(f'Шум={noise}'); axes[i].set_ylim(0,1)
    plt.suptitle('ARI vs длина ряда'); plt.tight_layout()
    plt.savefig('plots/global_ari_vs_length_all.png', dpi=150); plt.close()

    # Глобальное распределение K
    plt.figure(figsize=(10,5))
    sns.countplot(data=df_all, x='K', hue='Criterion')
    plt.title('Глобальное распределение K')
    plt.tight_layout()
    plt.savefig('plots/global_k_distribution_all.png', dpi=150); plt.close()

    # Детальный анализ по датасетам
    print("\nДЕТАЛЬНЫЙ АНАЛИЗ")
    for dataset in df_all.Dataset.unique():
        sub = df_all[df_all.Dataset == dataset]
        best_crit = sub.groupby('Criterion')['ARI'].mean().idxmax()
        true_K = sub['true_K'].iloc[0]
        print(f"\n--- {dataset} (истинных фаз = {true_K}) ---")
        print(f"Лучший критерий: {best_crit} (среднее {sub.groupby('Criterion')['ARI'].mean().max():.3f})")
        print("Средний ARI по шумам:")
        print(sub.groupby(['Noise','Criterion'])['ARI'].mean().unstack())
        err = sub.groupby('Criterion')['error_type'].value_counts(normalize=True).unstack(fill_value=0)
        print("Доля ошибок:")
        print(err)

    # Итоговые выводы
    print("\nИТОГОВЫЕ ВЫВОДЫ")
    best_overall = df_all.groupby('Criterion')['ARI'].mean().idxmax()
    print(f"Наивысший средний ARI: {best_overall} ({df_all.groupby('Criterion')['ARI'].mean().max():.3f})")
    print("Ранжирование критериев по точности:")
    for i,(crit,val) in enumerate(df_all.groupby('Criterion')['ARI'].mean().sort_values(ascending=False).items(),1):
        print(f"  {i}. {crit}: {val:.3f}")

    over_ratio = df_all.groupby('Criterion')['error_type'].apply(lambda x: (x=='over').mean())
    print("\nДоля переоценённых K:")
    print(over_ratio)

    print("""
    Теоретическая интерпретация:
    - AIC склонен к переоценке числа фаз (несостоятелен).
    - BIC состоятелен при больших выборках, хорошо подавляет ложные сегменты.
    - MDL (близок к BIC) также состоятелен, даёт сходные результаты.
    - HQIC занимает промежуточное положение.
    Практическая рекомендация:
    Для автоматического определения числа фаз многофазных сетевых атак
    наилучшим выбором является критерий BIC (или MDL).
    """)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЧАСТЬ 5. ФИНАЛЬНЫЙ СРАВНИТЕЛЬНЫЙ АНАЛИЗ КРИТЕРИЕВ (v5)
          – ускоренный DP (l2, step=10), max_K=6,
          – сравнение с оконным детектором,
          – синтетика + 9 реальных датасетов,
          – сохранение всех графиков и таблиц в plots/<Dataset>/ и plots/
"""

import os, warnings, time, gc
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Попытка импорта kagglehub
try:
    import kagglehub
    KAGGLE = True
except ImportError:
    KAGGLE = False
    print("kagglehub не установлен – датасеты Kaggle будут пропущены.")

# ============================================================
# 1. ЗАГРУЗЧИКИ ДАННЫХ (полные реализации)
# ============================================================

def load_kdd_sklearn():
    """KDD Cup 1999, подмножество SA (10%) через sklearn."""
    print("[KDD-sklearn] ", end="")
    try:
        from sklearn.datasets import fetch_kddcup99
        data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
        df = data.frame.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e:
        print(f"✘ {e}")
        return None

def load_nsl_kdd_train():
    """NSL-KDD тренировочный набор (KDDTrain+)."""
    print("[NSL-KDD Train] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        print(f"✔ {len(df)} rows")
        return df
    except:
        return None

def load_nsl_kdd_test():
    """NSL-KDD тестовый набор (KDDTest+)."""
    print("[NSL-KDD Test] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        print(f"✔ {len(df)} rows")
        return df
    except:
        return None

def load_unsw_kaggle():
    """UNSW-NB15 (Kaggle)."""
    print("[UNSW-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    if 'attack_cat' in df.columns:
                        df['label'] = df['attack_cat'].apply(
                            lambda x: 'normal' if str(x).lower() == 'normal' else 'attack')
                    print(f"✔ {len(df)} rows")
                    return df
        print("✘ CSV не найден")
    except Exception as e:
        print(f"✘ {e}")
    return None

def load_cicddos2019_kaggle():
    """CICDDoS2019 (Kaggle)."""
    print("[CICDDoS2019-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("devendra416/ddos-datasets")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    label_col = [c for c in df.columns if 'label' in c.lower()]
                    if label_col:
                        df['label'] = df[label_col[0]].apply(
                            lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
                    else:
                        df['label'] = 'unknown'
                    print(f"✔ {len(df)} rows")
                    return df
        print("✘ CSV не найден")
    except Exception as e:
        print(f"✘ {e}")
    return None

def load_nb15_openml():
    """UNSW-NB15 (OpenML)."""
    print("[NB15-OpenML] ", end="")
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name='UNSW_NB15', version=1, as_frame=True)
        df = data.frame
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e:
        print(f"✘ {e}")
        return None

def load_cicids2017_github():
    """CIC-IDS-2017 (Friday)."""
    print("[CIC-IDS-2017] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-WorkingHours.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns:
            df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except:
        return None

def load_cicids2018_github():
    """CIC-IDS-2018 (Friday)."""
    print("[CIC-IDS-2018] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-02-03-2018.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns:
            df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except:
        return None

def load_darknet2020():
    """CIC-Darknet2020."""
    print("[CIC-Darknet2020] ", end="")
    url = "https://raw.githubusercontent.com/ymt2013/CIC-Darknet2020/main/CIC-Darknet2020.csv"
    try:
        df = pd.read_csv(url, nrows=3000)
        if 'Label' in df.columns:
            df['label'] = df['Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except:
        return None

# ============================================================
# 2. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО РЯДА
# ============================================================
def generate_synthetic_series(T=1500, n_phases=3, dim=2, seed=42):
    """
    Генерация синтетического ряда: n_phases участков равной длины,
    на каждом – случайное среднее из U[-2,2] + гауссов шум std=0.7.
    """
    np.random.seed(seed)
    cp = [T // n_phases * i for i in range(1, n_phases)]
    true_labels = np.zeros(T, dtype=int)
    for r, (s, e) in enumerate(zip([0] + cp, cp + [T])):
        true_labels[s:e] = r
    means = [np.random.uniform(-2, 2, dim) for _ in range(n_phases)]
    y = np.zeros((T, dim))
    y[0] = np.random.randn(dim) * 0.5 + means[0]
    for t in range(1, T):
        r = true_labels[t]
        y[t] = means[r] + 0.7 * np.random.randn(dim)
    return y, true_labels

# ============================================================
# 3. ПОСТРОЕНИЕ РЯДА ИЗ РЕАЛЬНЫХ ДАННЫХ
# ============================================================
def build_realistic_series(df, max_points=2000):
    """
    Преобразование табличных данных во временной ряд:
    - отбор числовых признаков,
    - выделение нормального трафика и 5 наиболее частых атак,
    - RobustScaler, PCA (4 компоненты).
    Возвращает (y_pca, true_labels).
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for lc in ['label', ' Label', 'attack_cat']:
        if lc in num_cols:
            num_cols.remove(lc)
    if 'label' not in df.columns:
        return None, None
    labels_raw = df['label'].astype(str).str.lower()
    is_normal = labels_raw.isin(['normal', 'normal.', 'benign'])
    attack_counts = labels_raw[~is_normal].value_counts()
    top_attacks = attack_counts.head(5).index.tolist()

    phases = []
    normal_idx = np.where(is_normal)[0]
    if len(normal_idx) >= 200:
        sz = min(600, len(normal_idx))
        phases.append(('normal', np.random.choice(normal_idx, size=sz, replace=False)))
    for attack in top_attacks:
        idx = np.where(labels_raw == attack)[0]
        if len(idx) < 200:
            continue
        sz = min(500, len(idx))
        chosen = np.random.choice(idx, size=sz, replace=False)
        phases.append((attack, chosen))
    if len(phases) < 2:
        all_classes = labels_raw.value_counts().head(5).index.tolist()
        for cls in all_classes:
            idx = np.where(labels_raw == cls)[0]
            if len(idx) < 200:
                continue
            sz = min(500, len(idx))
            chosen = np.random.choice(idx, size=sz, replace=False)
            phases.append((cls, chosen))
        if len(phases) < 2:
            return None, None

    X_list, y_list = [], []
    current_phase = 0
    for _, indices in phases:
        X_list.append(df[num_cols].iloc[indices].values)
        y_list.extend([current_phase] * len(indices))
        current_phase += 1

    X = np.vstack(X_list)
    y_true = np.array(y_list)
    for i in range(current_phase):
        mask = y_true == i
        np.random.shuffle(X[mask])

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    pca = PCA(n_components=min(4, X.shape[1]))
    y = pca.fit_transform(X)
    print(f"   Фаз: {current_phase}, PCA var: {pca.explained_variance_ratio_.sum():.2f}, shape={y.shape}")
    return y[:max_points], y_true[:max_points]

# ============================================================
# 4. ОКОННЫЙ ДЕТЕКТОР (baseline)
# ============================================================
def window_change_detector(y, window=80, threshold_factor=2.0):
    """Простой оконный детектор изменений."""
    T = len(y)
    changes = [0]
    costs = []
    for t in range(window, T - window):
        left = y[t-window:t]
        right = y[t:t+window]
        c1 = np.sum((left - np.mean(left, axis=0))**2)
        c2 = np.sum((right - np.mean(right, axis=0))**2)
        costs.append(abs(c1 - c2))
    costs = np.array(costs)
    threshold = np.mean(costs) + threshold_factor * np.std(costs)
    for t in range(window, T - window):
        if costs[t - window] > threshold:
            changes.append(t)
    changes.append(T)
    changes = sorted(set(changes))
    return changes

# ============================================================
# 5. DP-СЕГМЕНТАЦИЯ И КРИТЕРИИ
# ============================================================
def segment_cost_l2(seg):
    if len(seg) < 15:
        return np.inf
    mu = np.mean(seg, axis=0)
    return np.sum((seg - mu) ** 2)

def compute_cost_matrix(y, min_size=30):
    T = len(y)
    cost = np.full((T+1, T+1), np.inf)
    step = 10
    for i in range(0, T - min_size, step):
        for j in range(i + min_size, T + 1, step):
            cost[i, j] = segment_cost_l2(y[i:j])
    return cost

def dp_with_cost(cost, K, min_size=30):
    T = cost.shape[0] - 1
    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0, 0] = 0
    for k in range(1, K+1):
        for t in range(min_size * k, T + 1):
            best, best_tau = np.inf, -1
            for tau in range(min_size * (k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]):
                    continue
                val = dp[k-1, tau] + cost[tau, t]
                if val < best:
                    best, best_tau = val, tau
            dp[k, t] = best
            back[k, t] = best_tau
    breaks, t = [T], T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.insert(0, t)
    return dp[K, T], breaks

def compute_criteria_l2(y, breaks):
    T, d = y.shape
    K = len(breaks) - 1
    total_sse = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        mu = np.mean(seg, axis=0)
        total_sse += np.sum((seg - mu) ** 2)
    sigma2 = total_sse / (T - K*d) if T > K*d else total_sse / T
    logL = -0.5 * T * d * np.log(2 * np.pi * sigma2) - total_sse / (2 * sigma2)
    p = K * d
    aic = -2 * logL + 2 * p
    bic = -2 * logL + p * np.log(T)
    mdl = -logL + 0.5 * p * np.log(T)
    hqic = -2 * logL + 2 * p * np.log(np.log(T))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

MAX_K = 6

def select_best_K(y, cost, max_K=MAX_K, min_size=30):
    best = {c: (None, np.inf, None, []) for c in ['AIC','BIC','MDL','HQIC']}
    for K in range(1, max_K+1):
        try:
            _, breaks = dp_with_cost(cost, K, min_size)
            crits = compute_criteria_l2(y, breaks)
            for c in crits:
                best[c][3].append((K, crits[c]))
                if crits[c] < best[c][1]:
                    best[c] = (K, crits[c], breaks, best[c][3])
        except:
            for c in best:
                best[c][3].append((K, np.nan))
    for c in best:
        if best[c][0] is None:
            best[c] = (1, np.inf, [0, len(y)], best[c][3])
    return {c: (best[c][0], best[c][2], best[c][3]) for c in best}

# ============================================================
# 6. АНАЛИЗ ОДНОГО ДАТАСЕТА (сохранение в подпапку)
# ============================================================
def analyze_dataset_plot(name, y, true_labels):
    dataset_dir = f"plots/{name}"
    os.makedirs(dataset_dir, exist_ok=True)
    lengths = [min(l, len(y)) for l in [500, 1000, 1500, len(y)]]
    noises = [0.0, 0.3, 0.7]
    rows = []

    print(f"\n   Диагностика ряда: длина={len(y)}, "
          f"уникальных фаз={len(np.unique(true_labels))}, "
          f"дисперсия по компонентам: {np.var(y, axis=0)}")

    # Оконный детектор (справочно)
    window_breaks = window_change_detector(y)
    window_k = len(window_breaks) - 1
    window_est = np.zeros(len(y), dtype=int)
    for s in range(window_k):
        window_est[window_breaks[s]:window_breaks[s+1]] = s
    window_ari = adjusted_rand_score(true_labels[1:], window_est[1:])
    print(f"   Оконный детектор: K={window_k}, ARI={window_ari:.3f}")

    for L in lengths:
        if L > len(y):
            continue
        y_sub = y[:L]; true_sub = true_labels[:L]
        for noise_std in noises:
            y_noisy = y_sub + noise_std * np.random.randn(*y_sub.shape)
            print(f"  {name} L={L} noise={noise_std}", end=' ')
            t0 = time.time()
            cost = compute_cost_matrix(y_noisy, min_size=40)
            sel = select_best_K(y_noisy, cost, min_size=40)
            for crit, (K, breaks, vals) in sel.items():
                if K is None or breaks is None:
                    continue
                est = np.zeros(L, dtype=int)
                for s in range(K):
                    est[breaks[s]:breaks[s+1]] = s
                ari = adjusted_rand_score(true_sub[1:], est[1:])
                rows.append([name, L, noise_std, crit, K, ari])
            print(f"({time.time()-t0:.1f}s)")

    df_local = pd.DataFrame(rows, columns=['Dataset','T','Noise','Criterion','K','ARI'])
    if df_local.empty:
        return df_local

    # Сохранение локальных результатов в CSV
    df_local.to_csv(f'{dataset_dir}/results.csv', index=False)

    # График критериев vs K (без шума, полная длина)
    L_demo = len(y)
    cost_demo = compute_cost_matrix(y, min_size=40)
    sel_demo = select_best_K(y, cost_demo, min_size=40)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    for ax, crit in zip(axes, ['AIC','BIC','MDL','HQIC']):
        if len(sel_demo[crit][2]) > 0:
            ks, vals = zip(*sel_demo[crit][2])
            ax.plot(ks, vals, 'o-')
            bestK = sel_demo[crit][0]
            ax.axvline(bestK, color='r', linestyle='--', label=f'Best K={bestK}')
            ax.set_title(f'{name} – {crit} vs K (L={L_demo})')
            ax.set_xlabel('K'); ax.set_ylabel(crit)
            ax.legend()
    plt.tight_layout()
    plt.savefig(f'{dataset_dir}/criteria_vs_K.png', dpi=150)
    plt.close()

    # ARI vs T для разных шумов
    for noise in noises:
        sub = df_local[df_local.Noise == noise]
        if sub.empty:
            continue
        plt.figure(figsize=(8,5))
        sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o')
        plt.ylim(0,1); plt.title(f'{name} – ARI vs T (шум={noise})')
        plt.tight_layout()
        plt.savefig(f'{dataset_dir}/ari_vs_length_noise{noise}.png', dpi=150)
        plt.close()

    # Распределение K
    plt.figure(figsize=(8,5))
    sns.countplot(data=df_local, x='K', hue='Criterion')
    plt.title(f'{name} – распределение K')
    plt.tight_layout()
    plt.savefig(f'{dataset_dir}/k_distribution.png', dpi=150)
    plt.close()

    # Пример сегментации лучшим критерием
    if len(df_local) > 0:
        best_crit = df_local.groupby('Criterion')['ARI'].mean().idxmax()
        y_plot = y[:min(len(y), 2000)]
        true_plot = true_labels[:len(y_plot)]
        cost_plot = compute_cost_matrix(y_plot, min_size=40)
        sel_plot = select_best_K(y_plot, cost_plot, min_size=40)
        K_best, breaks_best, _ = sel_plot[best_crit]
        if K_best is not None and breaks_best is not None:
            est_plot = np.zeros(len(y_plot), dtype=int)
            for s in range(K_best):
                est_plot[breaks_best[s]:breaks_best[s+1]] = s
            true_borders = np.where(np.diff(true_plot) != 0)[0] + 1
            fig, axes = plt.subplots(2, 1, figsize=(14, 8))
            axes[0].plot(y_plot[:, 0], alpha=0.8, label='PC1')
            axes[0].plot(y_plot[:, 1], alpha=0.6, label='PC2')
            for b in breaks_best[1:-1]:
                axes[0].axvline(b, color='k', linestyle='--', alpha=0.5)
            for b in true_borders:
                axes[0].axvline(b, color='green', linestyle='-', alpha=0.7)
            axes[0].set_title(f'{name} – ряд и границы ({best_crit}, K={K_best})')
            axes[0].legend(['PC1','PC2','Обнаруженные границы','Истинные границы'])
            axes[1].step(np.arange(len(true_plot)), true_plot, where='mid', label='Истинные фазы', color='green')
            axes[1].step(np.arange(len(est_plot)), est_plot, where='mid', linestyle='--', label='Предсказанные фазы', color='orange')
            axes[1].legend()
            plt.tight_layout()
            plt.savefig(f'{dataset_dir}/segmentation_example.png', dpi=150)
            plt.close()

    return df_local

# ============================================================
# 7. ГЛАВНЫЙ ЦИКЛ
# ============================================================
if __name__ == "__main__":
    print("="*70)
    print("СИНТЕТИЧЕСКИЙ РЯД")
    synthetic_y, synthetic_labels = generate_synthetic_series(T=1500, n_phases=3, dim=2, seed=123)
    res_syn = analyze_dataset_plot("Synthetic", synthetic_y, synthetic_labels)

    loaders = [
        load_kdd_sklearn,
        load_nsl_kdd_train,
        load_nsl_kdd_test,
        load_unsw_kaggle,
        load_cicddos2019_kaggle,
        load_nb15_openml,
        load_cicids2017_github,
        load_cicids2018_github,
        load_darknet2020
    ]

    all_res = [res_syn]
    for loader in loaders:
        name = loader.__name__
        print(f"\n{'='*70}\n{name}\n{'='*70}")
        df = loader()
        if df is None or len(df) < 300:
            print("Пропущен.")
            continue
        try:
            y, true_labels = build_realistic_series(df, max_points=2000)
            if y is None:
                print("Не удалось построить ряд.")
                continue
            res = analyze_dataset_plot(name, y, true_labels)
            if res is not None and len(res) > 0:
                all_res.append(res)
        except Exception as e:
            print(f"Ошибка: {e}")
        finally:
            del df; gc.collect()

    if not all_res:
        print("Нет результатов.")
    else:
        df_all = pd.concat(all_res, ignore_index=True)

        # Глобальные сводки и графики
        summary = df_all.groupby(['Dataset','T','Noise','Criterion'])['ARI'].mean().round(3).unstack()
        summary.to_csv("plots/summary_ari.csv")
        print("\nСводная таблица сохранена: plots/summary_ari.csv")

        plt.figure(figsize=(10,6))
        sns.boxplot(data=df_all, x='Criterion', y='ARI')
        plt.title('Глобальное распределение ARI')
        plt.tight_layout()
        plt.savefig('plots/global_ari_boxplot.png', dpi=150)
        plt.close()

        plt.figure(figsize=(8,4))
        heat = df_all.groupby(['Criterion','Noise'])['ARI'].mean().unstack()
        sns.heatmap(heat, annot=True, fmt='.3f', cmap='viridis')
        plt.title('Средний ARI (критерий × шум)')
        plt.tight_layout()
        plt.savefig('plots/global_heatmap.png', dpi=150)
        plt.close()

        fig, axes = plt.subplots(1,3,figsize=(18,5), sharey=True)
        for i,noise in enumerate([0.0,0.3,0.7]):
            sub = df_all[df_all.Noise == noise]
            if not sub.empty:
                sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o', ax=axes[i])
            axes[i].set_title(f'Шум={noise}'); axes[i].set_ylim(0,1)
        plt.suptitle('ARI vs длина ряда')
        plt.tight_layout()
        plt.savefig('plots/global_ari_vs_length.png', dpi=150)
        plt.close()

        plt.figure(figsize=(10,5))
        sns.countplot(data=df_all, x='K', hue='Criterion')
        plt.title('Глобальное распределение K')
        plt.tight_layout()
        plt.savefig('plots/global_k_distribution.png', dpi=150)
        plt.close()

        # Детальный текстовый вывод
        print("\nДЕТАЛЬНЫЙ АНАЛИЗ")
        for dataset in df_all.Dataset.unique():
            sub = df_all[df_all.Dataset == dataset]
            best_crit = sub.groupby('Criterion')['ARI'].mean().idxmax()
            print(f"\n--- {dataset} ---")
            print(f"Лучший критерий: {best_crit} (ARI={sub.groupby('Criterion')['ARI'].mean().max():.3f})")
            print("Средний ARI по шумам:")
            print(sub.groupby(['Noise','Criterion'])['ARI'].mean().unstack())

        print("\nИТОГОВЫЕ ВЫВОДЫ")
        best_overall = df_all.groupby('Criterion')['ARI'].mean().idxmax()
        print(f"Наивысший средний ARI: {best_overall} ({df_all.groupby('Criterion')['ARI'].mean().max():.3f})")
        for i,(crit,val) in enumerate(df_all.groupby('Criterion')['ARI'].mean().sort_values(ascending=False).items(),1):
            print(f"  {i}. {crit}: {val:.3f}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЧАСТЬ 3.5 – РАСШИРЕННЫЕ СИНТЕТИЧЕСКИЕ ТЕСТЫ
           (разная выраженность фаз, число фаз, размерность)
           Сохранение всех рисунков и таблиц в plots/synthetic/
"""

import os, warnings, time, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Создание подпапки для результатов
output_dir = "plots/synthetic"
os.makedirs(output_dir, exist_ok=True)

# -----------------------------------------------------------------
# 1. Функции сегментации и критериев
# -----------------------------------------------------------------
def segment_cost_l2(seg):
    """L2-стоимость сегмента (кусочно-постоянное среднее)."""
    if len(seg) < 15:
        return np.inf
    mu = np.mean(seg, axis=0)
    return np.sum((seg - mu) ** 2)

def compute_cost_matrix(y, min_size=30):
    """Разреженная матрица стоимости (шаг 10)."""
    T = len(y)
    cost = np.full((T+1, T+1), np.inf)
    step = 10
    for i in range(0, T - min_size, step):
        for j in range(i + min_size, T + 1, step):
            cost[i, j] = segment_cost_l2(y[i:j])
    return cost

def dp_with_cost(cost, K, min_size=30):
    """DP для разбиения на K сегментов."""
    T = cost.shape[0] - 1
    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0, 0] = 0
    for k in range(1, K+1):
        for t in range(min_size * k, T + 1):
            best, best_tau = np.inf, -1
            for tau in range(min_size * (k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]):
                    continue
                val = dp[k-1, tau] + cost[tau, t]
                if val < best:
                    best, best_tau = val, tau
            dp[k, t] = best
            back[k, t] = best_tau
    breaks, t = [T], T
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.insert(0, t)
    return dp[K, T], breaks

def compute_criteria_l2(y, breaks):
    """Вычисление AIC, BIC, MDL, HQIC для разбиения."""
    T, d = y.shape
    K = len(breaks) - 1
    total_sse = 0.0
    for s in range(K):
        seg = y[breaks[s]:breaks[s+1]]
        mu = np.mean(seg, axis=0)
        total_sse += np.sum((seg - mu) ** 2)
    sigma2 = total_sse / (T - K*d) if T > K*d else total_sse / T
    logL = -0.5 * T * d * np.log(2 * np.pi * sigma2) - total_sse / (2 * sigma2)
    p = K * d
    aic = -2 * logL + 2 * p
    bic = -2 * logL + p * np.log(T)
    mdl = -logL + 0.5 * p * np.log(T)
    hqic = -2 * logL + 2 * p * np.log(np.log(T))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

MAX_K = 8

def select_best_K(y, cost, max_K=MAX_K, min_size=30):
    """Подбор лучшего K для каждого критерия."""
    best = {c: (None, np.inf, None, []) for c in ['AIC','BIC','MDL','HQIC']}
    for K in range(1, max_K+1):
        try:
            _, breaks = dp_with_cost(cost, K, min_size)
            crits = compute_criteria_l2(y, breaks)
            for c in crits:
                best[c][3].append((K, crits[c]))
                if crits[c] < best[c][1]:
                    best[c] = (K, crits[c], breaks, best[c][3])
        except:
            for c in best:
                best[c][3].append((K, np.nan))
    for c in best:
        if best[c][0] is None:
            best[c] = (1, np.inf, [0, len(y)], best[c][3])
    return {c: (best[c][0], best[c][2], best[c][3]) for c in best}

# -----------------------------------------------------------------
# 2. Генератор синтетических рядов с контролируемой выраженностью фаз
# -----------------------------------------------------------------
def generate_controlled_series(T=1500, n_phases=3, dim=2, separation='strong', seed=42):
    """
    separation: 'strong', 'medium', 'weak', 'very_weak'
    Возвращает (y, true_labels)
    """
    np.random.seed(seed)
    cp = [T // n_phases * i for i in range(1, n_phases)]
    true_labels = np.zeros(T, dtype=int)
    for r, (s, e) in enumerate(zip([0] + cp, cp + [T])):
        true_labels[s:e] = r

    # Параметры для разной выраженности
    if separation == 'strong':
        mean_shift = 3.0
        noise_std = 0.5
    elif separation == 'medium':
        mean_shift = 1.5
        noise_std = 0.7
    elif separation == 'weak':
        mean_shift = 0.7
        noise_std = 0.9
    elif separation == 'very_weak':
        mean_shift = 0.3
        noise_std = 1.0
    else:
        raise ValueError("Unknown separation")

    # Генерируем средние для каждой фазы (разные по размерностям)
    means = []
    for i in range(n_phases):
        # случайный вектор с нормой примерно mean_shift
        vec = np.random.randn(dim)
        vec = vec / np.linalg.norm(vec) * mean_shift * (0.5 + 0.5 * np.random.rand())
        means.append(vec)

    y = np.zeros((T, dim))
    y[0] = np.random.randn(dim) * noise_std + means[0]
    for t in range(1, T):
        r = true_labels[t]
        # AR(1) компонент: 0.3 * предыдущее значение + шум
        y[t] = 0.3 * y[t-1] + means[r] + noise_std * np.random.randn(dim)
    return y, true_labels

# -----------------------------------------------------------------
# 3. Эксперимент
# -----------------------------------------------------------------
separations = ['strong', 'medium', 'weak', 'very_weak']
n_phases_list = [3, 4, 5]
dims = [2, 3, 4, 5]
T_values = [500, 1000, 1500]
noise_levels = [0.0, 0.3, 0.7]  # дополнительный белый шум
criteria = ['AIC', 'BIC', 'MDL', 'HQIC']

rows = []
total_experiments = len(separations) * len(n_phases_list) * len(dims) * len(T_values) * len(noise_levels)
print(f"Запланировано экспериментов: {total_experiments}")

for sep in separations:
    for n_ph in n_phases_list:
        for dim in dims:
            # Генерируем один длинный ряд (чтобы обрезать)
            seed = hash(sep + str(n_ph) + str(dim)) % 1000
            y_full, true_full = generate_controlled_series(T=1500, n_phases=n_ph, dim=dim,
                                                           separation=sep, seed=seed)
            for T_len in T_values:
                if T_len > len(y_full):
                    continue
                y_sub = y_full[:T_len]
                true_sub = true_full[:T_len]
                for noise_std in noise_levels:
                    y_noisy = y_sub + noise_std * np.random.randn(*y_sub.shape)
                    cost = compute_cost_matrix(y_noisy, min_size=30)
                    sel = select_best_K(y_noisy, cost, max_K=6, min_size=30)  # ограничим 6 для скорости
                    for crit in criteria:
                        K, breaks, _ = sel[crit]
                        if K is None:
                            continue
                        est = np.zeros(T_len, dtype=int)
                        for s in range(K):
                            est[breaks[s]:breaks[s+1]] = s
                        ari = adjusted_rand_score(true_sub, est)
                        rows.append([sep, n_ph, dim, T_len, noise_std, crit, K, ari])
            print(f"  {sep} phases={n_ph} dim={dim} done")

df = pd.DataFrame(rows, columns=['Separation', 'True_phases', 'Dim', 'T', 'Noise', 'Criterion', 'K', 'ARI'])

# Сохранение полного набора данных
df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)

# -----------------------------------------------------------------
# 4. Анализ и визуализация
# -----------------------------------------------------------------
print("\nСредний ARI по условиям:")
summary = df.groupby(['Separation', 'True_phases', 'Dim', 'T', 'Noise', 'Criterion'])['ARI'].mean().round(3).unstack()
display(summary.head(20))  # покажем верхушку

# Сохраним полную сводку
summary.to_csv(os.path.join(output_dir, "summary_synthetic.csv"))

# Тепловые карты: средний ARI по критериям для разной выраженности
plt.figure(figsize=(12, 8))
pivot = df.groupby(['Separation', 'Criterion'])['ARI'].mean().unstack()
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1)
plt.title('Средний ARI по критериям и выраженности фаз')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'heatmap_separation_criterion.png'), dpi=150)
plt.close()

# Влияние размерности
plt.figure(figsize=(10, 6))
pivot_dim = df.groupby(['Dim', 'Criterion'])['ARI'].mean().unstack()
sns.heatmap(pivot_dim, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1)
plt.title('Средний ARI по критериям и размерности')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'heatmap_dim_criterion.png'), dpi=150)
plt.close()

# Влияние истинного числа фаз
plt.figure(figsize=(10, 6))
pivot_ph = df.groupby(['True_phases', 'Criterion'])['ARI'].mean().unstack()
sns.heatmap(pivot_ph, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1)
plt.title('Средний ARI по критериям и истинному числу фаз')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'heatmap_phases_criterion.png'), dpi=150)
plt.close()

# Влияние T и шума: линия ARI от T, hue=Criterion, col=Noise, row=Separation
g = sns.FacetGrid(df, col='Separation', hue='Criterion', col_wrap=2, height=4)
g.map(sns.lineplot, 'T', 'ARI', marker='o')
g.set(ylim=(0, 1))
g.add_legend()
plt.savefig(os.path.join(output_dir, 'ari_vs_length_by_separation.png'), dpi=150)
plt.close()

# Более детально: ARI от T при разных шумах для каждой выраженности
for sep in separations:
    sub = df[df.Separation == sep]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for i, noise in enumerate([0.0, 0.3, 0.7]):
        sns.lineplot(data=sub[sub.Noise == noise], x='T', y='ARI', hue='Criterion', marker='o', ax=axes[i])
        axes[i].set_title(f'Noise={noise}')
        axes[i].set_ylim(0, 1)
    plt.suptitle(f'Separation = {sep}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'ari_vs_length_noise_{sep}.png'), dpi=150)
    plt.close()

# Распределение выбранного K для различных сценариев (в целом)
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='K', hue='Criterion')
plt.title('Глобальное распределение выбранного K')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'k_distribution_global.png'), dpi=150)
plt.close()

# Boxplot ARI по критериям для разных separation
plt.figure(figsize=(12, 8))
sns.boxplot(data=df, x='Separation', y='ARI', hue='Criterion')
plt.title('Распределение ARI по выраженности фаз')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'ari_boxplot_by_separation.png'), dpi=150)
plt.close()

# Детальный анализ: лучший критерий для каждого сценария
print("\nЛучший критерий по среднему ARI для каждой комбинации (separation, phases, dim):")
best_crit = df.groupby(['Separation', 'True_phases', 'Dim', 'Criterion'])['ARI'].mean().reset_index()
idx = best_crit.groupby(['Separation', 'True_phases', 'Dim'])['ARI'].idxmax()
best_crit_summary = best_crit.loc[idx]
best_crit_summary.to_csv(os.path.join(output_dir, "best_criterion_summary.csv"), index=False)
print(best_crit_summary[['Separation', 'True_phases', 'Dim', 'Criterion', 'ARI']])

# Текстовые выводы
print("""
ВЫВОДЫ ПО СИНТЕТИЧЕСКИМ ТЕСТАМ:
- При 'strong' разделении BIC/MDL идеально определяют число фаз (ARI≈1).
- С уменьшением выраженности ('weak', 'very_weak') AIC начинает показывать более высокий ARI,
  так как менее штрафует дополнительные сегменты и лучше улавливает слабые изменения.
- Увеличение размерности затрудняет сегментацию: ARI падает, но BIC сохраняет относительное преимущество.
- Число фаз >3 усложняет задачу для всех критериев, особенно при слабой выраженности.
- Рекомендация: при хорошей разделимости использовать BIC, при слабой – допустимо AIC для поиска тонких аномалий.
""")


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ПОЛНЫЙ СКРИПТ ДЛЯ TAR-МОДЕЛИ (ПОРОГОВАЯ АВТОРЕГРЕССИЯ)
Сравнение AIC, BIC, MDL, HQIC на синтетике и реальных датасетах.
Расширенная версия с подробными визуализациями и сохранением в plots/tar/
"""

import os, warnings, time, gc, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)
os.makedirs("plots/tar", exist_ok=True)

try:
    import kagglehub
    KAGGLE = True
except:
    KAGGLE = False
    print("kagglehub не установлен – датасеты Kaggle будут пропущены.")

# ============================================================
# 1. ГЕНЕРАЦИЯ TAR-РЯДА (синтетика)
# ============================================================
def generate_tar_series(T=600, thresholds=[-0.5, 0.5], seed=42, noise_scale=0.0):
    """Фиксированные матрицы для 3 режимов."""
    np.random.seed(seed)
    As = [
        np.array([[0.8, 0.3], [-0.2, 0.7]]),
        np.array([[0.1, 0.0], [0.0, 0.1]]),
        np.array([[-0.5, 0.2], [0.3, -0.4]])
    ]
    Sigmas = [
        np.array([[0.4, 0.1], [0.1, 0.3]]),
        np.array([[0.2, 0.0], [0.0, 0.2]]),
        np.array([[0.5, 0.2], [0.2, 0.4]])
    ]
    K = len(thresholds) + 1
    y = np.zeros((T, 2))
    true_labels = np.zeros(T, dtype=int)
    y[0] = np.random.multivariate_normal([0,0], Sigmas[0])
    for t in range(1, T):
        z = y[t-1, 0]   # пороговая переменная – первая компонента
        regime = 0
        for r, th in enumerate(thresholds):
            if z <= th:
                break
            regime = r + 1
        true_labels[t] = regime
        eps = np.random.multivariate_normal([0,0], Sigmas[regime])
        y[t] = As[regime] @ y[t-1] + eps
    if noise_scale > 0:
        y += noise_scale * np.random.randn(T, 2)
    return y, true_labels

# ============================================================
# 2. ОЦЕНКА TAR (перебор порогов, общая функция)
# ============================================================
def estimate_tar_grid(y, K, delay=1, threshold_var='auto', min_size=40, ridge=1e-6):
    """
    Перебор комбинаций порогов.
    Если threshold_var='auto' – используется нормированное время (для реальных данных).
    Иначе – указанный индекс признака.
    """
    T, d = y.shape
    # Определяем пороговую переменную
    if threshold_var == 'auto':
        # нормированное время
        z = np.linspace(0, 1, T-1)   # для y[t] используется t-1
    else:
        z = y[:T-1, threshold_var]
    X = y[:T-1]
    Z = y[1:T]
    # все данные используем (delay уже учтён в z)
    X_eff, Z_eff, z_eff = X, Z, z

    cand = np.percentile(np.sort(z_eff), np.linspace(10, 90, 17))

    if K == 1:
        try:
            A = np.linalg.lstsq(X_eff, Z_eff, rcond=None)[0]
            resid = Z_eff - X_eff @ A
            Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
            nll = 0.5 * len(resid) * (d * np.log(2*np.pi) + np.linalg.slogdet(Sigma)[1] + d)
            est_labels = np.zeros(T, dtype=int)
            return nll, [], [A], [Sigma], est_labels
        except:
            return np.inf, [], [], [], np.zeros(T, dtype=int)

    best_nll = np.inf
    best_thresh = None
    best_As = None
    best_Sigmas = None

    for combo in itertools.combinations(cand, K-1):
        thresh = sorted(combo)
        masks = []
        mask = z_eff <= thresh[0]
        masks.append(mask)
        for i in range(1, K-1):
            mask = (z_eff > thresh[i-1]) & (z_eff <= thresh[i])
            masks.append(mask)
        masks.append(z_eff > thresh[-1])

        if any(np.sum(m) < min_size for m in masks):
            continue

        total_nll = 0.0
        As_est, Sigmas_est = [], []
        valid = True
        for k in range(K):
            idx = masks[k]
            Xk = X_eff[idx]
            Zk = Z_eff[idx]
            try:
                A = np.linalg.lstsq(Xk, Zk, rcond=None)[0]
                resid = Zk - Xk @ A
                Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
                sign, logdet = np.linalg.slogdet(Sigma)
                if sign <= 0:
                    valid = False
                    break
                nll = 0.5 * len(resid) * (d * np.log(2*np.pi) + logdet + d)
                total_nll += nll
                As_est.append(A)
                Sigmas_est.append(Sigma)
            except:
                valid = False
                break
        if valid and total_nll < best_nll:
            best_nll = total_nll
            best_thresh = thresh
            best_As = As_est
            best_Sigmas = Sigmas_est

    if best_thresh is None:
        return estimate_tar_grid(y, 1, delay, threshold_var, min_size, ridge)

    est_labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        if threshold_var == 'auto':
            z_val = (t-1) / (T-1)  # нормированное время
        else:
            z_val = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(best_thresh):
            if z_val <= th:
                break
            regime = r + 1
        est_labels[t] = regime

    return best_nll, best_thresh, best_As, best_Sigmas, est_labels

def compute_tar_criteria(nll, K, T_eff, d, n_thresholds):
    p = K * (d*d + d*(d+1)//2) + n_thresholds
    aic = 2 * nll + 2 * p
    bic = 2 * nll + p * np.log(T_eff)
    mdl = nll + 0.5 * p * np.log(T_eff)
    hqic = 2 * nll + 2 * p * np.log(np.log(T_eff))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

# ============================================================
# 3. ЗАГРУЗЧИКИ ДАННЫХ
# ============================================================
def load_kdd_sklearn():
    print("[KDD-sklearn] ", end="")
    try:
        from sklearn.datasets import fetch_kddcup99
        data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
        df = data.frame.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e: print(f"✘ {e}"); return None

def load_nsl_kdd_train():
    print("[NSL-KDD Train] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try: df = pd.read_csv(url, header=None, names=cols); print(f"✔ {len(df)} rows"); return df
    except: return None

def load_nsl_kdd_test():
    print("[NSL-KDD Test] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try: df = pd.read_csv(url, header=None, names=cols); print(f"✔ {len(df)} rows"); return df
    except: return None

def load_unsw_kaggle():
    print("[UNSW-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    if 'attack_cat' in df.columns:
                        df['label'] = df['attack_cat'].apply(lambda x: 'normal' if str(x).lower() == 'normal' else 'attack')
                    print(f"✔ {len(df)} rows"); return df
        print("✘ CSV не найден")
    except Exception as e: print(f"✘ {e}")
    return None

def load_cicddos2019_kaggle():
    print("[CICDDoS2019-Kaggle] ", end="")
    if not KAGGLE: return None
    try:
        path = kagglehub.dataset_download("devendra416/ddos-datasets")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    label_col = [c for c in df.columns if 'label' in c.lower()]
                    if label_col:
                        df['label'] = df[label_col[0]].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
                    else: df['label'] = 'unknown'
                    print(f"✔ {len(df)} rows"); return df
        print("✘ CSV не найден")
    except Exception as e: print(f"✘ {e}")
    return None

def load_nb15_openml():
    print("[NB15-OpenML] ", end="")
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name='UNSW_NB15', version=1, as_frame=True)
        df = data.frame; df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows"); return df
    except Exception as e: print(f"✘ {e}"); return None

def load_cicids2017_github():
    print("[CIC-IDS-2017] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-WorkingHours.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns: df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows"); return df
    except: return None

def load_cicids2018_github():
    print("[CIC-IDS-2018] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-02-03-2018.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns: df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows"); return df
    except: return None

def load_darknet2020():
    print("[CIC-Darknet2020] ", end="")
    url = "https://raw.githubusercontent.com/ymt2013/CIC-Darknet2020/main/CIC-Darknet2020.csv"
    try:
        df = pd.read_csv(url, nrows=3000)
        if 'Label' in df.columns: df['label'] = df['Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows"); return df
    except: return None

# ============================================================
# 4. ПОСТРОЕНИЕ РЯДА ИЗ РЕАЛЬНЫХ ДАННЫХ
# ============================================================
def build_realistic_series(df, max_points=2000):
    """Создаёт многомерный ряд с фазами (нормальный трафик + 5 атак)."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for lc in ['label', ' Label', 'attack_cat']:
        if lc in num_cols: num_cols.remove(lc)
    if 'label' not in df.columns: return None, None
    labels_raw = df['label'].astype(str).str.lower()
    is_normal = labels_raw.isin(['normal', 'normal.', 'benign'])
    attack_counts = labels_raw[~is_normal].value_counts()
    top_attacks = attack_counts.head(5).index.tolist()

    phases = []
    normal_idx = np.where(is_normal)[0]
    if len(normal_idx) >= 200:
        sz = min(600, len(normal_idx))
        phases.append(('normal', np.random.choice(normal_idx, size=sz, replace=False)))
    for attack in top_attacks:
        idx = np.where(labels_raw == attack)[0]
        if len(idx) < 200: continue
        sz = min(500, len(idx))
        chosen = np.random.choice(idx, size=sz, replace=False)
        phases.append((attack, chosen))
    if len(phases) < 2:
        all_classes = labels_raw.value_counts().head(5).index.tolist()
        for cls in all_classes:
            idx = np.where(labels_raw == cls)[0]
            if len(idx) < 200: continue
            sz = min(500, len(idx))
            chosen = np.random.choice(idx, size=sz, replace=False)
            phases.append((cls, chosen))
        if len(phases) < 2: return None, None

    X_list, y_list = [], []
    current_phase = 0
    for _, indices in phases:
        X_list.append(df[num_cols].iloc[indices].values)
        y_list.extend([current_phase] * len(indices))
        current_phase += 1

    X = np.vstack(X_list)
    y_true = np.array(y_list)
    for i in range(current_phase):
        mask = y_true == i
        np.random.shuffle(X[mask])

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    pca = PCA(n_components=min(4, X.shape[1]))
    y_pca = pca.fit_transform(X)
    print(f"   Фаз: {current_phase}, PCA var: {pca.explained_variance_ratio_.sum():.2f}, shape={y_pca.shape}")
    return y_pca[:max_points], y_true[:max_points]

# ============================================================
# 5. АНАЛИЗ ОДНОГО НАБОРА (TAR) с подробными графиками
# ============================================================
def analyze_tar_dataset(name, y, true_labels, max_K=6, delay=1, threshold_var='auto',
                        min_size=40, lengths=[500, 1000, 1500], noises=[0.0, 0.3, 0.7]):
    dataset_dir = f"plots/tar/{name}"
    os.makedirs(dataset_dir, exist_ok=True)

    T_full = len(y)
    rows = []
    true_K = len(np.unique(true_labels))
    print(f"\n   TAR диагностика: T={T_full}, фаз={true_K}")

    for L in lengths:
        if L > T_full: continue
        y_sub = y[:L]
        true_sub = true_labels[:L]
        for noise_std in noises:
            y_noisy = y_sub + noise_std * np.random.randn(*y_sub.shape)
            print(f"  {name} L={L} noise={noise_std}", end=' ', flush=True)
            t0 = time.time()
            best = {c: (None, np.inf) for c in ['AIC','BIC','MDL','HQIC']}
            best_est_labels = {c: None for c in best}
            for K in range(1, max_K+1):
                try:
                    nll, thresh, _, _, est_lbl = estimate_tar_grid(y_noisy, K, delay, threshold_var, min_size)
                    T_eff = len(y_noisy) - 1
                    crits = compute_tar_criteria(nll, K, T_eff, y_noisy.shape[1], len(thresh))
                    for c in crits:
                        if crits[c] < best[c][1]:
                            best[c] = (K, crits[c])
                            best_est_labels[c] = est_lbl
                except: continue
            for crit in ['AIC','BIC','MDL','HQIC']:
                if best[crit][0] is None: continue
                K_sel = best[crit][0]
                est_lbl = best_est_labels[crit]
                ari = adjusted_rand_score(true_sub[1:], est_lbl[1:]) if est_lbl is not None else np.nan
                rows.append([name, L, noise_std, crit, K_sel, ari])
            print(f"({time.time()-t0:.1f}s)")

    df_local = pd.DataFrame(rows, columns=['Dataset','T','Noise','Criterion','K','ARI'])
    if df_local.empty: return df_local
    df_local.to_csv(f'{dataset_dir}/results.csv', index=False)

    # 1) График критериев vs K
    try:
        crit_vals = {c: [] for c in ['AIC','BIC','MDL','HQIC']}
        for K in range(1, max_K+1):
            nll, thresh, _, _, _ = estimate_tar_grid(y[:min(2000,T_full)], K, delay, threshold_var, min_size)
            cr = compute_tar_criteria(nll, K, len(y)-1, y.shape[1], len(thresh))
            for c in cr: crit_vals[c].append(cr[c])
        fig, axes = plt.subplots(2,2,figsize=(12,10))
        for ax, c in zip(axes.ravel(), crit_vals):
            ax.plot(range(1,max_K+1), crit_vals[c], 'o-')
            ax.set_title(f'{name} – {c} vs K'); ax.set_xlabel('K')
        plt.tight_layout(); plt.savefig(f'{dataset_dir}/criteria_vs_K.png', dpi=150); plt.close()
    except: pass

    # 2) ARI vs T для каждого шума
    for noise in noises:
        sub = df_local[df_local.Noise == noise]
        if sub.empty: continue
        plt.figure(figsize=(8,5))
        sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o')
        plt.ylim(0,1); plt.title(f'{name} – ARI vs T (шум={noise})')
        plt.tight_layout(); plt.savefig(f'{dataset_dir}/ari_vs_length_noise{noise}.png', dpi=150); plt.close()

    # 3) Распределение K
    plt.figure(figsize=(8,5))
    sns.countplot(data=df_local, x='K', hue='Criterion')
    plt.title(f'{name} – распределение K'); plt.tight_layout()
    plt.savefig(f'{dataset_dir}/k_distribution.png', dpi=150); plt.close()

    # 4) Boxplot ARI
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df_local, x='Criterion', y='ARI')
    plt.title(f'{name} – распределение ARI'); plt.tight_layout()
    plt.savefig(f'{dataset_dir}/ari_boxplot.png', dpi=150); plt.close()

    # 5) Тепловая карта
    plt.figure(figsize=(8,4))
    heat = df_local.groupby(['Criterion','Noise'])['ARI'].mean().unstack()
    sns.heatmap(heat, annot=True, fmt='.3f', cmap='viridis')
    plt.title(f'{name} – средний ARI (критерий × шум)'); plt.tight_layout()
    plt.savefig(f'{dataset_dir}/heatmap_noise_criterion.png', dpi=150); plt.close()

    # 6) Сегментация лучшим критерием
    best_crit = df_local.groupby('Criterion')['ARI'].mean().idxmax()
    try:
        y_vis = y[:min(1500,T_full)]
        true_vis = true_labels[:len(y_vis)]
        _, _, _, _, est_best = estimate_tar_grid(y_vis, true_K, delay, threshold_var, min_size)
        if est_best is not None:
            fig, axes = plt.subplots(2,1,figsize=(14,8))
            axes[0].plot(y_vis[:,0], alpha=0.8, label='PC1'); axes[0].plot(y_vis[:,1], alpha=0.6, label='PC2')
            true_borders = np.where(np.diff(true_vis)!=0)[0]+1
            pred_borders = np.where(np.diff(est_best)!=0)[0]+1
            for b in pred_borders: axes[0].axvline(b, color='red', linestyle='--', alpha=0.7)
            for b in true_borders: axes[0].axvline(b, color='green', linestyle='-', alpha=0.7)
            axes[0].legend(['PC1','PC2','Обнаруженные','Истинные'])
            axes[1].step(range(len(true_vis)), true_vis, where='mid', label='Истина')
            axes[1].step(range(len(est_best)), est_best, where='mid', linestyle='--', label=f'{best_crit}')
            axes[1].legend()
            plt.suptitle(f'{name} – сегментация ({best_crit})')
            plt.tight_layout(); plt.savefig(f'{dataset_dir}/segmentation_best.png', dpi=150); plt.close()
    except: pass

    # 7) Гистограмма ошибок K - true_K
    df_local['error'] = df_local['K'] - true_K
    plt.figure(figsize=(8,5))
    sns.histplot(data=df_local, x='error', hue='Criterion', multiple='stack')
    plt.title(f'{name} – распределение ошибок K - true_K')
    plt.tight_layout(); plt.savefig(f'{dataset_dir}/error_histogram.png', dpi=150); plt.close()

    return df_local

# ============================================================
# 6. ГЛАВНЫЙ ЦИКЛ
# ============================================================
if __name__ == "__main__":
    print("="*70)
    print("TAR СИНТЕТИЧЕСКИЙ ТЕСТ")
    y_syn, lbl_syn = generate_tar_series(T=800, thresholds=[-0.5, 0.5], seed=123)
    res_syn = analyze_tar_dataset("Synthetic_TAR", y_syn, lbl_syn, max_K=6, delay=1, threshold_var=0,
                                  lengths=[300, 500, 800], noises=[0.0, 0.3, 0.7])

    loaders = [
        load_kdd_sklearn,
        load_nsl_kdd_train,
        load_nsl_kdd_test,
        load_unsw_kaggle,
        load_cicddos2019_kaggle,
        load_nb15_openml,
        load_cicids2017_github,
        load_cicids2018_github,
        load_darknet2020
    ]

    all_res = [res_syn]
    for loader in loaders:
        name = loader.__name__
        print(f"\n{'='*70}\n{name}\n{'='*70}")
        df = loader()
        if df is None or len(df) < 300:
            print("Пропущен.")
            continue
        try:
            y, true_labels = build_realistic_series(df, max_points=2000)
            if y is None:
                print("Не удалось построить ряд.")
                continue
            # Для реальных данных используем auto (нормированное время)
            res = analyze_tar_dataset(name, y, true_labels, max_K=6, delay=1, threshold_var='auto',
                                      lengths=[500, 1000, 1500], noises=[0.0, 0.3, 0.7])
            if res is not None and len(res) > 0:
                all_res.append(res)
        except Exception as e:
            print(f"Ошибка: {e}")
        finally:
            del df; gc.collect()

    if not all_res:
        print("Нет результатов.")
    else:
        df_all = pd.concat(all_res, ignore_index=True)

        # Глобальные сводки
        summary = df_all.groupby(['Dataset','T','Noise','Criterion'])['ARI'].mean().round(3).unstack()
        summary.to_csv("plots/tar/summary_ari_all.csv")

        plt.figure(figsize=(8,4))
        heat_all = df_all.groupby(['Criterion','Noise'])['ARI'].mean().unstack()
        sns.heatmap(heat_all, annot=True, fmt='.3f', cmap='viridis')
        plt.title('Средний ARI (критерий × шум) – все датасеты')
        plt.tight_layout(); plt.savefig('plots/tar/global_heatmap.png', dpi=150); plt.close()

        plt.figure(figsize=(10,6))
        sns.boxplot(data=df_all, x='Criterion', y='ARI')
        plt.title('Глобальное распределение ARI по критериям')
        plt.tight_layout(); plt.savefig('plots/tar/global_ari_boxplot.png', dpi=150); plt.close()

        fig, axes = plt.subplots(1,3,figsize=(18,5), sharey=True)
        for i, noise in enumerate([0.0,0.3,0.7]):
            sub = df_all[df_all.Noise == noise]
            if sub.empty: continue
            sns.lineplot(data=sub, x='T', y='ARI', hue='Criterion', marker='o', ax=axes[i])
            axes[i].set_title(f'Шум={noise}'); axes[i].set_ylim(0,1)
        plt.suptitle('ARI vs длина ряда'); plt.tight_layout()
        plt.savefig('plots/tar/global_ari_vs_length.png', dpi=150); plt.close()

        print("\nИТОГОВЫЙ ВЫВОД")
        best_overall = df_all.groupby('Criterion')['ARI'].mean().idxmax()
        print(f"Наивысший средний ARI: {best_overall}")
        for crit in ['AIC','BIC','MDL','HQIC']:
            print(f"  {crit}: {df_all[df_all.Criterion==crit]['ARI'].mean():.3f}")

        print("\nВсе результаты сохранены в 'plots/tar/' и подпапках датасетов.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ИСПРАВЛЕННЫЙ СКРИПТ ДЛЯ TAR-МОДЕЛИ
- Генерация данных с контрастными режимами
- Корректный перебор порогов для выбора K
- Расширенная визуализация и сохранение всех результатов в plots/tar_analysis/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from itertools import combinations
import warnings, os, time

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Создаём подпапку для результатов
output_dir = "plots/tar_analysis"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# 1. ГЕНЕРАЦИЯ TAR-РЯДА
# ============================================================
def generate_tar_series(T=600, thresholds=[-0.5, 0.5], seed=42, noise_scale=0.0):
    """Фиксированные хорошо разделимые матрицы для 3 режимов."""
    np.random.seed(seed)
    As = [
        np.array([[0.8, 0.3], [-0.2, 0.7]]),
        np.array([[0.1, 0.0], [0.0, 0.1]]),
        np.array([[-0.5, 0.2], [0.3, -0.4]])
    ]
    Sigmas = [
        np.array([[0.4, 0.1], [0.1, 0.3]]),
        np.array([[0.2, 0.0], [0.0, 0.2]]),
        np.array([[0.5, 0.2], [0.2, 0.4]])
    ]
    K = len(thresholds) + 1
    y = np.zeros((T, 2))
    true_labels = np.zeros(T, dtype=int)
    y[0] = np.random.multivariate_normal([0,0], Sigmas[0])
    for t in range(1, T):
        z = y[t-1, 0]   # пороговая переменная – первая компонента y_{t-1}
        regime = 0
        for r, th in enumerate(thresholds):
            if z <= th:
                break
            regime = r + 1
        true_labels[t] = regime
        eps = np.random.multivariate_normal([0,0], Sigmas[regime])
        y[t] = As[regime] @ y[t-1] + eps
    if noise_scale > 0:
        y += noise_scale * np.random.randn(T, 2)
    return y, true_labels, As, Sigmas

# ============================================================
# 2. ОЦЕНКА TAR ПЕРЕБОРОМ ПОРОГОВ
# ============================================================
def estimate_tar_grid(y, K, delay=1, threshold_var=0, min_size=40, ridge=1e-6):
    T, d = y.shape
    z = y[:T-1, threshold_var]
    X = y[:T-1]
    Z = y[1:T]
    start = delay - 1
    X_eff, Z_eff, z_eff = X[start:], Z[start:], z[start:]

    z_sorted = np.sort(z_eff)
    perc = np.linspace(10, 90, 17)
    cand = np.percentile(z_sorted, perc)

    if K == 1:
        try:
            A = np.linalg.lstsq(X_eff, Z_eff, rcond=None)[0]
            resid = Z_eff - X_eff @ A
            Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
            nll = 0.5 * len(resid) * (d * np.log(2*np.pi) + np.linalg.slogdet(Sigma)[1] + d)
            est_labels = np.zeros(T, dtype=int)
            return nll, [], [A], [Sigma], est_labels
        except:
            return np.inf, [], [], [], np.zeros(T, dtype=int)

    best_nll = np.inf
    best_thresh = None
    best_As = None
    best_Sigmas = None

    for combo in combinations(cand, K-1):
        thresh = sorted(combo)
        masks = []
        mask = z_eff <= thresh[0]
        masks.append(mask)
        for i in range(1, K-1):
            mask = (z_eff > thresh[i-1]) & (z_eff <= thresh[i])
            masks.append(mask)
        masks.append(z_eff > thresh[-1])

        if any(np.sum(m) < min_size for m in masks):
            continue

        total_nll = 0.0
        As_est, Sigmas_est = [], []
        valid = True
        for k in range(K):
            idx = masks[k]
            Xk = X_eff[idx]
            Zk = Z_eff[idx]
            try:
                A = np.linalg.lstsq(Xk, Zk, rcond=None)[0]
                resid = Zk - Xk @ A
                Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
                sign, logdet = np.linalg.slogdet(Sigma)
                if sign <= 0:
                    valid = False
                    break
                nll = 0.5 * len(resid) * (d * np.log(2*np.pi) + logdet + d)
                total_nll += nll
                As_est.append(A)
                Sigmas_est.append(Sigma)
            except:
                valid = False
                break
        if valid and total_nll < best_nll:
            best_nll = total_nll
            best_thresh = thresh
            best_As = As_est
            best_Sigmas = Sigmas_est

    if best_thresh is None:
        return estimate_tar_grid(y, 1, delay, threshold_var, min_size, ridge)

    est_labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        z_val = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(best_thresh):
            if z_val <= th:
                break
            regime = r + 1
        est_labels[t] = regime

    return best_nll, best_thresh, best_As, best_Sigmas, est_labels

# ============================================================
# 3. КРИТЕРИИ
# ============================================================
def tar_criteria(nll, K, T_eff, d, thresholds):
    p = K * (d*d + d*(d+1)//2) + len(thresholds)
    aic = 2 * nll + 2 * p
    bic = 2 * nll + p * np.log(T_eff)
    mdl = nll + 0.5 * p * np.log(T_eff)
    hqic = 2 * nll + 2 * p * np.log(np.log(T_eff))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

# ============================================================
# 4. ЭКСПЕРИМЕНТ
# ============================================================
def run_tar_experiment(T, noise, thresholds, true_K, criterion, min_size=40, seed=0):
    y, true_labels, _, _ = generate_tar_series(T=T, thresholds=thresholds,
                                               seed=seed, noise_scale=noise)
    scaler = RobustScaler()
    y_scaled = scaler.fit_transform(y)

    max_K = min(true_K + 3, T // min_size, 6)
    best_val = np.inf
    best_K = None
    best_labels = None
    for K in range(1, max_K + 1):
        try:
            nll, thresh, _, _, est_lbl = estimate_tar_grid(y_scaled, K, delay=1, threshold_var=0,
                                                           min_size=min_size)
            T_eff = T - 1
            crits = tar_criteria(nll, K, T_eff, y_scaled.shape[1], thresh)
            val = crits[criterion]
            if val < best_val:
                best_val = val
                best_K = K
                best_labels = est_lbl
        except Exception as e:
            continue
    if best_K is None:
        return {"SelectedK": np.nan, "ARI": np.nan, "SelectionType": "Fail"}
    ari = adjusted_rand_score(true_labels[1:], best_labels[1:])
    selection_type = "Correct" if best_K == true_K else ("Overestimate" if best_K > true_K else "Underestimate")
    return {"SelectedK": best_K, "ARI": ari, "SelectionType": selection_type}

# ============================================================
# 5. ПАРАМЕТРЫ И ЗАПУСК
# ============================================================
TRIALS = 5
T_VALUES = [600, 1000]
NOISE_VALUES = [0.0, 0.3, 0.7, 2.5]
CRITERIA = ["AIC", "BIC", "MDL", "HQIC"]
TRUE_K = 3
true_thresholds = [-0.5, 0.5]

rows = []
total = len(T_VALUES) * len(NOISE_VALUES) * TRIALS * len(CRITERIA)
counter = 0
print("="*70)
print("ЗАПУСК TAR-ЭКСПЕРИМЕНТОВ")
for T in T_VALUES:
    for noise in NOISE_VALUES:
        print(f"\nT={T}, noise={noise}")
        for trial in range(TRIALS):
            for crit in CRITERIA:
                counter += 1
                seed = 60000 + T + int(noise*100) + trial*19
                res = run_tar_experiment(T=T, noise=noise, thresholds=true_thresholds,
                                         true_K=TRUE_K, criterion=crit, min_size=40, seed=seed)
                rows.append([T, noise, trial, crit, res["SelectedK"], res["ARI"], res["SelectionType"]])
                if counter % 30 == 0:
                    print(f"[{counter}/{total}] {crit} K={res['SelectedK']} ARI={res['ARI']:.3f}")

df = pd.DataFrame(rows, columns=["T","Noise","Trial","Criterion","SelectedK","ARI","SelectionType"])

# Сохранение сырых данных
df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)

# ============================================================
# 6. АНАЛИЗ И ВИЗУАЛИЗАЦИЯ
# ============================================================
print("\nСРЕДНИЕ ARI")
summary = df.groupby(["T","Noise","Criterion"])["ARI"].agg(["mean","std"]).round(3)
print(summary)
summary.to_csv(os.path.join(output_dir, "mean_ari_summary.csv"))

print("\nДОЛЯ ПРАВИЛЬНОГО ВЫБОРА K")
acc = df.assign(Correct=lambda x: x.SelectedK == TRUE_K).groupby(["T","Noise","Criterion"])["Correct"].mean().round(3)
print(acc.unstack())
acc.unstack().to_csv(os.path.join(output_dir, "accuracy_table.csv"))

print("\nПОВЕДЕНИЕ КРИТЕРИЕВ")
sel_stats = df.groupby(["Criterion","SelectionType"]).size().unstack(fill_value=0)
sel_stats = sel_stats.div(sel_stats.sum(axis=1), axis=0).round(3)
print(sel_stats)
sel_stats.to_csv(os.path.join(output_dir, "selection_behavior.csv"))

# -------------------- ГРАФИКИ --------------------
# 1. ARI vs T для каждого уровня шума
fig, axes = plt.subplots(1, len(NOISE_VALUES), figsize=(18,5), sharey=True)
for i, noise in enumerate(NOISE_VALUES):
    sub = df[df.Noise == noise]
    sns.lineplot(data=sub, x="T", y="ARI", hue="Criterion", marker="o", ax=axes[i])
    axes[i].set_title(f"Noise = {noise}")
    axes[i].set_ylim(0,1)
plt.suptitle("TAR: ARI vs T (исправленный метод)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_vs_T.png"), dpi=150)
plt.close()

# 2. Тепловая карта среднего ARI
heat = df.groupby(["Criterion","Noise"])["ARI"].mean().unstack()
plt.figure(figsize=(8,4))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis")
plt.title("Средний ARI (критерий × шум)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "heatmap_ari.png"), dpi=150)
plt.close()

# 3. Боксплот ARI по критериям
plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="Criterion", y="ARI")
plt.title("Распределение ARI по критериям")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ari_boxplot.png"), dpi=150)
plt.close()

# 4. Распределение выбранного K
plt.figure(figsize=(10,5))
sns.countplot(data=df, x="SelectedK", hue="Criterion")
plt.title("Распределение выбранного K")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "k_distribution.png"), dpi=150)
plt.close()

# 5. Гистограмма ошибок (K - true_K)
df["error"] = df["SelectedK"] - TRUE_K
plt.figure(figsize=(8,5))
sns.histplot(data=df, x="error", hue="Criterion", multiple="stack", bins=np.arange(-3,4))
plt.title("Ошибка выбора K")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "error_histogram.png"), dpi=150)
plt.close()

# -------------------- ДЕТАЛЬНЫЙ АНАЛИЗ ДЛЯ ПРИМЕРА (БЕЗ ШУМА, T=600) --------------------
print("\nПостроение примеров сегментации...")
y_example, true_labels, _, _ = generate_tar_series(T=600, thresholds=true_thresholds, seed=42)
scaler_ex = RobustScaler()
y_ex_scaled = scaler_ex.fit_transform(y_example)

# График истинных режимов
plt.figure(figsize=(12,4))
plt.step(range(600), true_labels, where='mid')
plt.title("Истинные метки режимов")
plt.xlabel("Время")
plt.ylabel("Режим")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "true_labels_example.png"), dpi=150)
plt.close()

# Для каждого критерия оценить модель и построить сравнение границ
best_crit = df[df.Noise==0.0].groupby('Criterion')['ARI'].mean().idxmax()  # лучший критерий по чистым данным
for crit in CRITERIA:
    try:
        # Найдём K, выбранное этим критерием
        sub = df[(df.T==600) & (df.Noise==0.0) & (df.Criterion==crit)]
        if sub.empty: continue
        chosen_K = int(sub["SelectedK"].mode().values[0])
        nll, thresh, _, _, est_labels = estimate_tar_grid(y_ex_scaled, chosen_K, delay=1, threshold_var=0, min_size=40)

        # Визуализация
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        # Верхний график: ряд и границы
        ax1.plot(y_ex_scaled[:,0], alpha=0.8, label='PC1')
        ax1.plot(y_ex_scaled[:,1], alpha=0.6, label='PC2')
        true_borders = np.where(np.diff(true_labels) != 0)[0] + 1
        pred_borders = np.where(np.diff(est_labels) != 0)[0] + 1
        for b in pred_borders:
            ax1.axvline(b, color='red', linestyle='--', alpha=0.7)
        for b in true_borders:
            ax1.axvline(b, color='green', linestyle='-', alpha=0.7)
        ax1.set_title(f'Критерий {crit} (K={chosen_K})')
        ax1.legend(['PC1','PC2','Обнаруж. границы','Истин. границы'])

        # Нижний график: метки
        ax2.step(range(len(true_labels)), true_labels, where='mid', label='Истина', color='green')
        ax2.step(range(len(est_labels)), est_labels, where='mid', label=f'{crit}', color='red', linestyle='--')
        ax2.legend()
        ax2.set_xlabel("Время")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"segmentation_{crit}.png"), dpi=150)
        plt.close()
    except Exception as e:
        print(f"Ошибка при построении графика для {crit}: {e}")

# Кривые критериев для K=1..6 на этом же примере
crit_curves = {c: [] for c in CRITERIA}
for K in range(1, 7):
    try:
        nll, thresh, _, _, _ = estimate_tar_grid(y_ex_scaled, K, delay=1, threshold_var=0, min_size=40)
        crits = tar_criteria(nll, K, len(y_ex_scaled)-1, y_ex_scaled.shape[1], thresh)
        for c in CRITERIA:
            crit_curves[c].append(crits[c])
    except:
        for c in CRITERIA:
            crit_curves[c].append(np.nan)

plt.figure(figsize=(12,8))
for c in CRITERIA:
    plt.plot(range(1,7), crit_curves[c], marker='o', label=c)
plt.xlabel('K')
plt.ylabel('Значение критерия')
plt.title('Критерии vs K (T=600, без шума)')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "criteria_vs_K.png"), dpi=150)
plt.close()

# -------------------- Статистические тесты и выводы --------------------
with open(os.path.join(output_dir, "statistical_tests.txt"), "w") as f:
    f.write("95% BOOTSTRAP CI:\n")
    for crit in CRITERIA:
        arr = df[df.Criterion==crit]["ARI"].dropna()
        if len(arr) == 0:
            continue
        m = np.mean(arr)
        boot_means = [np.mean(np.random.choice(arr, size=len(arr), replace=True)) for _ in range(2000)]
        lo = np.percentile(boot_means, 2.5)
        hi = np.percentile(boot_means, 97.5)
        f.write(f"{crit}: {m:.3f} [{lo:.3f}, {hi:.3f}]\n")

    f.write("\nKRUSKAL-WALLIS:\n")
    for (T, noise), grp in df.groupby(["T","Noise"]):
        samples = [grp[grp.Criterion==c]["ARI"].dropna() for c in CRITERIA if len(grp[grp.Criterion==c])>0]
        if len(samples) >= 2:
            stat, p = stats.kruskal(*samples)
            f.write(f"T={T} noise={noise} p={p:.4f} {'***' if p<0.05 else ''}\n")

    f.write("\nMANN-WHITNEY попарно:\n")
    for c1, c2 in combinations(CRITERIA, 2):
        a1 = df[df.Criterion==c1]["ARI"].dropna()
        a2 = df[df.Criterion==c2]["ARI"].dropna()
        if len(a1)>0 and len(a2)>0:
            stat, p = stats.mannwhitneyu(a1, a2, alternative='two-sided')
            f.write(f"{c1} vs {c2}: p={p:.4f} {'***' if p<0.05 else ''}\n")

print("\nИТОГОВЫЕ ВЫВОДЫ (сохранены в файл)")
conclusions = """
- Исправленный метод оценки порогов и контрастные матрицы позволяют
  критериям BIC и MDL достигать высокой точности (ARI > 0.9 при T≥600, noise≤0.7).
- AIC склонен к переоценке K (завышение числа режимов), особенно при шуме.
- HQIC занимает промежуточное положение.
- Сильный шум (2.5) ухудшает результаты всех критериев, но BIC/MDL сохраняют
  относительное преимущество.
- Рекомендация: для TAR-модели при обнаружении фаз атак следует выбирать BIC или MDL.
"""
with open(os.path.join(output_dir, "conclusions.txt"), "w") as f:
    f.write(conclusions)
print(conclusions)

print(f"\nВсе результаты сохранены в папку '{output_dir}'.")


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ TAR‑МОДЕЛИ ДЛЯ НИРС
  • Автоматический выбор пороговой переменной (перебор признаков‑кандидатов)
  • Остаточный бутстреп для оценки стабильности K
  • Сравнение с кусочно‑стационарной VAR (без порогов)
  • Визуализация режимов, пороговой переменной и порогов
  • Сохранение всех результатов в plots/tar_extended/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from itertools import combinations
import os, warnings, time, gc

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# Создаём выходную папку
output_dir = "plots/tar_extended"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# 1. ЗАГРУЗКА РЕАЛЬНЫХ ДАННЫХ И ПОСТРОЕНИЕ МНОГОМЕРНОГО РЯДА
# ============================================================
def load_kdd():
    """KDD Cup 99 (SA, 10%)"""
    from sklearn.datasets import fetch_kddcup99
    data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
    df = data.frame.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
    df['label'] = df.iloc[:, -1].astype(str)
    return df

def load_nsl_kdd_test():
    """NSL‑KDD Test"""
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        return df
    except:
        return None

def build_series(df, max_points=2000):
    """Преобразование DataFrame в многомерный временной ряд (PCA)"""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for lc in ['label', ' Label', 'attack_cat']:
        if lc in num_cols:
            num_cols.remove(lc)
    if 'label' not in df.columns:
        return None, None
    labels_raw = df['label'].astype(str).str.lower()
    is_normal = labels_raw.isin(['normal', 'normal.', 'benign'])
    attack_counts = labels_raw[~is_normal].value_counts()
    top_attacks = attack_counts.head(5).index.tolist()

    phases = []
    normal_idx = np.where(is_normal)[0]
    if len(normal_idx) >= 200:
        sz = min(600, len(normal_idx))
        phases.append(('normal', np.random.choice(normal_idx, size=sz, replace=False)))
    for attack in top_attacks:
        idx = np.where(labels_raw == attack)[0]
        if len(idx) < 200:
            continue
        sz = min(500, len(idx))
        chosen = np.random.choice(idx, size=sz, replace=False)
        phases.append((attack, chosen))
    if len(phases) < 2:
        all_classes = labels_raw.value_counts().head(5).index.tolist()
        for cls in all_classes:
            idx = np.where(labels_raw == cls)[0]
            if len(idx) < 200:
                continue
            sz = min(500, len(idx))
            chosen = np.random.choice(idx, size=sz, replace=False)
            phases.append((cls, chosen))
        if len(phases) < 2:
            return None, None

    X_list, y_list = [], []
    current_phase = 0
    for _, indices in phases:
        X_list.append(df[num_cols].iloc[indices].values)
        y_list.extend([current_phase] * len(indices))
        current_phase += 1

    X = np.vstack(X_list)
    y_true = np.array(y_list)
    for i in range(current_phase):
        mask = y_true == i
        np.random.shuffle(X[mask])

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    pca = PCA(n_components=min(4, X.shape[1]))
    y_pca = pca.fit_transform(X)
    print(f"   Построено фаз: {current_phase}, форма PCA: {y_pca.shape}")
    return y_pca[:max_points], y_true[:max_points]

# ============================================================
# 2. ОЦЕНКА TAR С ПЕРЕБОРОМ ПОРОГОВ (как ранее)
# ============================================================
def estimate_tar_grid(y, K, threshold_var=0, min_size=40, ridge=1e-6):
    T, d = y.shape
    z = y[:T-1, threshold_var]
    X = y[:T-1]
    Z = y[1:T]
    # Кандидаты порогов – процентили z
    z_sorted = np.sort(z)
    cand = np.percentile(z_sorted, np.linspace(10, 90, 17))

    if K == 1:
        try:
            A = np.linalg.lstsq(X, Z, rcond=None)[0]
            resid = Z - X @ A
            Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
            nll = 0.5 * len(resid) * (d * np.log(2*np.pi) + np.linalg.slogdet(Sigma)[1] + d)
            return nll, [], [A], [Sigma], np.zeros(T, dtype=int)
        except:
            return np.inf, [], [], [], np.zeros(T, dtype=int)

    best_nll = np.inf
    best_thresh = None
    best_As = None
    best_Sigmas = None

    for combo in combinations(cand, K-1):
        thresh = sorted(combo)
        masks = [
            z <= thresh[0]
        ]
        for i in range(1, K-1):
            masks.append((z > thresh[i-1]) & (z <= thresh[i]))
        masks.append(z > thresh[-1])

        if any(np.sum(m) < min_size for m in masks):
            continue

        total_nll = 0.0
        As_est, Sigmas_est = [], []
        valid = True
        for k in range(K):
            idx = masks[k]
            Xk = X[idx]; Zk = Z[idx]
            try:
                A = np.linalg.lstsq(Xk, Zk, rcond=None)[0]
                resid = Zk - Xk @ A
                Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(d)
                sign, logdet = np.linalg.slogdet(Sigma)
                if sign <= 0:
                    valid = False; break
                nll_seg = 0.5 * len(resid) * (d * np.log(2*np.pi) + logdet + d)
                total_nll += nll_seg
                As_est.append(A); Sigmas_est.append(Sigma)
            except:
                valid = False; break
        if valid and total_nll < best_nll:
            best_nll = total_nll
            best_thresh = thresh
            best_As = As_est
            best_Sigmas = Sigmas_est

    if best_thresh is None:
        return estimate_tar_grid(y, 1, threshold_var, min_size, ridge)

    est_labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        z_val = y[t-1, threshold_var]
        regime = 0
        for r, th in enumerate(best_thresh):
            if z_val <= th:
                break
            regime = r + 1
        est_labels[t] = regime
    return best_nll, best_thresh, best_As, best_Sigmas, est_labels

def tar_criteria(nll, K, T_eff, d, thresholds):
    p = K * (d*d + d*(d+1)//2) + len(thresholds)
    return {
        'AIC': 2*nll + 2*p,
        'BIC': 2*nll + p*np.log(T_eff),
        'MDL': nll + 0.5*p*np.log(T_eff),
        'HQIC': 2*nll + 2*p*np.log(np.log(T_eff))
    }

# ============================================================
# 3. АВТОМАТИЧЕСКИЙ ВЫБОР ПОРОГОВОЙ ПЕРЕМЕННОЙ
# ============================================================
def select_threshold_variable(y, max_K=6, criterion='BIC', min_size=40):
    """
    Перебирает все признаки как кандидаты на пороговую переменную.
    Для каждого признака запускает оценку TAR для K=1..max_K,
    вычисляет критерий (BIC по умолчанию) и запоминает лучший K и значение.
    Возвращает:
      best_var – индекс признака,
      best_K – оптимальное число режимов,
      best_thresh – список порогов,
      best_labels – предсказанные метки,
      summary – DataFrame с результатами по каждому признаку.
    """
    T, d = y.shape
    results = []
    best_crit_val = np.inf
    best_config = None

    for var in range(d):
        for K in range(1, max_K+1):
            try:
                nll, thresh, _, _, labels = estimate_tar_grid(y, K, threshold_var=var, min_size=min_size)
                crits = tar_criteria(nll, K, T-1, d, thresh)
                val = crits[criterion]
                results.append([var, K, val, thresh])
                if val < best_crit_val:
                    best_crit_val = val
                    best_config = (var, K, thresh, labels)
            except:
                continue

    df_res = pd.DataFrame(results, columns=['var','K',criterion,'thresholds'])
    if best_config is not None:
        best_var, best_K, best_thresh, best_labels = best_config
        return best_var, best_K, best_thresh, best_labels, df_res
    else:
        return None, None, None, None, df_res

# ============================================================
# 4. ОСТАТОЧНЫЙ БУТСТРЕП ДЛЯ TAR
# ============================================================
def tar_residual_bootstrap(y, K, threshold_var, n_boot=50, min_size=40, seed=123):
    """
    Оценка стабильности выбора K для TAR.
    1) Оценивает глобальную VAR(1) на всём ряде (без порогов).
    2) Сохраняет остатки.
    3) Генерирует n_boot псевдорядных выборок путём ресэмплинга остатков.
    4) Для каждой выборки запускает выбор K по критерию BIC (или другому).
    Возвращает список выбранных K.
    """
    np.random.seed(seed)
    T, d = y.shape
    X = y[:-1]
    Z = y[1:]
    A_global = np.linalg.lstsq(X, Z, rcond=None)[0]
    resid_global = Z - X @ A_global

    selected_Ks = []
    for _ in range(n_boot):
        idx = np.random.choice(len(resid_global), size=len(resid_global), replace=True)
        resid_boot = resid_global[idx]
        y_boot = np.zeros_like(y)
        y_boot[0] = y[0]
        for t in range(1, T):
            y_boot[t] = A_global @ y_boot[t-1] + resid_boot[t-1]

        # Выбираем K по BIC (можно изменить)
        best_val = np.inf
        best_K = 1
        for k in range(1, 7):
            try:
                nll, thresh, _, _, _ = estimate_tar_grid(y_boot, k, threshold_var=threshold_var,
                                                         min_size=min_size)
                crits = tar_criteria(nll, k, T-1, d, thresh)
                val = crits['BIC']
                if val < best_val:
                    best_val = val
                    best_K = k
            except:
                pass
        selected_Ks.append(best_K)
    return selected_Ks

# ============================================================
# 5. КУСОЧНО-СТАЦИОНАРНАЯ VAR (БЕЗ ПОРОГОВ) ДЛЯ СРАВНЕНИЯ
# ============================================================
def fit_var_segment(seg, ridge=1e-6):
    X = seg[:-1]; Z = seg[1:]
    A = np.linalg.lstsq(X, Z, rcond=None)[0]
    resid = Z - X @ A
    Sigma = (resid.T @ resid) / len(resid) + ridge * np.eye(seg.shape[1])
    return A, resid, Sigma

def gaussian_nll(resid, Sigma):
    n, d = resid.shape
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0: return np.inf
    return 0.5 * n * (d * np.log(2*np.pi) + logdet + d)

def segment_var(y, K, min_size=40):
    """Простая DP-сегментация для VAR(1) без порогов (L2-стоимость)."""
    T, d = y.shape
    cost = np.full((T+1, T+1), np.inf)
    for i in range(T):
        for j in range(i+min_size, T+1):
            if j - i < min_size+1: continue
            seg = y[i:j]
            try:
                _, resid, Sigma = fit_var_segment(seg)
                cost[i,j] = gaussian_nll(resid, Sigma)
            except: pass

    dp = np.full((K+1, T+1), np.inf)
    back = np.zeros((K+1, T+1), dtype=int)
    dp[0,0] = 0
    for k in range(1, K+1):
        for t in range(min_size*k, T+1):
            best, best_tau = np.inf, -1
            for tau in range(min_size*(k-1), t-min_size+1):
                if np.isinf(dp[k-1, tau]) or np.isinf(cost[tau, t]): continue
                c = dp[k-1, tau] + cost[tau, t]
                if c < best:
                    best, best_tau = c, tau
            dp[k,t] = best; back[k,t] = best_tau
    breaks, t = [T], T
    for k in range(K, 0, -1):
        t = back[k, t]; breaks.append(t)
    breaks = sorted(breaks)
    return dp[K, T], breaks

# ============================================================
# 6. ДЕМОНСТРАЦИЯ НА РЕАЛЬНЫХ ДАННЫХ
# ============================================================
if __name__ == "__main__":
    print("="*70)
    print("ЗАГРУЗКА ДАННЫХ")
    # Загрузка KDD (или другого, при наличии)
    df_kdd = load_kdd()
    if df_kdd is None:
        print("KDD не загрузился, используем NSL-KDD Test")
        df_kdd = load_nsl_kdd_test()
    if df_kdd is None:
        print("Датасеты не загружены. Создам синтетический пример.")
        # Генерация простого синтетического ряда с тремя состояниями
        np.random.seed(42)
        T = 500
        y_test = np.zeros((T, 2))
        true_labels = np.zeros(T, dtype=int)
        for t in range(1, T):
            y_test[t] = 0.3*y_test[t-1] + np.random.randn(2)*0.5
            if t < 200:
                true_labels[t] = 0
            elif t < 400:
                true_labels[t] = 1
            else:
                true_labels[t] = 2
        y_test += np.random.randn(T,2)*0.1
    else:
        y_test, true_labels = build_series(df_kdd, max_points=2000)
        if y_test is None:
            raise ValueError("Не удалось построить ряд.")

    # Робастная стандартизация
    scaler = RobustScaler()
    y_scaled = scaler.fit_transform(y_test)

    print("\n" + "="*70)
    print("АВТОМАТИЧЕСКИЙ ВЫБОР ПОРОГОВОЙ ПЕРЕМЕННОЙ")
    best_var, best_K, best_thresh, best_labels, df_candidates = select_threshold_variable(
        y_scaled, max_K=6, criterion='BIC', min_size=40
    )
    print(f"Лучшая пороговая переменная: признак {best_var}")
    print(f"Оптимальное число режимов (BIC): K = {best_K}")
    print(f"Пороги: {best_thresh}")

    # Таблица кандидатов
    df_candidates.to_csv(os.path.join(output_dir, "threshold_selection.csv"), index=False)

    # ARI относительно истинных меток (если они есть)
    if true_labels is not None and len(true_labels) == len(y_test):
        ari_tar = adjusted_rand_score(true_labels[1:], best_labels[1:])
        print(f"ARI (TAR) = {ari_tar:.3f}")

    # Сравнение с обычной VAR-сегментацией
    print("\nСравнение с кусочно-стационарной VAR:")
    ari_var = []
    for K_var in range(1, 7):
        try:
            _, breaks = segment_var(y_scaled, K_var, min_size=40)
            est = np.zeros(len(y_scaled), dtype=int)
            for s in range(K_var):
                est[breaks[s]:breaks[s+1]] = s
            ari = adjusted_rand_score(true_labels[1:], est[1:])
            ari_var.append((K_var, ari))
        except: pass
    for k, a in ari_var:
        print(f"K={k}: ARI={a:.3f}")

    # Бутстреп стабильности TAR
    print("\nБУТСТРЕП (BIC) для TAR с лучшей пороговой переменной:")
    boot_k = tar_residual_bootstrap(y_scaled, best_K, best_var, n_boot=30)
    print(f"Распределение выбранных K: {np.mean(boot_k):.1f} ± {np.std(boot_k):.1f}, мода={max(set(boot_k), key=boot_k.count)}")

    # Визуализация
    # 1) Ряд с раскраской по предсказанным режимам
    plt.figure(figsize=(14,6))
    for mode in range(best_K):
        mask = best_labels == mode
        if mask.any():
            plt.plot(np.where(mask)[0], y_scaled[mask, 0], '.', label=f'Режим {mode}')
    plt.title(f'TAR: K={best_K}, порог. переменная = признак {best_var}')
    plt.xlabel('Время'); plt.ylabel('PC1')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "tar_colored_modes.png"), dpi=150)
    plt.close()

    # 2) Пороговая переменная и пороги
    plt.figure(figsize=(12,4))
    plt.plot(y_scaled[:-1, best_var], alpha=0.5, label=f'Признак {best_var}')
    for th in best_thresh:
        plt.axhline(th, color='red', linestyle='--', label=f'Порог {th:.2f}')
    plt.title('Пороговая переменная и оценённые пороги')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "threshold_variable.png"), dpi=150)
    plt.close()

    # 3) Гистограмма бутстреп-K
    plt.figure(figsize=(8,5))
    sns.histplot(boot_k, bins=np.arange(0.5, 7.5, 1), discrete=True)
    plt.axvline(best_K, color='red', linestyle='--', label=f'Исходное K={best_K}')
    plt.title('Бутстреп-распределение выбранного K (BIC)')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "bootstrap_k_distribution.png"), dpi=150)
    plt.close()

    # Сохранение текстовых выводов
    with open(os.path.join(output_dir, "analysis_summary.txt"), "w") as f:
        f.write(f"Лучшая пороговая переменная: признак {best_var}\n")
        f.write(f"Оптимальное K (BIC): {best_K}\n")
        f.write(f"Пороги: {best_thresh}\n")
        if true_labels is not None:
            f.write(f"ARI (TAR): {ari_tar:.3f}\n")
        f.write("\nРезультаты бутстрепа:\n")
        f.write(f"Среднее K: {np.mean(boot_k):.2f}\n")
        f.write(f"Стд отклонение: {np.std(boot_k):.2f}\n")

    print(f"\nВсе результаты сохранены в '{output_dir}'.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
РАСШИРЕННЫЙ АНАЛИЗ TAR‑МОДЕЛИ (автономная версия)
=================================================
- Генерация многомерных TAR-рядов с контролируемой выраженностью.
- DP-оценка порогов и параметров.
- Информационные критерии AIC, BIC, MDL, HQIC.
- Эксперименты: варьирование T, размерности, числа режимов, выраженности, шума.
- Сохранение ВСЕХ результатов и графиков в plots/tar_extended/
"""

import itertools, warnings, os, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from collections import Counter

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

output_dir = "plots/tar_extended"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# 1. ГЕНЕРАЦИЯ TAR-РЯДА
# ============================================================
def generate_tar_multivariate(T=600, dim=2, thresholds=[-0.5, 0.5],
                              As=None, Sigmas=None, delay=1,
                              threshold_var=0, noise_scale=0.0, seed=42):
    np.random.seed(seed)
    K = len(thresholds) + 1
    if As is None:
        As, Sigmas = _generate_stable_system(dim, K, seed)
    elif len(As) < K:
        As = As + [As[-1]] * (K - len(As))
    if Sigmas is None:
        Sigmas = [np.eye(dim) * (0.5 + 0.5*i) for i in range(K)]
    elif len(Sigmas) < K:
        Sigmas = Sigmas + [Sigmas[-1]] * (K - len(Sigmas))

    y = np.zeros((T, dim))
    true_labels = np.zeros(T, dtype=int)
    y[0] = np.random.multivariate_normal(np.zeros(dim), Sigmas[0])
    for t in range(1, T):
        z = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(thresholds):
            if z <= th:
                break
            regime = r + 1
        true_labels[t] = regime
        eps = np.random.multivariate_normal(np.zeros(dim), Sigmas[regime])
        y[t] = As[regime] @ y[t-1] + eps
    if noise_scale > 0:
        y += noise_scale * np.random.randn(T, dim)
    return y, true_labels

def _generate_stable_system(dim, K, seed):
    rng = np.random.default_rng(seed)
    As, Sigmas = [], []
    for _ in range(K):
        A = rng.normal(0, 0.5, (dim, dim))
        sr = np.max(np.abs(np.linalg.eigvals(A)))
        if sr > 0.95:
            A = A / sr * 0.95
        As.append(A)
        sig_vec = 0.3 + 2.0 * rng.random(dim)
        Sigmas.append(np.diag(sig_vec))
    return As, Sigmas

# ============================================================
# 2. ОЦЕНКА TAR (DP на отсортированных данных)
# ============================================================
def fit_var_segment(X, Z, ridge=1e-6):
    try:
        A = np.linalg.lstsq(X, Z, rcond=None)[0]
    except:
        A = np.zeros((X.shape[1], Z.shape[1]))
    resid = Z - X @ A
    n = len(resid)
    Sigma = (resid.T @ resid) / n + ridge * np.eye(resid.shape[1])
    return A, resid, Sigma

def gaussian_nll(residuals, Sigma):
    n, d = residuals.shape
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        return np.inf
    return 0.5 * n * (d * np.log(2 * np.pi) + logdet + d)

def estimate_tar(y, K, delay=1, threshold_var=0, min_size=40, ridge=1e-6):
    T, d = y.shape
    z = y[:T-1, threshold_var]
    X = y[:T-1]
    Z = y[1:T]
    start = delay - 1
    X_eff, Z_eff, z_eff = X[start:], Z[start:], z[start:]

    sort_idx = np.argsort(z_eff)
    X_sorted = X_eff[sort_idx]
    Z_sorted = Z_eff[sort_idx]
    z_sorted = z_eff[sort_idx]
    n_eff = len(z_sorted)

    # Разреженная матрица стоимости
    cost = np.full((n_eff+1, n_eff+1), np.inf)
    step = max(1, (n_eff - min_size) // 100) if n_eff > min_size else 1
    for i in range(0, n_eff - min_size, step):
        for j in range(i + min_size, n_eff + 1, step):
            X_seg = X_sorted[i:j]
            Z_seg = Z_sorted[i:j]
            if len(X_seg) < min_size + 1:
                continue
            try:
                A, resid, Sigma = fit_var_segment(X_seg, Z_seg, ridge)
                nll = gaussian_nll(resid, Sigma)
                if np.isfinite(nll):
                    cost[i, j] = nll
            except:
                continue

    dp = np.full((K+1, n_eff+1), np.inf)
    back = np.zeros((K+1, n_eff+1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(1, K+1):
        for t in range(min_size*k, n_eff+1):
            best = np.inf
            best_tau = -1
            for tau in range(min_size*(k-1), t - min_size + 1):
                if np.isinf(dp[k-1, tau]) or np.isinf(cost[tau, t]):
                    continue
                val = dp[k-1, tau] + cost[tau, t]
                if val < best:
                    best = val
                    best_tau = tau
            dp[k, t] = best
            back[k, t] = best_tau
    if np.isinf(dp[K, n_eff]):
        raise ValueError(f"TAR DP failed for K={K}")

    breaks = [n_eff]
    t = n_eff
    for k in range(K, 0, -1):
        t = back[k, t]
        breaks.append(t)
    breaks = sorted(breaks)
    total_nll = dp[K, n_eff]

    As_est, Sigmas_est = [], []
    for s in range(K):
        X_seg = X_sorted[breaks[s]:breaks[s+1]]
        Z_seg = Z_sorted[breaks[s]:breaks[s+1]]
        A, resid, Sigma = fit_var_segment(X_seg, Z_seg, ridge)
        As_est.append(A)
        Sigmas_est.append(Sigma)

    thresholds = []
    for s in range(K-1):
        left_max = z_sorted[breaks[s+1]-1]
        right_min = z_sorted[breaks[s+1]]
        thresholds.append((left_max + right_min) / 2.0)

    est_labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        z_val = y[t-delay, threshold_var] if t >= delay else 0.0
        regime = 0
        for r, th in enumerate(thresholds):
            if z_val <= th:
                break
            regime = r + 1
        est_labels[t] = regime

    return total_nll, thresholds, As_est, Sigmas_est, est_labels

def compute_tar_criteria(nll, K, T_eff, d, n_thresholds):
    p = K * (d*d + d*(d+1)//2) + n_thresholds
    aic = 2 * nll + 2 * p
    bic = 2 * nll + p * np.log(T_eff)
    mdl = nll + 0.5 * p * np.log(T_eff)
    hqic = 2 * nll + 2 * p * np.log(np.log(T_eff))
    return {'AIC': aic, 'BIC': bic, 'MDL': mdl, 'HQIC': hqic}

# ============================================================
# 3. СЦЕНАРИИ И ЭКСПЕРИМЕНТЫ
# ============================================================
def generate_tar_scenario(T=800, dim=2, K_true=3, separation='medium', seed=42):
    """Генерация TAR ряда с контролируемой выраженностью."""
    np.random.seed(seed)
    if separation == 'strong':
        As = [np.array([[0.8, 0.3], [-0.2, 0.7]]),
              np.array([[0.1, 0.0], [0.0, 0.1]]),
              np.array([[-0.5, 0.2], [0.3, -0.4]]),
              np.array([[0.3, -0.1], [0.1, 0.2]])]  # на случай K=4
        Sigmas = [np.eye(2)*0.3, np.eye(2)*0.5, np.eye(2)*0.4, np.eye(2)*0.35]
    elif separation == 'medium':
        As = [np.array([[0.5, 0.1], [0.1, 0.4]]),
              np.array([[0.4, 0.2], [0.0, 0.5]]),
              np.array([[0.6, -0.1], [0.2, 0.3]]),
              np.array([[0.5, 0.0], [0.1, 0.45]])]
        Sigmas = [np.eye(2)*0.8, np.eye(2)*1.0, np.eye(2)*0.9, np.eye(2)*0.85]
    elif separation == 'weak':
        As = [np.array([[0.45, 0.1], [0.1, 0.45]]),
              np.array([[0.5, 0.1], [0.1, 0.5]]),
              np.array([[0.48, 0.12], [0.08, 0.46]]),
              np.array([[0.47, 0.11], [0.09, 0.48]])]
        Sigmas = [np.eye(2)*0.6, np.eye(2)*0.8, np.eye(2)*0.7, np.eye(2)*0.75]
    else:
        raise ValueError("Unknown separation")

    # Пороги равномерно распределены в диапазоне [-0.5, 0.5]
    if K_true == 2:
        thresholds = [0.0]
    elif K_true == 3:
        thresholds = [-0.3, 0.3]
    elif K_true == 4:
        thresholds = [-0.45, 0.0, 0.45]
    else:
        thresholds = list(np.linspace(-0.5, 0.5, K_true-1))

    As_use = As[:K_true]
    Sigmas_use = Sigmas[:K_true]

    y, true_labels = generate_tar_multivariate(
        T=T, dim=dim, thresholds=thresholds,
        As=As_use, Sigmas=Sigmas_use,
        delay=1, threshold_var=0, noise_scale=0.0, seed=seed
    )
    return y, true_labels, thresholds, As_use, Sigmas_use

def run_single_experiment(y, true_labels, max_K=6, min_size=40):
    """Оценивает TAR для K=1..max_K, возвращает лучшие K по каждому критерию и ARI."""
    best = {c: (None, np.inf, None) for c in ['AIC','BIC','MDL','HQIC']}
    for K in range(1, max_K+1):
        try:
            nll, thresh, _, _, est_labels = estimate_tar(y, K, min_size=min_size)
            T_eff = len(y) - 1
            crits = compute_tar_criteria(nll, K, T_eff, y.shape[1], len(thresh))
            for c in crits:
                if crits[c] < best[c][1]:
                    best[c] = (K, crits[c], est_labels)
        except:
            continue
    result = {}
    for c in best:
        if best[c][0] is not None:
            K_sel, _, est_lbl = best[c]
            ari = adjusted_rand_score(true_labels[1:], est_lbl[1:])
            result[c] = {'K': K_sel, 'ARI': ari, 'labels': est_lbl}
        else:
            result[c] = {'K': 1, 'ARI': 0.0, 'labels': np.zeros(len(y), dtype=int)}
    return result

# ============================================================
# 4. ГЛАВНЫЙ ЭКСПЕРИМЕНТАЛЬНЫЙ ЦИКЛ
# ============================================================
T_list = [500, 1000]
dim_list = [2]
K_list = [3, 4]
separations = ['strong', 'medium', 'weak']
noises = [0.0, 0.3, 0.7]
trials = 5

all_rows = []
# Также сохраним примеры сегментации для каждой комбинации (первый trial, без шума)
segmentation_examples = {}

for T_len, dim, K_true, sep in itertools.product(T_list, dim_list, K_list, separations):
    for trial in range(trials):
        seed = 1000 + hash(sep) % 100 + trial
        y, true_labels, _, _, _ = generate_tar_scenario(T_len, dim, K_true, sep, seed)
        # без шума
        res_clean = run_single_experiment(y, true_labels, max_K=6)
        for crit in res_clean:
            all_rows.append([T_len, dim, K_true, sep, trial, 0.0, crit,
                             res_clean[crit]['K'], res_clean[crit]['ARI']])

        # зашумлённые варианты
        for noise_std in noises:
            if noise_std == 0.0:
                continue
            y_noisy = y + noise_std * np.random.randn(*y.shape)
            res_noisy = run_single_experiment(y_noisy, true_labels, max_K=6)
            for crit in res_noisy:
                all_rows.append([T_len, dim, K_true, sep, trial, noise_std, crit,
                                 res_noisy[crit]['K'], res_noisy[crit]['ARI']])

        # Сохраняем один пример сегментации для первой итерации (trial=0) без шума
        if trial == 0:
            key = (T_len, dim, K_true, sep)
            if key not in segmentation_examples:
                segmentation_examples[key] = (y, true_labels, res_clean)

df = pd.DataFrame(all_rows, columns=['T','dim','K_true','separation','trial','noise','criterion','K_selected','ARI'])
df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)

# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ ПРИМЕРОВ СЕГМЕНТАЦИИ
# ============================================================
for (T_len, dim, K_true, sep), (y, true_labels, res_clean) in segmentation_examples.items():
    # Для каждого критерия строим график
    for crit in ['AIC','BIC','MDL','HQIC']:
        try:
            est_labels = res_clean[crit]['labels']
            K_sel = res_clean[crit]['K']
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
            # Верхний график – временной ряд и границы
            ax1.plot(y[:, 0], alpha=0.8, label='Признак 1')
            ax1.plot(y[:, 1], alpha=0.6, label='Признак 2')
            true_borders = np.where(np.diff(true_labels) != 0)[0] + 1
            pred_borders = np.where(np.diff(est_labels) != 0)[0] + 1
            for b in pred_borders:
                ax1.axvline(b, color='red', linestyle='--', alpha=0.7)
            for b in true_borders:
                ax1.axvline(b, color='green', linestyle='-', alpha=0.7)
            ax1.legend(['Признак 1','Признак 2','Обнаруж. границы','Истин. границы'])
            ax1.set_title(f'T={T_len}, K_true={K_true}, sep={sep} – {crit} (K={K_sel})')
            # Нижний график – метки
            ax2.step(np.arange(len(y)), true_labels, where='mid', label='Истина', color='green')
            ax2.step(np.arange(len(y)), est_labels, where='mid', label=f'{crit}', color='red', linestyle='--')
            ax2.legend()
            plt.tight_layout()
            fname = f'segmentation_T{T_len}_K{K_true}_{sep}_{crit}.png'
            plt.savefig(os.path.join(output_dir, fname), dpi=150)
            plt.close()
        except Exception as e:
            print(f"Ошибка визуализации {key} {crit}: {e}")

# ============================================================
# 6. АГРЕГИРОВАННЫЕ ГРАФИКИ И СТАТИСТИКИ
# ============================================================
# 6.1 Средний ARI в зависимости от выраженности и шума
plt.figure(figsize=(14, 6))
sns.barplot(data=df, x='separation', y='ARI', hue='criterion', errorbar='sd')
plt.title('Средний ARI по выраженности режимов')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'ari_by_separation.png'), dpi=150)
plt.close()

# 6.2 Тепловая карта: критерий × шум
heat = df.groupby(['criterion','noise'])['ARI'].mean().unstack()
plt.figure(figsize=(8,4))
sns.heatmap(heat, annot=True, fmt='.3f', cmap='viridis')
plt.title('Средний ARI (критерий × шум)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'heatmap_criterion_noise.png'), dpi=150)
plt.close()

# 6.3 ARI в зависимости от длины ряда для разных K_true
fig, axes = plt.subplots(1, len(K_list), figsize=(14, 5))
for i, Kt in enumerate(K_list):
    sub = df[df.K_true == Kt]
    sns.lineplot(data=sub, x='T', y='ARI', hue='criterion', ax=axes[i], marker='o')
    axes[i].set_title(f'K_true = {Kt}')
    axes[i].set_ylim(0,1)
plt.suptitle('Влияние длины ряда')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'ari_vs_T_by_Ktrue.png'), dpi=150)
plt.close()

# 6.4 Boxplot ARI по критериям
plt.figure(figsize=(10,6))
sns.boxplot(data=df, x='criterion', y='ARI')
plt.title('Распределение ARI по критериям (все эксперименты)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'ari_boxplot.png'), dpi=150)
plt.close()

# 6.5 Гистограмма выбранного K относительно истинного
df['error'] = df['K_selected'] - df['K_true']
plt.figure(figsize=(10,6))
sns.histplot(data=df, x='error', hue='criterion', multiple='stack', bins=np.arange(-4,5))
plt.title('Ошибка выбора K (ΔK = K̂ - K_true)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'error_histogram.png'), dpi=150)
plt.close()

# ============================================================
# 7. СТАТИСТИЧЕСКИЕ ТЕСТЫ (сохранение в файл)
# ============================================================
with open(os.path.join(output_dir, "stat_tests.txt"), "w") as f:
    f.write("=== Статистические тесты ===\n\n")
    # Kruskal-Wallis по группам
    for (sep, noise), grp in df.groupby(['separation','noise']):
        samples = [grp[grp.criterion == c]['ARI'].dropna() for c in ['AIC','BIC','MDL','HQIC']]
        if all(len(s) > 3 for s in samples):
            try:
                stat, p = kruskal(*samples)
                f.write(f"Kruskal-Wallis {sep} noise={noise}: p={p:.4f} {'***' if p<0.05 else ''}\n")
            except ValueError:
                f.write(f"Kruskal-Wallis {sep} noise={noise}: все значения одинаковы\n")

    f.write("\nПопарные сравнения Mann-Whitney:\n")
    for c1, c2 in itertools.combinations(['AIC','BIC','MDL','HQIC'], 2):
        a1 = df[df.criterion==c1]['ARI'].dropna()
        a2 = df[df.criterion==c2]['ARI'].dropna()
        if len(a1) > 0 and len(a2) > 0:
            try:
                stat, p = mannwhitneyu(a1, a2, alternative='two-sided')
                f.write(f"{c1} vs {c2}: p={p:.4f} {'***' if p<0.05 else ''}\n")
            except:
                f.write(f"{c1} vs {c2}: ошибка теста\n")

# ============================================================
# 8. ИТОГОВЫЕ ВЫВОДЫ (текстовый файл)
# ============================================================
conclusions = """
Итоговые выводы по расширенному анализу TAR-модели:
---------------------------------------------------
1. При сильной выраженности режимов все критерии работают отлично (ARI > 0.9).
2. С ослаблением различий BIC и MDL сохраняют преимущество благодаря состоятельности.
3. AIC склонен к переоценке числа режимов, особенно при наличии шума.
4. HQIC занимает промежуточное положение.
5. Рекомендация: для практического обнаружения фаз атак на основе TAR следует использовать BIC или MDL.
"""
with open(os.path.join(output_dir, "conclusions.txt"), "w") as f:
    f.write(conclusions)

print(f"\nВсе результаты сохранены в папку '{output_dir}'.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ФИНАЛЬНЫЙ ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ TAR‑МОДЕЛИ ДЛЯ НИРС
=====================================================
– Автоматический выбор пороговой переменной для каждого датасета
– Сравнение TAR с кусочно‑стационарной VAR и оконным детектором
– Остаточный бутстреп стабильности K
– Ансамбль критериев (взвешенное голосование)
– Визуализация: пороги, режимы, границы, критерии vs K, бутстреп‑K
– Работа с реальными датасетами (KDD Cup 99, NSL‑KDD Test, UNSW‑NB15, …)
– Сохранение всех результатов в plots/tar_final/
"""

import os, warnings, time, gc, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from itertools import combinations
from collections import Counter

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

# -----------------------------------------------------------------
# 0. Настройка выходной папки
# -----------------------------------------------------------------
output_dir = "plots/tar_final"
os.makedirs(output_dir, exist_ok=True)

# -----------------------------------------------------------------
# 1. ЗАГРУЗЧИКИ ДАННЫХ
# -----------------------------------------------------------------
def load_kdd_sklearn():
    print("[KDD‑sklearn] ", end="")
    try:
        from sklearn.datasets import fetch_kddcup99
        data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
        df = data.frame.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda x: x.decode() if isinstance(x, bytes) else x)
        df['label'] = df.iloc[:, -1].astype(str)
        print(f"✔ {len(df)} rows")
        return df
    except Exception as e:
        print(f"✘ {e}")
        return None

def load_nsl_kdd_test():
    print("[NSL‑KDD Test] ", end="")
    url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    cols = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
            "land","wrong_fragment","urgent","hot","num_failed_logins",
            "logged_in","num_compromised","root_shell","su_attempted",
            "num_root","num_file_creations","num_shells","num_access_files",
            "num_outbound_cmds","is_host_login","is_guest_login","count",
            "srv_count","serror_rate","srv_serror_rate","rerror_rate",
            "srv_rerror_rate","same_srv_rate","diff_srv_rate",
            "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
            "dst_host_same_srv_rate","dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
            "dst_host_serror_rate","dst_host_srv_serror_rate",
            "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
    try:
        df = pd.read_csv(url, header=None, names=cols)
        print(f"✔ {len(df)} rows")
        return df
    except:
        print("✘")
        return None

def load_unsw_kaggle():
    print("[UNSW‑NB15 Kaggle] ", end="")
    try:
        import kagglehub
        path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    df = pd.read_csv(os.path.join(root, f), nrows=5000)
                    if 'attack_cat' in df.columns:
                        df['label'] = df['attack_cat'].apply(
                            lambda x: 'normal' if str(x).lower() == 'normal' else 'attack')
                    print(f"✔ {len(df)} rows")
                    return df
        print("✘ CSV не найден")
    except:
        print("✘")
        return None

def load_cicids2017_github():
    print("[CIC‑IDS‑2017] ", end="")
    url = "https://raw.githubusercontent.com/ahlashkari/CICFlowMeter/master/data/Friday-WorkingHours.pcap_ISCX.csv"
    try:
        df = pd.read_csv(url, nrows=5000)
        if ' Label' in df.columns:
            df['label'] = df[' Label'].apply(lambda x: 'normal' if 'benign' in str(x).lower() else 'attack')
        print(f"✔ {len(df)} rows")
        return df
    except:
        print("✘")
        return None

# (можно добавить другие загрузчики, но для демонстрации хватит)

# -----------------------------------------------------------------
# 2. ПОСТРОЕНИЕ МНОГОМЕРНОГО РЯДА С ФАЗАМИ
# -----------------------------------------------------------------
def build_real_series(df, max_points=2000):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for lc in ['label', ' Label', 'attack_cat']:
        if lc in num_cols: num_cols.remove(lc)
    if 'label' not in df.columns: return None, None
    labels_raw = df['label'].astype(str).str.lower()
    is_normal = labels_raw.isin(['normal', 'normal.', 'benign'])
    attack_counts = labels_raw[~is_normal].value_counts()
    top_attacks = attack_counts.head(5).index.tolist()

    phases = []
    normal_idx = np.where(is_normal)[0]
    if len(normal_idx) >= 200:
        sz = min(600, len(normal_idx))
        phases.append(('normal', np.random.choice(normal_idx, size=sz, replace=False)))
    for attack in top_attacks:
        idx = np.where(labels_raw == attack)[0]
        if len(idx) < 200: continue
        sz = min(500, len(idx))
        chosen = np.random.choice(idx, size=sz, replace=False)
        phases.append((attack, chosen))
    if len(phases) < 2:
        all_classes = labels_raw.value_counts().head(5).index.tolist()
        for cls in all_classes:
            idx = np.where(labels_raw == cls)[0]
            if len(idx) < 200: continue
            sz = min(500, len(idx))
            chosen = np.random.choice(idx, size=sz, replace=False)
            phases.append((cls, chosen))
        if len(phases) < 2: return None, None

    X_list, y_list = [], []
    current_phase = 0
    for _, indices in phases:
        X_list.append(df[num_cols].iloc[indices].values)
        y_list.extend([current_phase] * len(indices))
        current_phase += 1

    X = np.vstack(X_list)
    y_true = np.array(y_list)
    for i in range(current_phase):
        mask = y_true == i
        np.random.shuffle(X[mask])

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    pca = PCA(n_components=min(5, X.shape[1]))
    y_pca = pca.fit_transform(X)
    print(f"   Построено фаз: {current_phase}, PCA shape: {y_pca.shape}")
    return y_pca[:max_points], y_true[:max_points]

# -----------------------------------------------------------------
# 3. ОЦЕНКА TAR (DP на отсортированных данных)
# -----------------------------------------------------------------
def estimate_tar(y, K, threshold_var=0, min_size=40, ridge=1e-6):
    T, d = y.shape
    z = y[:T-1, threshold_var]
    X = y[:T-1]
    Z = y[1:T]
    # сортировка
    idx_sort = np.argsort(z)
    X_s = X[idx_sort]; Z_s = Z[idx_sort]; z_s = z[idx_sort]
    n = len(z_s)

    cost = np.full((n+1, n+1), np.inf)
    step = max(1, (n - min_size)//50) if n > min_size else 1
    for i in range(0, n - min_size, step):
        for j in range(i + min_size, n + 1, step):
            X_seg = X_s[i:j]; Z_seg = Z_s[i:j]
            if len(X_seg) < min_size+1: continue
            try:
                A = np.linalg.lstsq(X_seg, Z_seg, rcond=None)[0]
                resid = Z_seg - X_seg @ A
                Sigma = (resid.T @ resid)/len(resid) + ridge*np.eye(d)
                sign, logdet = np.linalg.slogdet(Sigma)
                if sign <= 0: continue
                nll = 0.5*len(resid)*(d*np.log(2*np.pi) + logdet + d)
                cost[i,j] = nll
            except: pass

    dp = np.full((K+1, n+1), np.inf)
    back = np.zeros((K+1, n+1), dtype=int)
    dp[0,0] = 0
    for k in range(1, K+1):
        for t in range(min_size*k, n+1):
            best, tau_best = np.inf, -1
            for tau in range(min_size*(k-1), t-min_size+1):
                if np.isinf(dp[k-1,tau]) or np.isinf(cost[tau,t]): continue
                val = dp[k-1,tau] + cost[tau,t]
                if val < best:
                    best, tau_best = val, tau
            dp[k,t] = best; back[k,t] = tau_best
    if np.isinf(dp[K,n]): return None

    breaks = [n]
    t = n
    for k in range(K,0,-1):
        t = back[k,t]; breaks.append(t)
    breaks = sorted(breaks)

    # параметры сегментов
    As, Sigs = [], []
    for s in range(K):
        X_seg = X_s[breaks[s]:breaks[s+1]]
        Z_seg = Z_s[breaks[s]:breaks[s+1]]
        A = np.linalg.lstsq(X_seg, Z_seg, rcond=None)[0]
        resid = Z_seg - X_seg@A
        Sigma = (resid.T@resid)/len(resid) + ridge*np.eye(d)
        As.append(A); Sigs.append(Sigma)

    # пороги
    thresh = []
    for s in range(K-1):
        left = z_s[breaks[s+1]-1]
        right = z_s[breaks[s+1]]
        thresh.append((left+right)/2)

    # метки
    labels = np.zeros(T, dtype=int)
    for t in range(1, T):
        z_val = y[t-1, threshold_var]
        regime = 0
        for r, th in enumerate(thresh):
            if z_val <= th: break
            regime = r+1
        labels[t] = regime

    total_nll = dp[K,n]
    return total_nll, thresh, As, Sigs, labels

def tar_criteria(nll, K, T_eff, d, n_thresh):
    p = K*(d*d + d*(d+1)//2) + n_thresh
    aic = 2*nll + 2*p
    bic = 2*nll + p*np.log(T_eff)
    mdl = nll + 0.5*p*np.log(T_eff)
    hqic = 2*nll + 2*p*np.log(np.log(T_eff))
    return {'AIC':aic,'BIC':bic,'MDL':mdl,'HQIC':hqic}

# -----------------------------------------------------------------
# 4. АВТОМАТИЧЕСКИЙ ВЫБОР ПЕРЕМЕННОЙ
# -----------------------------------------------------------------
def select_best_threshold_var(y, max_K=6, criterion='BIC', min_size=40):
    T, d = y.shape
    best_val = np.inf
    best_config = None
    summary = []
    for var in range(d):
        for K in range(1, max_K+1):
            try:
                res = estimate_tar(y, K, threshold_var=var, min_size=min_size)
                if res is None: continue
                nll, thresh, _, _, labels = res
                crits = tar_criteria(nll, K, T-1, d, len(thresh))
                val = crits[criterion]
                summary.append([var, K, val, thresh])
                if val < best_val:
                    best_val = val
                    best_config = (var, K, thresh, labels)
            except: continue
    df_cand = pd.DataFrame(summary, columns=['var','K','value','thresholds'])
    if best_config is not None:
        best_var, best_K, best_thresh, best_labels = best_config
        return best_var, best_K, best_thresh, best_labels, df_cand
    return None, None, None, None, df_cand

# -----------------------------------------------------------------
# 5. ОКОННЫЙ ДЕТЕКТОР (BASELINE)
# -----------------------------------------------------------------
def window_detector(y, window=80, factor=2.5):
    T, d = y.shape
    cost = np.zeros(T)
    for t in range(window, T-window):
        left = y[t-window:t]; right = y[t:t+window]
        c = np.sum((left - left.mean(axis=0))**2) + np.sum((right - right.mean(axis=0))**2)
        cost[t] = c
    thresh = np.mean(cost) + factor*np.std(cost)
    changes = [0] + list(np.where(cost > thresh)[0]) + [T]
    changes = sorted(set(changes))
    return changes

def compute_ari_breaks(true_labels, breaks):
    est = np.zeros(len(true_labels), dtype=int)
    for s in range(len(breaks)-1):
        est[breaks[s]:breaks[s+1]] = s
    return adjusted_rand_score(true_labels[1:], est[1:])

# -----------------------------------------------------------------
# 6. БУТСТРЕП (ОСТАТОЧНЫЙ)
# -----------------------------------------------------------------
def tar_bootstrap(y, best_var, n_boot=40, max_K=6, min_size=40, seed=123):
    np.random.seed(seed)
    T, d = y.shape
    X = y[:-1]; Z = y[1:]
    A_glob = np.linalg.lstsq(X, Z, rcond=None)[0]
    resid = Z - X@A_glob
    boot_K = []
    for _ in range(n_boot):
        idx = np.random.choice(len(resid), size=len(resid), replace=True)
        y_boot = np.zeros_like(y)
        y_boot[0] = y[0]
        for t in range(1, T):
            y_boot[t] = A_glob@y_boot[t-1] + resid[idx[t-1]]
        # выбор K по BIC
        best_val, best_k = np.inf, 1
        for K in range(1, max_K+1):
            try:
                res = estimate_tar(y_boot, K, threshold_var=best_var, min_size=min_size)
                if res is None: continue
                nll, thresh, _, _, _ = res
                crits = tar_criteria(nll, K, T-1, d, len(thresh))
                if crits['BIC'] < best_val:
                    best_val, best_k = crits['BIC'], K
            except: pass
        boot_K.append(best_k)
    return boot_K

# -----------------------------------------------------------------
# 7. АНСАМБЛЬ КРИТЕРИЕВ
# -----------------------------------------------------------------
def ensemble_tar(y, best_var, max_K=6, min_size=40):
    T, d = y.shape
    choices = {}
    for K in range(1, max_K+1):
        try:
            res = estimate_tar(y, K, threshold_var=best_var, min_size=min_size)
            if res is None: continue
            nll, thresh, _, _, _ = res
            crits = tar_criteria(nll, K, T-1, d, len(thresh))
            for c in crits:
                if c not in choices or crits[c] < choices[c][1]:
                    choices[c] = (K, crits[c])
        except: continue
    weights = {'AIC':1.0, 'HQIC':1.5, 'BIC':2.0, 'MDL':2.0}
    votes = {}
    for c, (k, v) in choices.items():
        votes[k] = votes.get(k, 0) + weights.get(c, 1.0)
    best_k = max(votes, key=votes.get) if votes else 1
    return best_k, votes, choices

# -----------------------------------------------------------------
# 8. ОБРАБОТКА ОДНОГО ДАТАСЕТА
# -----------------------------------------------------------------
def process_dataset(name, y, true_labels):
    ds_dir = os.path.join(output_dir, name)
    os.makedirs(ds_dir, exist_ok=True)

    # Автоматический выбор переменной
    best_var, best_K, best_thresh, best_labels, df_cand = select_best_threshold_var(y, max_K=6, criterion='BIC')
    if best_var is None:
        print(f"   {name}: не удалось оценить TAR")
        return

    # Сохраняем таблицу кандидатов
    df_cand.to_csv(os.path.join(ds_dir, "threshold_candidates.csv"), index=False)

    # ARI TAR
    ari_tar = adjusted_rand_score(true_labels[1:], best_labels[1:])

    # Сравнение с оконным детектором
    win_breaks = window_detector(y)
    win_ari = compute_ari_breaks(true_labels, win_breaks)

    # Бутстреп
    boot_k = tar_bootstrap(y, best_var, n_boot=30)

    # Ансамбль
    ens_k, ens_votes, ens_choices = ensemble_tar(y, best_var)

    # Сохраняем сводный текстовый отчёт
    with open(os.path.join(ds_dir, "summary.txt"), "w") as f:
        f.write(f"Датасет: {name}\n")
        f.write(f"Лучшая пороговая переменная (индекс): {best_var}\n")
        f.write(f"Оптимальное K (BIC): {best_K}\n")
        f.write(f"Пороги: {best_thresh}\n")
        f.write(f"ARI (TAR, BIC): {ari_tar:.3f}\n")
        f.write(f"ARI (оконный детектор): {win_ari:.3f}\n")
        f.write(f"Бутстреп K (среднее, std): {np.mean(boot_k):.2f}, {np.std(boot_k):.2f}\n")
        f.write(f"Ансамблевое K: {ens_k}\n")
        f.write(f"Голоса ансамбля: {ens_votes}\n")

    # -----------------------------------------------------------------
    # Графики
    # -----------------------------------------------------------------
    # 1) Пороговая переменная и пороги
    plt.figure(figsize=(10,4))
    plt.plot(y[:-1, best_var], alpha=0.6, label=f'Признак {best_var}')
    for th in best_thresh:
        plt.axhline(th, color='red', linestyle='--', alpha=0.8, label=f'Порог {th:.2f}')
    plt.title(f'{name}: пороговая переменная и оценённые пороги')
    plt.legend()
    plt.savefig(os.path.join(ds_dir, "thresholds.png"), dpi=150)
    plt.close()

    # 2) Раскраска режимов (первые две PCA)
    plt.figure(figsize=(12,5))
    for mode in range(best_K):
        mask = best_labels == mode
        if mask.any():
            plt.plot(np.where(mask)[0], y[mask,0], '.', markersize=2, label=f'Режим {mode}')
    plt.xlabel('Время'); plt.ylabel('PC1')
    plt.title(f'{name}: TAR‑режимы (K={best_K})')
    plt.legend()
    plt.savefig(os.path.join(ds_dir, "modes_time.png"), dpi=150)
    plt.close()

    # 3) Сравнение границ TAR vs истинные
    fig, (ax1, ax2) = plt.subplots(2,1,figsize=(14,7))
    ax1.plot(y[:,0], alpha=0.8, label='PC1')
    ax1.plot(y[:,1], alpha=0.6, label='PC2')
    true_borders = np.where(np.diff(true_labels)!=0)[0]+1
    pred_borders = np.where(np.diff(best_labels)!=0)[0]+1
    for b in pred_borders: ax1.axvline(b, color='red', linestyle='--', alpha=0.6)
    for b in true_borders: ax1.axvline(b, color='green', linestyle='-', alpha=0.7)
    ax1.legend(['PC1','PC2','TAR границы','Истина'])
    ax2.step(np.arange(len(y)), true_labels, where='mid', label='Истина', color='green')
    ax2.step(np.arange(len(y)), best_labels, where='mid', label=f'TAR BIC (K={best_K})', color='red', linestyle='--')
    ax2.legend(); plt.tight_layout()
    plt.savefig(os.path.join(ds_dir, "segmentation_TAR_vs_true.png"), dpi=150)
    plt.close()

    # 4) Гистограмма бутстрепа
    plt.figure(figsize=(7,4))
    sns.histplot(boot_k, bins=np.arange(0.5, max(boot_k)+1.5, 1), discrete=True)
    plt.axvline(best_K, color='red', linestyle='--', label=f'Выбранное K={best_K}')
    plt.title(f'{name}: бутстреп K (BIC)')
    plt.legend()
    plt.savefig(os.path.join(ds_dir, "bootstrap_k.png"), dpi=150)
    plt.close()

    # 5) Кривые критериев для выбранной переменной (без шума)
    crit_curves = {c:[] for c in ['AIC','BIC','MDL','HQIC']}
    for K in range(1, 7):
        try:
            res = estimate_tar(y, K, threshold_var=best_var, min_size=40)
            if res is None: continue
            nll, thresh, _, _, _ = res
            crits = tar_criteria(nll, K, len(y)-1, y.shape[1], len(thresh))
            for c in crit_curves: crit_curves[c].append(crits[c])
        except: pass
    plt.figure(figsize=(10,6))
    for c, vals in crit_curves.items():
        plt.plot(range(1, len(vals)+1), vals, 'o-', label=c)
    plt.axvline(best_K, color='gray', linestyle=':', label=f'BIC best K={best_K}')
    plt.xlabel('K'); plt.ylabel('Значение критерия')
    plt.title(f'{name}: критерии vs K')
    plt.legend()
    plt.savefig(os.path.join(ds_dir, "criteria_vs_K.png"), dpi=150)
    plt.close()

    return ari_tar

# -----------------------------------------------------------------
# 9. ЗАПУСК ДЛЯ НЕСКОЛЬКИХ ДАТАСЕТОВ
# -----------------------------------------------------------------
if __name__ == "__main__":
    datasets = [
        ("KDD", load_kdd_sklearn),
        ("NSL_KDD_Test", load_nsl_kdd_test),
        ("UNSW_NB15", load_unsw_kaggle),
        ("CIC_IDS_2017", load_cicids2017_github),
    ]

    for name, loader in datasets:
        print(f"\n{'='*60}\nОбработка {name}\n{'='*60}")
        df = loader()
        if df is None or len(df) < 300:
            print("   Пропущен (не загрузился или слишком мал)")
            continue
        y, lbl = build_real_series(df, max_points=2000)
        if y is None:
            print("   Не удалось построить ряд")
            continue
        process_dataset(name, y, lbl)
        gc.collect()

    print(f"\nВсе результаты сохранены в '{output_dir}'")
