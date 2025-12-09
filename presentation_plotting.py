#!/usr/bin/env python3
from matplotlib import rcParams
from matplotlib.lines import Line2D
import constants
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os
import pandas as pd
import seaborn as sns
import statsmodels.graphics.tsaplots as tsa
import statsmodels.api as sm


rcParams.update({'figure.autolayout': True})

plt.style.use('seaborn-v0_8-whitegrid')
rcParams.update({
    'figure.autolayout': True,
    'figure.facecolor': constants.BG_COLOR,
    'axes.facecolor': constants.BG_COLOR,
    'savefig.facecolor': constants.BG_COLOR,
    'font.family': 'serif',
    'axes.titlesize': 16,
    'axes.labelsize': 12
})

FIGURES_DIR = os.path.expanduser(constants.FIGURES_DIR)

def save_plot(fig, filename_base):
    """Saves a matplotlib figure to both png and pdf in the configured FIGURES_DIR."""
    os.makedirs(FIGURES_DIR, exist_ok=True)  # Ensure directory exists
    for ext in ['png', 'pdf']:
        path = os.path.join(FIGURES_DIR, f"{filename_base}.{ext}")
        fig.savefig(path, bbox_inches='tight', dpi=300)
        if ext == "png": continue
        print(f"Saved {path}")

def save_plot_step(fig, filename_base, subfolder_name, exts=['png']):
    """Saves a matplotlib figure to a subfolder, intended for presentation steps."""
    step_dir = os.path.join(FIGURES_DIR, subfolder_name)
    os.makedirs(step_dir, exist_ok=True)
    for ext in exts:
        path = os.path.join(step_dir, f"{filename_base}.{ext}")
        fig.savefig(path, bbox_inches='tight', dpi=300)
    print(f"Saved step: {os.path.join(subfolder_name, f'{filename_base}.png')}")


def _configure_dual_axes(ax1, ax2, n = 6, commas = False, set_bottom = True):
    """Helper to configure dual y-axes."""
    if set_bottom:
        # For squared residuals or counts, set bottom to 0
        ax1.set_ylim(bottom=0)
        ax2.set_ylim(bottom=0)
    else:
        # For regular residuals, make the y-axis symmetric around 0
        for ax in [ax1, ax2]:
            ymin, ymax = ax.get_ylim()
            abs_max = max(abs(ymin), abs(ymax))
            ax.set_ylim(-abs_max, abs_max)

    if commas:
        ax1.get_yaxis().set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))
        ax2.get_yaxis().set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))
    ax1.set_yticks(np.linspace(*(ax1.get_ylim()), n))
    ax2.set_yticks(np.linspace(*(ax2.get_ylim()), n))
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)

# --- Diagnostic Plots ---
def plot_residuals_acf(model_fitted, dengue_col='i_dengue_stationary', chik_col='i_chikungunya_stationary', lags=20, filename='var_residuals_acf'):
    """
    Plots the ACF for the residuals of a fitted VAR model for two diseases.
    """
    residuals = model_fitted.resid
    dengue_resid = residuals[dengue_col]
    chik_resid = residuals[chik_col]

    fig, ax = plt.subplots(2, 1, figsize=(8, 8))

    # Dengue ACF
    tsa.plot_acf(dengue_resid, ax=ax[0], lags=lags, title='ACF of Dengue Residuals',
                 color=constants.DENGUE_COLOR, vlines_kwargs={"colors": constants.DENGUE_COLOR})
    ax[0].collections[1].set_facecolor(constants.DENGUE_COLOR)
    ax[0].collections[1].set_alpha(0.2)

    # Chikungunya ACF
    tsa.plot_acf(chik_resid, ax=ax[1], lags=lags, title='ACF of Chikungunya Residuals',
                 color=constants.CHIKUNGUNYA_COLOR, vlines_kwargs={"colors": constants.CHIKUNGUNYA_COLOR})
    ax[1].collections[1].set_facecolor(constants.CHIKUNGUNYA_COLOR)
    ax[1].collections[1].set_alpha(0.2)

    # Common Styling
    for axis in ax:
        axis.set_xlabel('Lag')
        axis.set_ylabel('ACF')
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.set_ylim(-1.05, 1.05)

    fig.suptitle('Autocorrelation of VAR Model Residuals', fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_plot(fig, filename)
    plt.close(fig)

def plot_residuals(model_fitted, dengue_col='i_dengue_stationary', chik_col='i_chikungunya_stationary', squared=False, split=False, filename='var_residuals'):
    """
    Plots the residuals of a fitted VAR model. Can be squared or not, and on dual-axis or split subplots.
    """
    residuals = model_fitted.resid
    if squared:
        residuals = residuals**2

    # Define titles and labels based on `squared`
    title_prefix = 'Squared ' if squared else ''
    dengue_label = f'{title_prefix}Dengue Residuals'
    chik_label = f'{title_prefix}Chikungunya Residuals'
    fig_title = f'{title_prefix}Residuals of VAR Model'

    if split:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig.suptitle(fig_title, fontsize=18)

        # Dengue plot
        ax1.plot(residuals.index, residuals[dengue_col], color=constants.DENGUE_COLOR, label='Dengue')
        ax1.set_ylabel(dengue_label)
        ax1.legend(frameon=False, loc='upper left')

        # Chikungunya plot
        ax2.plot(residuals.index, residuals[chik_col], color=constants.CHIKUNGUNYA_COLOR, label='Chikungunya')
        ax2.set_ylabel(chik_label)
        ax2.set_xlabel('Time')
        ax2.legend(frameon=False, loc='upper left')

        # Common styling for both subplots
        for ax in [ax1, ax2]:
            if not squared:
                ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
                # Make y-axis symmetric around 0
                ymin, ymax = ax.get_ylim()
                abs_max = max(abs(ymin), abs(ymax))
                ax.set_ylim(-abs_max, abs_max)
            else:
                ax.set_ylim(bottom=0)
            
            ax.set_yticks(np.linspace(*(ax.get_ylim()), 6))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])

    else: # Original dual-axis logic
        fig, ax1 = plt.subplots(figsize=(12, 6))
        fig.suptitle(fig_title, fontsize=18)

        ax1.plot(residuals.index, residuals[dengue_col], color=constants.DENGUE_COLOR, label='Dengue')
        ax1.set_xlabel('Time')
        ax1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)
        ax1.set_ylabel(dengue_label, color=constants.DENGUE_COLOR)

        if not squared:
            ax1.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)

        ax2 = ax1.twinx()
        ax2.plot(residuals.index, residuals[chik_col], color=constants.CHIKUNGUNYA_COLOR, label='Chikungunya')
        ax2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_COLOR)
        ax2.set_ylabel(chik_label, color=constants.CHIKUNGUNYA_COLOR)

        _configure_dual_axes(ax1, ax2, n=7, set_bottom=squared)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        fig.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
        
        plt.tight_layout(rect=[0, 0, 1, 0.90])
    
    # Append '_split' to the filename if the split option is used
    final_filename = f"{filename}" if split else filename
    save_plot(fig, final_filename)
    plt.close(fig)


def plot_residuals_normality(model_fitted, dengue_col='i_dengue_stationary', chik_col='i_chikungunya_stationary', filename='var_residuals_normality'):
    """
    Generates a 2x2 grid of histograms and Q-Q plots to check for normality of VAR model residuals.
    """
    residuals = model_fitted.resid
    dengue_resid = residuals[dengue_col]
    chik_resid = residuals[chik_col]

    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    # Dengue Plots
    dengue_color = constants.DENGUE_COLOR
    ax[0, 0].hist(dengue_resid, bins=20, color=dengue_color, alpha=0.8)
    ax[0, 0].set_title('Histogram of Dengue Residuals')
    sm.qqplot(dengue_resid, line='s', ax=ax[0, 1])
    ax[0, 1].set_title('Q-Q Plot of Dengue Residuals')
    ax[0, 1].get_lines()[0].set_markerfacecolor(dengue_color)
    ax[0, 1].get_lines()[0].set_markeredgecolor(dengue_color)
    ax[0, 1].get_lines()[0].set_markersize(4.0)
    ax[0, 1].get_lines()[1].set_color('black')
    ax[0, 1].get_lines()[1].set_alpha(0.8)

    # Chikungunya Plots
    chik_color = constants.CHIKUNGUNYA_COLOR
    ax[1, 0].hist(chik_resid, bins=20, color=chik_color, alpha=0.8)
    ax[1, 0].set_title('Histogram of Chikungunya Residuals')
    sm.qqplot(chik_resid, line='s', ax=ax[1, 1])
    ax[1, 1].set_title('Q-Q Plot of Chikungunya Residuals')
    ax[1, 1].get_lines()[0].set_markerfacecolor(chik_color)
    ax[1, 1].get_lines()[0].set_markeredgecolor(chik_color)
    ax[1, 1].get_lines()[0].set_markersize(4.0)
    ax[1, 1].get_lines()[1].set_color('black')
    ax[1, 1].get_lines()[1].set_alpha(0.8)

    # Common Styling
    ax[0, 0].set_ylabel('Frequency')
    ax[1, 0].set_ylabel('Frequency')
    ax[1, 0].set_xlabel('Residual Value')
    ax[1, 1].set_xlabel('Theoretical Quantiles')
    for axis in ax.flat:
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        if 'Theoretical' in str(axis.get_xlabel()): axis.set_xlabel('')
        if 'Sample' in str(axis.get_ylabel()): axis.set_ylabel('')

    fig.suptitle('Normality Analysis of VAR Model Residuals', fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_plot(fig, filename)
    plt.close(fig)
    
# --- Time Series Plots ---
def plot_incidence_shared_axis(df):
    """Plots dengue and chikungunya incidence on a shared-axis time series plot."""
    fig, ax = plt.subplots(figsize=(12, 6))

    df['month_year'] = pd.to_datetime(df['month_year'].astype(str))
    ax.plot(df['month_year'], df['i_dengue'], color=constants.DENGUE_COLOR, label='Dengue')
    ax.plot(df['month_year'], df['i_chikungunya'], color=constants.CHIKUNGUNYA_ALT_COLOR, label='Chikungunya')

    ax.set_title('Monthly Arbovirus Incidence in Brazil (2015-2023)')
    ax.set_xlabel('Year')
    ax.set_ylabel('Incidence Rate (Cases per Capita)')
    ax.legend(title='Virus', frameon=False)
    
    ax.set_ylim(bottom=0)
    ax.set_yticks(np.linspace(*(ax.get_ylim()), 6))
    ax.spines[['top', 'right']].set_visible(False)

    save_plot(fig, 'full_timeseries_incidence_shared_axis')
    plt.close(fig)

def plot_incidence_dual_axis(df):
    """Plots dengue and chikungunya incidence on a dual-axis time series plot."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    df['month_year'] = pd.to_datetime(df['month_year'].astype(str))
    ax1.plot(df['month_year'], df['i_dengue'], color=constants.DENGUE_COLOR, label='Dengue Incidence')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Dengue Incidence Rate', color=constants.DENGUE_COLOR)
    ax1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)

    ax2 = ax1.twinx()
    ax2.plot(df['month_year'], df['i_chikungunya'], color=constants.CHIKUNGUNYA_ALT_COLOR, label='Chikungunya Incidence')
    ax2.set_ylabel('Chikungunya Incidence Rate', color=constants.CHIKUNGUNYA_ALT_COLOR)
    ax2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_ALT_COLOR)

    _configure_dual_axes(ax1, ax2, commas = False, set_bottom = True)

    fig.suptitle('Monthly Arbovirus Incidence in Brazil (2015-2023)')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
    
    save_plot(fig, 'full_timeseries_incidence_dual_axis')
    plt.close(fig)

def plot_counts_dual_axis(df):
    """Plots dengue and chikungunya counts on a dual-axis time series plot."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    df['month_year'] = pd.to_datetime(df['month_year'].astype(str))
    ax1.plot(df['month_year'], df['dengue'], color=constants.DENGUE_COLOR, label='Dengue Cases')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Dengue Cases', color=constants.DENGUE_COLOR)
    ax1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)

    ax2 = ax1.twinx()
    ax2.plot(df['month_year'], df['chikungunya'], color=constants.CHIKUNGUNYA_ALT_COLOR, label='Chikungunya Cases')
    ax2.set_ylabel('Chikungunya Cases', color=constants.CHIKUNGUNYA_ALT_COLOR)
    ax2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_ALT_COLOR)

    _configure_dual_axes(ax1, ax2, commas = True, set_bottom = True)

    fig.suptitle('Monthly Arbovirus Cases in Brazil (2015-2023)')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)

    save_plot(fig, 'full_timeseries_counts_dual_axis')
    plt.close(fig)

def plot_seasonal_subseries_single(df, value_col, disease_name, color, cmap_name):
    """
    Creates a 3-panel seasonal subseries plot for a single disease.
    - Top: Seasonal plot with each year as a separate line.
    - Bottom-left: Year-wise box plot.
    - Bottom-right: Month-wise box plot.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2)
    
    # Define axes
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])
    
    # Data prep for seasonal plot
    df_pivot = df.pivot(index='month', columns='year', values=value_col)
    years = df['year'].unique()
    # Create a colormap for the years
    colors = plt.get_cmap(cmap_name, len(years))

    # --- Top plot: Seasonal Plot ---
    for i, year in enumerate(years):
        ax_top.plot(df_pivot.index, df_pivot[year], color=colors(i), label=year)
    ax_top.set_title(f'Seasonal Plot of {disease_name} Incidence')
    ax_top.set_xlabel('Month')
    ax_top.set_ylabel('Incidence Rate')
    ax_top.legend(title='Year', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

    # --- Bottom-left plot: Year-wise Box Plot ---
    sns.boxplot(data=df, x='year', y=value_col, ax=ax_bl, color=color)
    ax_bl.set_title(f'Year-wise Box Plot for {disease_name}')
    ax_bl.set_xlabel('Year')
    ax_bl.set_ylabel('Incidence Rate')
    ax_bl.tick_params(axis='x', rotation=45)

    # --- Bottom-right plot: Month-wise Box Plot ---
    sns.boxplot(data=df, x='month', y=value_col, ax=ax_br, color=color)
    ax_br.set_title(f'Month-wise Box Plot for {disease_name}')
    ax_br.set_xlabel('Month')
    ax_br.set_ylabel('Incidence Rate')

    fig.suptitle(f'Seasonal Subseries Analysis for {disease_name} (2015-2023)', fontsize=20)
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    save_plot(fig, f'seasonal_subseries_{disease_name.lower()}')
    plt.close(fig)

def plot_seasonal_subseries_combined(df):
    """
    Creates a 3-panel seasonal subseries plot for both diseases with dual y-axes.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2)
    
    # Define axes for Dengue (left)
    ax_top1 = fig.add_subplot(gs[0, :])
    ax_bl1 = fig.add_subplot(gs[1, 0])
    ax_br1 = fig.add_subplot(gs[1, 1])
    
    # Create twin axes for Chikungunya (right)
    ax_top2 = ax_top1.twinx()
    ax_bl2 = ax_bl1.twinx()
    ax_br2 = ax_br1.twinx()

    # --- Top plot: Seasonal Plot ---
    df_pivot_dengue = df.pivot(index='month', columns='year', values='i_dengue')
    df_pivot_chik = df.pivot(index='month', columns='year', values='i_chikungunya')

    for year in df['year'].unique():
        ax_top1.plot(df_pivot_dengue.index, df_pivot_dengue[year], color=constants.DENGUE_COLOR, alpha=0.6)
        ax_top2.plot(df_pivot_chik.index, df_pivot_chik[year], color=constants.CHIKUNGUNYA_COLOR, alpha=0.6)
    
    ax_top1.set_title('Seasonal Plot of Incidence')
    ax_top1.set_xlabel('Month')
    ax_top1.set_ylabel('Dengue Incidence', color=constants.DENGUE_COLOR)
    ax_top2.set_ylabel('Chikungunya Incidence', color=constants.CHIKUNGUNYA_COLOR)
    ax_top1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)
    ax_top2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_COLOR)

    # --- Bottom-left plot: Year-wise Box Plot ---
    sns.boxplot(data=df, x='year', y='i_dengue', ax=ax_bl1, color=constants.DENGUE_COLOR)
    sns.boxplot(data=df, x='year', y='i_chikungunya', ax=ax_bl2, color=constants.CHIKUNGUNYA_COLOR)
    
    ax_bl1.set_title('Year-wise Box Plot')
    ax_bl1.set_xlabel('Year')
    ax_bl1.set_ylabel('Dengue Incidence', color=constants.DENGUE_COLOR)
    ax_bl2.set_ylabel('Chikungunya Incidence', color=constants.CHIKUNGUNYA_COLOR)
    ax_bl1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)
    ax_bl2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_COLOR)
    ax_bl1.tick_params(axis='x', rotation=45)
    ax_bl2.grid(False) # Avoid grid overlap

    # --- Bottom-right plot: Month-wise Box Plot ---
    sns.boxplot(data=df, x='month', y='i_dengue', ax=ax_br1, color=constants.DENGUE_COLOR)
    sns.boxplot(data=df, x='month', y='i_chikungunya', ax=ax_br2, color=constants.CHIKUNGUNYA_COLOR)
    
    ax_br1.set_title('Month-wise Box Plot')
    ax_br1.set_xlabel('Month')
    ax_br1.set_ylabel('Dengue Incidence', color=constants.DENGUE_COLOR)
    ax_br2.set_ylabel('Chikungunya Incidence', color=constants.CHIKUNGUNYA_COLOR)
    ax_br1.tick_params(axis='y', labelcolor=constants.DENGUE_COLOR)
    ax_br2.tick_params(axis='y', labelcolor=constants.CHIKUNGUNYA_COLOR)
    ax_br2.grid(False)

    # --- Figure Title and Legend ---
    fig.suptitle('Combined Seasonal Subseries Analysis (2015-2023)', fontsize=20)
    legend_elements = [Line2D([0], [0], color=constants.DENGUE_COLOR, lw=4, label='Dengue'),
                       Line2D([0], [0], color=constants.CHIKUNGUNYA_COLOR, lw=4, label='Chikungunya')]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.95, 0.95), frameon=False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_plot(fig, 'seasonal_subseries_combined')
    plt.close(fig)

def plot_acf_pacf_grid(df,
                       dengue_col='i_dengue',
                       chik_col='i_chikungunya',
                       diff_lag=None, lags=48,
                       additional_title = None,
                       filename='acf_pacf_plots'):
    """
    Generates and saves a 2x2 grid of styled ACF and PACF plots for Dengue and Chikungunya.
    """
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # Define a map for iterating through diseases
    data_map = {
        'Dengue': {'data': df[dengue_col].dropna(), 'color': constants.DENGUE_COLOR, 'row': 0},
        'Chikungunya': {'data': df[chik_col].dropna(), 'color': constants.CHIKUNGUNYA_COLOR, 'row': 1}
    }

    for disease, params in data_map.items():
        data = params['data']
        color = params['color']
        row = params['row']
        
        # --- ACF Plot ---
        acf_ax = ax[row, 0]
        tsa.plot_acf(data, ax=acf_ax, lags=lags, title=f'Autocorrelation (ACF) of {disease} Incidence',
                     color=color, vlines_kwargs={"colors": color})
        # Style the confidence interval
        acf_ax.collections[1].set_facecolor(color)
        acf_ax.collections[1].set_alpha(0.2)

        # --- PACF Plot ---
        pacf_ax = ax[row, 1]
        tsa.plot_pacf(data, ax=pacf_ax, lags=lags, title=f'Partial Autocorrelation (PACF) of {disease} Incidence',
                      color=color, vlines_kwargs={"colors": color})
        # Style the confidence interval
        pacf_ax.collections[1].set_facecolor(color)
        pacf_ax.collections[1].set_alpha(0.2)
        if diff_lag:
            acf_ax.axvline(x=diff_lag, color=color, linestyle='--', linewidth=2, alpha=0.8)

    # --- Common Styling ---
    for axis in ax.flat:
        axis.set_xlabel('Lag')
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)

    # Set Y-axis labels
    ax[0, 0].set_ylabel('ACF')
    ax[0, 1].set_ylabel('PACF')
    ax[1, 0].set_ylabel('ACF')
    ax[1, 1].set_ylabel('PACF')
    
    if additional_title:
        fig.suptitle(f'ACF and PACF for Monthly Arbovirus Incidence\n{additional_title}', fontsize=18)
    else:
        fig.suptitle('ACF and PACF for Monthly Arbovirus Incidence', fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_plot(fig, filename)
    plt.close(fig)

# --- Presentation Plots ---
def generate_acf_pacf_steps(df,
                            dengue_col='i_dengue',
                            chik_col='i_chikungunya',
                            lags=24,
                            filename='acf_pacf_plots',
                            additional_title=None):
    """
    Generates the ACF/PACF grid in sequential steps for a presentation.
    Saves steps to a subfolder and the final plot to the main figures directory.
    """
    subfolder = f"{filename}_steps"
    dengue_data = df[dengue_col].dropna()
    chik_data = df[chik_col].dropna()

    # --- STEP 1: Create the empty canvas with titles ---
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    if additional_title:
        fig.suptitle(f'ACF and PACF for Monthly Arbovirus Incidence\n{additional_title}', fontsize=18)
    else:
        fig.suptitle('ACF and PACF for Monthly Arbovirus Incidence', fontsize=18)

    ax[0, 0].set_title('Autocorrelation (ACF) of Dengue Incidence')
    ax[0, 1].set_title('Partial Autocorrelation (PACF) of Dengue Incidence')
    ax[1, 0].set_title('Autocorrelation (ACF) of Chikungunya Incidence')
    ax[1, 1].set_title('Partial Autocorrelation (PACF) of Chikungunya Incidence')

    for axis in ax.flat:
        axis.set_xlabel('Lag')
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.set_ylim(-1.05, 1.05) # Set fixed limits for consistency across steps

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_plot_step(fig, '01_canvas', subfolder)

    # --- STEP 2: Add the Dengue plots (top row) ---
    dengue_color = constants.DENGUE_COLOR
    tsa.plot_acf(dengue_data, ax=ax[0, 0], lags=lags, color=dengue_color, vlines_kwargs={"colors": dengue_color}, title="")
    tsa.plot_pacf(dengue_data, ax=ax[0, 1], lags=lags, color=dengue_color, vlines_kwargs={"colors": dengue_color}, title="")

    for axis in [ax[0, 0], ax[0, 1]]:
        axis.collections[1].set_facecolor(dengue_color)
        axis.collections[1].set_alpha(0.2)
    ax[0, 0].set_ylabel('ACF')
    ax[0, 1].set_ylabel('PACF')

    save_plot_step(fig, '02_dengue_plots', subfolder)

    # --- STEP 3: Add the Chikungunya plots (bottom row) and save final ---
    chik_color = constants.CHIKUNGUNYA_COLOR
    tsa.plot_acf(chik_data, ax=ax[1, 0], lags=lags, color=chik_color, vlines_kwargs={"colors": chik_color}, title="")
    tsa.plot_pacf(chik_data, ax=ax[1, 1], lags=lags, color=chik_color, vlines_kwargs={"colors": chik_color}, title="")

    for axis in [ax[1, 0], ax[1, 1]]:
        axis.collections[1].set_facecolor(chik_color)
        axis.collections[1].set_alpha(0.2)
    ax[1, 0].set_ylabel('ACF')
    ax[1, 1].set_ylabel('PACF')

    save_plot_step(fig, '03_chikungunya_plots', subfolder)

    # Save the final complete plot to the main directory
    save_plot(fig, filename)
    plt.close(fig)


# --- Testing ---

def plot_seasonal_subseries_single(df, value_col, disease_name, color):
    """
    Creates a 3-panel seasonal subseries plot for a single disease.
    - Top: Seasonal plot with each year as a separate line.
    - Bottom-left: Year-wise box plot.
    - Bottom-right: Month-wise box plot.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2)

    # Define axes
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    # Data prep for seasonal plot
    df_pivot = df.pivot(index='month', columns='year', values=value_col)
    years = df['year'].unique()

    # Create a custom sequential colormap from the base color
    cmap = sns.light_palette(color, as_cmap=True)
    # Get a list of colors from the colormap, avoiding the very lightest shades for visibility
    colors = cmap(np.linspace(0.5, 1.5, len(years)))

    # --- Top plot: Seasonal Plot ---
    for i, year in enumerate(years):
        ax_top.plot(df_pivot.index, df_pivot[year], color=colors[i], label=year)
    ax_top.set_title(f'Seasonal Plot of {disease_name} Incidence')
    ax_top.set_xlabel('Month')
    ax_top.set_ylabel('Incidence Rate')
    ax_top.legend(title='Year', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

    # --- Bottom-left plot: Year-wise Box Plot ---
    sns.boxplot(data=df, x='year', y=value_col, ax=ax_bl, color=color)
    ax_bl.set_title(f'Year-wise Box Plot for {disease_name}')
    ax_bl.set_xlabel('Year')
    ax_bl.set_ylabel('Incidence Rate')
    ax_bl.tick_params(axis='x', rotation=45)

    # --- Bottom-right plot: Month-wise Box Plot ---
    sns.boxplot(data=df, x='month', y=value_col, ax=ax_br, color=color)
    ax_br.set_title(f'Month-wise Box Plot for {disease_name}')
    ax_br.set_xlabel('Month')
    ax_br.set_ylabel('Incidence Rate')

    fig.suptitle(f'Seasonal Subseries Analysis for {disease_name} (2015-2023)', fontsize=20)
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    save_plot(fig, f'seasonal_subseries_{disease_name.lower()}')
    plt.close(fig)


def generate_acf_pacf_detailed_steps(df, dengue_col='i_dengue', chik_col='i_chikungunya', lags=24, filename_base='acf_pacf_detailed_steps'):
    """
    Generates the ACF/PACF grid in highly granular, sequential steps for a presentation.
    """
    dengue_data = df[dengue_col].dropna()
    chik_data = df[chik_col].dropna()
    
    # Define plot parameters to avoid repetition
    plot_params = {
        'dengue_acf': {'ax': None, 'title': 'Autocorrelation (ACF) of Dengue Incidence', 'ylabel': 'ACF'},
        'dengue_pacf': {'ax': None, 'title': 'Partial Autocorrelation (PACF) of Dengue Incidence', 'ylabel': 'PACF'},
        'chik_acf': {'ax': None, 'title': 'Autocorrelation (ACF) of Chikungunya Incidence', 'ylabel': 'ACF'},
        'chik_pacf': {'ax': None, 'title': 'Partial Autocorrelation (PACF) of Chikungunya Incidence', 'ylabel': 'PACF'}
    }

    # --- STEP 1: Show the empty grid and ticks, but no labels ---
    fig, ((ax00, ax01), (ax10, ax11)) = plt.subplots(2, 2, figsize=(14, 10))
    axes = [ax00, ax01, ax10, ax11]
    plot_params['dengue_acf']['ax'] = ax00
    plot_params['dengue_pacf']['ax'] = ax01
    plot_params['chik_acf']['ax'] = ax10
    plot_params['chik_pacf']['ax'] = ax11

    # Hide all labels and titles initially
    for ax in axes:
        ax.set_title('')
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(labelbottom=False, labelleft=False)
        ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_plot(fig, f"{filename_base}_01_grid")

    # --- STEPS 2 & 3: Reveal Dengue ACF (Top-Left) ---
    p = plot_params['dengue_acf']
    p['ax'].set_title(p['title'])
    p['ax'].set_xlabel('Lag')
    p['ax'].set_ylabel(p['ylabel'])
    p['ax'].tick_params(labelbottom=True, labelleft=True) # Show tick labels now
    save_plot(fig, f"{filename_base}_02_dengue_acf_labels")

    tsa.plot_acf(dengue_data, ax=p['ax'], lags=lags, color=constants.DENGUE_COLOR, vlines_kwargs={"colors": constants.DENGUE_COLOR})
    p['ax'].collections[1].set_facecolor(constants.DENGUE_COLOR)
    p['ax'].collections[1].set_alpha(0.2)
    save_plot(fig, f"{filename_base}_03_dengue_acf_plot")

    # --- STEPS 4 & 5: Reveal Dengue PACF (Top-Right) ---
    p = plot_params['dengue_pacf']
    p['ax'].set_title(p['title'])
    p['ax'].set_xlabel('Lag')
    p['ax'].set_ylabel(p['ylabel'])
    p['ax'].tick_params(labelbottom=True, labelleft=True)
    save_plot(fig, f"{filename_base}_04_dengue_pacf_labels")

    tsa.plot_pacf(dengue_data, ax=p['ax'], lags=lags, color=constants.DENGUE_COLOR, vlines_kwargs={"colors": constants.DENGUE_COLOR})
    p['ax'].collections[1].set_facecolor(constants.DENGUE_COLOR)
    p['ax'].collections[1].set_alpha(0.2)
    save_plot(fig, f"{filename_base}_05_dengue_pacf_plot")

    # --- STEPS 6 & 7: Reveal Chikungunya ACF (Bottom-Left) ---
    p = plot_params['chik_acf']
    p['ax'].set_title(p['title'])
    p['ax'].set_xlabel('Lag')
    p['ax'].set_ylabel(p['ylabel'])
    p['ax'].tick_params(labelbottom=True, labelleft=True)
    save_plot(fig, f"{filename_base}_06_chik_acf_labels")

    tsa.plot_acf(chik_data, ax=p['ax'], lags=lags, color=constants.CHIKUNGUNYA_COLOR, vlines_kwargs={"colors": constants.CHIKUNGUNYA_COLOR})
    p['ax'].collections[1].set_facecolor(constants.CHIKUNGUNYA_COLOR)
    p['ax'].collections[1].set_alpha(0.2)
    save_plot(fig, f"{filename_base}_07_chik_acf_plot")

    # --- STEPS 8 & 9: Reveal Chikungunya PACF (Bottom-Right) and Title ---
    p = plot_params['chik_pacf']
    p['ax'].set_title(p['title'])
    p['ax'].set_xlabel('Lag')
    p['ax'].set_ylabel(p['ylabel'])
    p['ax'].tick_params(labelbottom=True, labelleft=True)
    save_plot(fig, f"{filename_base}_08_chik_pacf_labels")

    tsa.plot_pacf(chik_data, ax=p['ax'], lags=lags, color=constants.CHIKUNGUNYA_COLOR, vlines_kwargs={"colors": constants.CHIKUNGUNYA_COLOR})
    p['ax'].collections[1].set_facecolor(constants.CHIKUNGUNYA_COLOR)
    p['ax'].collections[1].set_alpha(0.2)
    fig.suptitle('ACF and PACF for Monthly Arbovirus Incidence', fontsize=18) # Add final title
    save_plot(fig, f"{filename_base}_09_full_plot")

    plt.close(fig)
