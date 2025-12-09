#!/usr/bin/env python3
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from statsmodels.stats.diagnostic import het_arch

def adf_test(series, name, alpha = 0.05):
    """Performs and prints the results of the ADF test."""
    # Drop NA values that result from differencing
    series_cleaned = series.dropna()
    
    # Perform the test
    result = adfuller(series_cleaned)
    
    # Print the results
    print(f'--- ADF Test Results for {name} ---')
    print(f'ADF Statistic: {result[0]}')
    print(f'p-value: {result[1]}')
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')

    # Conclusion
    if result[1] <= alpha:
        print("=> Result: Reject the null hypothesis. The series is likely stationary.")
    else:
        print("=> Result: Fail to reject the null hypothesis. The series is likely non-stationary.")
    print("-" * 40)


def kpss_test(series, name):
    """Runs and interprets the KPSS test for stationarity."""
    # The 'c' regression tests for stationarity around a constant (level stationarity)
    kpss_stat, p_value, lags, crit = kpss(series.dropna(), regression='c', nlags="auto")
    
    print(f"--- KPSS Test Results for {name} ---")
    print(f"KPSS Statistic: {kpss_stat:.4f}")
    # Note: Statsmodels' KPSS p-value can be capped at 0.10 or 0.01.
    # If p_value is 0.10, it means the true p-value is > 0.10.
    print(f"P-value: > {p_value:.2f}" if p_value >= 0.10 else f"P-value: < {p_value:.2f}")
    print("Critical Values:")
    for key, value in crit.items():
        print(f"\t{key}: {value:.4f}")
    
    if kpss_stat > crit['5%']:
        print("\n=> Result: Reject the null hypothesis. The series is likely non-stationary.")
    else:
        print("\n=> Result: Fail to reject the null hypothesis. The series is likely stationary.")
    print("----------------------------------------")

def varmax_whiteness_test(model_fitted, method = "ljungbox", lags = 12):
    whiteness_test_results = model_fitted.test_serial_correlation(method='ljungbox', lags=12)

    dengue_results_df = pd.DataFrame(
        whiteness_test_results[0].T, 
        columns=['Ljung-Box Stat', 'p-value'],
        index=range(1, 13)
    )
    print("--- Serial Correlation Test for Dengue Residuals ---")
    print(dengue_results_df)

    print("\n" + "="*50 + "\n")

    # Results for the second variable (Chikungunya)
    chik_results_df = pd.DataFrame(
        whiteness_test_results[1].T,
        columns=['Ljung-Box Stat', 'p-value'],
        index=range(1, 13)
    )
    print("--- Serial Correlation Test for Chikungunya Residuals ---")
    print(chik_results_df)

def arch_test(residual_series, name):
    """Performs and prints the results of an ARCH-LM test."""
    test_results = het_arch(residual_series)
    print(f"--- ARCH-LM Test for {name} Residuals ---")
    print(f"LM Statistic: {test_results[0]:.4f}")
    print(f"p-value: {test_results[1]:.4f}")
    print(f"F-statistic: {test_results[2]:.4f}")
    print(f"F p-value: {test_results[3]:.4f}\n")
    if test_results[1] < 0.05:
        print("=> Evidence of ARCH effects (heteroskedasticity) found.\n")
    else:
        print("=> No evidence of ARCH effects.\n")
    
