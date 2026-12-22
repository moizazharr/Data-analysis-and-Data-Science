

import os
from google.colab import files
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

dataset_name = '2) Stock Prices Data Set.csv'
if not os.path.exists(dataset_name):
  uploaded = files.upload()
  if dataset_name not in uploaded and uploaded:
    dataset_name = next(iter(uploaded))


df = pd.read_csv(dataset_name)
ticker = 'AAPL'
sub = df[df['symbol'] == ticker].copy()
sub['date'] = pd.to_datetime(sub['date'])
sub = (
    sub.sort_values('date')
    .drop_duplicates(subset='date')
    .set_index('date')
)
sub['close'] = pd.to_numeric(sub['close'], errors='coerce')

ts = sub['close'].dropna().asfreq('B').interpolate(method='time')


ma_20 = ts.rolling(20).mean()
ma_60 = ts.rolling(60).mean()
decomp = seasonal_decompose(ts, model='additive', period=21)


fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0, 0].plot(ts.index, ts.values, alpha=0.7, label=f'{ticker} Close')
axes[0, 0].plot(ma_20.index, ma_20.values, label='20-Day MA')
axes[0, 0].plot(ma_60.index, ma_60.values, label='60-Day MA')
axes[0, 0].set_title(f'{ticker} Closing Price & Moving Averages')
axes[0, 0].legend()

axes[0, 1].plot(decomp.trend.index, decomp.trend.values, color='#8e44ad')
axes[0, 1].set_title('Trend Component')

axes[1, 0].plot(
    decomp.seasonal.index[:120], decomp.seasonal.values[:120], color='#16a085'
)
axes[1, 0].set_title('Seasonal Component (First 120 Business Days)')

axes[1, 1].plot(
    decomp.resid.index, decomp.resid.values, color='#7f8c8d', alpha=0.8
)
axes[1, 1].axhline(0, color='#e74c3c', linestyle='--')
axes[1, 1].set_title('Residuals Component')

plt.tight_layout()
plt.savefig('level2_task2_timeseries.png', dpi=300)
plt.show()
