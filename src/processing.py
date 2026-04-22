import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class TimeSeriesProcessor:
    def __init__(self, window_size=7):
        self.window_size = window_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def prepare_data(self, file_path):
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        daily_sales = df.groupby('Date')['Total'].sum().values.reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(daily_sales)
        X, y = [], []
        for i in range(self.window_size, len(scaled_data)):
            X.append(scaled_data[i-self.window_size:i, 0])
            y.append(scaled_data[i, 0])
        X = np.reshape(np.array(X), (len(X), self.window_size, 1))
        return X, np.array(y), self.scaler