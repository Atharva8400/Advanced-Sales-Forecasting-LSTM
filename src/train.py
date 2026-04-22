import os
import pickle
from processing import TimeSeriesProcessor
from model import build_lstm_model

# Setup
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, 'data', 'supermarket_sales.csv')
model_dir = os.path.join(base_dir, 'models')
if not os.path.exists(model_dir): os.makedirs(model_dir)

# Process & Train
processor = TimeSeriesProcessor(window_size=7)
X, y, scaler = processor.prepare_data(data_path)
model = build_lstm_model(input_shape=(X.shape[1], 1))

print("🚀 Training Deep Learning Model...")
model.fit(X, y, epochs=20, batch_size=16, verbose=1)

# Save
model.save(os.path.join(model_dir, 'sales_lstm_model.h5'))
with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Done! Files saved in /models")