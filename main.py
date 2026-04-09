import torch
import torch.nn as nn
import pandas as pd
import requests
import matplotlib.pyplot as plt
from datetime import timedelta

# 1. FETCH DATA (3 Months for better learning)
print("Fetching 3 months of weather data...")
latitude, longitude = 55.878886085557774, -4.276436455186959  # Glasgow coordinates
url = f"https://archive-api.open-meteo.com/v1/archive?latitude={latitude}&longitude={longitude}&start_date=2026-01-01&end_date=2026-04-09&hourly=temperature_2m"
response = requests.get(url).json()

df = pd.DataFrame({
    'time': pd.to_datetime(response['hourly']['time']),
    'temp': response['hourly']['temperature_2m']
})

# 2. PREPROCESS
temps_raw = torch.tensor(df['temp'].values).float()
max_t, min_t = temps_raw.max().item(), temps_raw.min().item()
norm_temps = (temps_raw - min_t) / (max_t - min_t)

SEQ_LENGTH = 24  # Use 36 hours to predict the next 1

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length])
    return torch.stack(xs).unsqueeze(-1), torch.stack(ys)

X_train, y_train = create_sequences(norm_temps, SEQ_LENGTH)

# 3. DEFINE MODEL
class WeatherLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, batch_first=True, num_layers=2, dropout=0.2)
        self.linear = nn.Linear(64, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

model = WeatherLSTM()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.MSELoss()

# 4. TRAINING
print("Training the brain...")
epochs = 200
for epoch in range(epochs):
    optimizer.zero_grad()
    preds = model(X_train).squeeze()
    loss = criterion(preds, y_train)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# 5. GENERATE CONTINUOUS PREDICTIONS
print("Generating continuous forecast...")
model.eval()

with torch.no_grad():
    # A. Get predictions for the historical data (last 48 hours)
    # We take the window before the tail to predict the tail
    history_window_start = len(norm_temps) - 48 - SEQ_LENGTH
    history_windows = []
    for i in range(48):
        window = norm_temps[history_window_start + i : history_window_start + i + SEQ_LENGTH]
        history_windows.append(window)
    
    X_history = torch.stack(history_windows).unsqueeze(-1)
    history_preds_norm = model(X_history).squeeze().tolist()
    
    # B. Recursive "Dreaming" for the future 24 hours
    future_predictions = []
    current_window = norm_temps[-SEQ_LENGTH:].tolist()
    
    for _ in range(24):
        x_input = torch.tensor(current_window[-SEQ_LENGTH:]).float().view(1, SEQ_LENGTH, 1)
        pred = model(x_input).item()
        future_predictions.append(pred)
        current_window.append(pred)

# 6. POST-PROCESS
# Merge historical predictions and future dreams
combined_preds_norm = history_preds_norm + future_predictions
combined_temps_c = [p * (max_t - min_t) + min_t for p in combined_preds_norm]

# Create timestamps for the full orange line
history_dates = df['time'].tail(48).tolist()
future_dates = [df['time'].iloc[-1] + timedelta(hours=i+1) for i in range(24)]
combined_dates = history_dates + future_dates

# 7. VISUALIZE
plt.figure(figsize=(12, 6))

# Plot actual history
plt.plot(df['time'].tail(48), df['temp'].tail(48), label="Recorded History", color="#2563eb", linewidth=2)

# Plot the continuous prediction line (History + Future)
plt.plot(combined_dates, combined_temps_c, label="Model Forecast (Continuous)", color="#f59e0b", linestyle="--", linewidth=2)

# Vertical line for "Now"
plt.axvline(x=df['time'].iloc[-1], color='red', linestyle=':', label='The Present')

plt.title("Continuous Historical Performance & 24-Hour Future Forecast (Glasgow)")
plt.xlabel("Time")
plt.ylabel("Celsius")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("recursive_forecast.png")
print("Continuous forecast complete! Open recursive_forecast.png")