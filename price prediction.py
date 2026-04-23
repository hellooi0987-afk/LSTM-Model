import requests
import pandas as pd
import numpy as np
import time
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout
import plotly.graph_objects as go

# API Credentials
API_KEY = 
API_PASS = 
BITGET_URL = 'https://api.bitget.com'

def get_headers(api_key, api_pass):
    return {
        'Content-Type': 'application/json',
        'ACCESS-KEY': api_key,
        'ACCESS-PASSPHRASE': api_pass,
        'ACCESS-TIMESTAMP': str(int(time.time() * 1000)),
    }

def fetch_historical_data(symbol, interval, start_time, end_time):
    url = f"{BITGET_URL}/api/v2/spot/market/history-candles?symbol={symbol}&granularity={interval}&startTime={start_time}&endTime={end_time}&limit=100"
    headers = get_headers(API_KEY, API_PASS)
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        data = response.json()
        if 'data' in data:
            df = pd.DataFrame(data['data'], columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'quote_volume', 'count'])
            # Handle missing columns
            if 'high' not in df.columns or 'low' not in df.columns:
                print(f"'high' or 'low' columns missing in the data for {symbol}. Filling with 'close' values.")
                df['high'] = df['close']
                df['low'] = df['close']
            df[['high', 'low', 'close']] = df[['high', 'low', 'close']].apply(pd.to_numeric, errors='coerce')
            df['close'] = df['close'].astype(float)
            df['volume'] = df['volume'].astype(float)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        else:
            print(f"No data found for {symbol}.")
            return None
    else:
        print(f"Error fetching data for {symbol}: {response.text}")
        return None

def calculate_rsi(data, window=14):
    delta = data['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    return data

def calculate_ema(data, span=20):
    data['EMA'] = data['close'].ewm(span=span, adjust=False).mean()
    return data

def calculate_macd(data, short_window=12, long_window=26, signal_window=9):
    data['MACD'] = data['close'].ewm(span=short_window, adjust=False).mean() - data['close'].ewm(span=long_window, adjust=False).mean()
    data['MACD_Signal'] = data['MACD'].ewm(span=signal_window, adjust=False).mean()
    return data

def calculate_bollinger_bands(data, window=20):
    data['BB_Middle'] = data['close'].rolling(window=window).mean()
    data['BB_Upper'] = data['BB_Middle'] + (2 * data['close'].rolling(window=window).std())
    data['BB_Lower'] = data['BB_Middle'] - (2 * data['close'].rolling(window=window).std())
    return data

def calculate_supertrend(data, atr_period=10, multiplier=3):
    data['TR'] = data[['high', 'low', 'close']].apply(
        lambda x: max(x['high'] - x['low'], abs(x['high'] - x['close']), abs(x['low'] - x['close'])), axis=1
    )
    data['ATR'] = data['TR'].rolling(window=atr_period).mean()
    data['Supertrend'] = (data['close'] - multiplier * data['ATR']).where(
        data['close'] < (data['close'] - multiplier * data['ATR']),
        data['close'] + multiplier * data['ATR']
    )
    return data

def preprocess_data(df, time_step):
    df = calculate_rsi(df)
    df = calculate_ema(df)
    df = calculate_macd(df)
    df = calculate_bollinger_bands(df)
    df = calculate_supertrend(df)
    df = df.dropna()
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[['close', 'volume', 'RSI', 'EMA', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Lower', 'Supertrend']])
    X, Y = create_dataset(scaled_data, time_step)
    return X, Y, scaler, df

def create_dataset(data, time_step=1):
    X, Y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), :])
        Y.append(data[i + time_step, 0])  # Predict next closing price
    return np.array(X), np.array(Y)

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(256, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(128, return_sequences=False),
        Dropout(0.3),
        Dense(1)  # Regression model to predict the actual price
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')  # Regression loss function
    return model

def get_trade_signals(predictions, prices, current_price, leverage, margin):
    actionable_signals = []
    for i in range(len(predictions)):
        if predictions[i] > current_price:  # Buy signal logic
            entry_price = current_price
            target_price = predictions[i] * 1.02  # Example: 2% profit target
            stop_loss = current_price * 0.98  # Example: 2% stop-loss
            liquidation_price = entry_price - (entry_price / leverage)
            reason = "Predicted upward trend based on multiple indicators."
            actionable_signals.append({
                "Action": "Buy",
                "Entry Price": entry_price,
                "Target Price": target_price,
                "Stop Loss": stop_loss,
                "Liquidation Price": liquidation_price,
                "Reason": reason,
                "Margin": margin
            })
        elif predictions[i] < current_price:  # Sell signal logic
            entry_price = current_price
            target_price = predictions[i] * 0.98  # Example: 2% stop-loss target
            stop_loss = current_price * 1.02  # Example: 2% profit target
            liquidation_price = entry_price + (entry_price / leverage)
            reason = "Predicted downward trend based on multiple indicators."
            actionable_signals.append({
                "Action": "Sell",
                "Entry Price": entry_price,
                "Target Price": target_price,
                "Stop Loss": stop_loss,
                "Liquidation Price": liquidation_price,
                "Reason": reason,
                "Margin": margin
            })
    return actionable_signals

def plot_interactive_prices(symbol, actual_prices, predicted_prices, df):
    """
    Plots actual vs predicted prices interactively using Plotly, including additional indicators.
    """
    fig = go.Figure()

    # Actual Prices
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(actual_prices):],
        y=actual_prices,
        mode='lines',
        name='Actual Prices',
        line=dict(color='blue')
    ))

    # Predicted Prices
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(predicted_prices):],
        y=predicted_prices,
        mode='lines',
        name='Predicted Prices',
        line=dict(color='red')
    ))

    # EMA
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(df['EMA']):],
        y=df['EMA'],
        mode='lines',
        name='EMA',
        line=dict(color='orange', dash='dot')
    ))

    # Bollinger Bands
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(df['BB_Upper']):],
        y=df['BB_Upper'],
        mode='lines',
        name='Bollinger Upper',
        line=dict(color='green', dash='dot')
    ))
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(df['BB_Lower']):],
        y=df['BB_Lower'],
        mode='lines',
        name='Bollinger Lower',
        line=dict(color='purple', dash='dot')
    ))

    # Supertrend
    fig.add_trace(go.Scatter(
        x=df['timestamp'][-len(df['Supertrend']):],
        y=df['Supertrend'],
        mode='lines',
        name='Supertrend',
        line=dict(color='teal')
    ))

    # Layout settings
    fig.update_layout(
        title=f"{symbol} Actual vs Predicted Prices with Indicators",
        xaxis_title="Time",
        yaxis_title="Price",
        legend_title="Legend",
        template="plotly_dark"
    )

    # Show interactive plot
    fig.show()

# Parameters
symbols = ["LINKUSDT", "BTCUSDT", "ETHUSDT","ICPUSDT","CAKEUSDT","BNBUSDT","BGBUSDT","SUIUSDT"]  # Add more symbols as needed
interval = "4h"
time_step = 60
leverage = 10
margin = 100  # Example margin value

def process_symbol(symbol):
    model_path = f"{symbol.lower()}_model.h5"
    data_path = f"{symbol.lower()}_data.csv"

    # Fetch historical data
    end_time = str(int(time.time() * 1000))
    start_time = str(int((time.time() - (1460 * 24 * 60 * 60)) * 1000))

    if os.path.exists(data_path):
        df = pd.read_csv(data_path, parse_dates=['timestamp'])
        # Handle missing 'high' or 'low' columns in the saved file
        if 'high' not in df.columns or 'low' not in df.columns:
            print(f"'high' or 'low' columns missing in the CSV file for {symbol}. Filling with 'close' values.")
            df['high'] = df['close']
            df['low'] = df['close']
        print(f"Loaded existing data for {symbol}.")
    else:
        df = fetch_historical_data(symbol, interval, start_time, end_time)
        if df is not None:
            df.to_csv(data_path, index=False)
            print(f"Fetched and saved new data for {symbol}.")

    if df is not None:
        X, Y, scaler, original_df = preprocess_data(df, time_step)

        # Train/test split
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        Y_train, Y_test = Y[:train_size], Y[train_size:]

        # Load or build model
        if os.path.exists(model_path):
            model = load_model(model_path)
            print(f"Loaded existing model for {symbol}.")
        else:
            model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
            model.fit(X_train, Y_train, epochs=50, batch_size=32, verbose=1)
            model.save(model_path)
            print(f"Model trained and saved for {symbol}.")

        # Predict
        predictions = model.predict(X_test)

        # Scale back predictions and test prices to original scale
        actual_prices = scaler.inverse_transform(
            np.concatenate([Y_test.reshape(-1, 1), np.zeros((len(Y_test), 8))], axis=1)
        )[:, 0]
        predicted_prices = scaler.inverse_transform(
            np.concatenate([predictions.reshape(-1, 1), np.zeros((len(predictions), 8))], axis=1)
        )[:, 0]

        # Current price from historical data
        current_price = original_df['close'].iloc[-1]

        # Generate actionable trade signals
        trade_signals = get_trade_signals(predicted_prices, actual_prices, current_price, leverage, margin)

        # Print actionable trade signals
        print(f"Actionable Trade Signals for {symbol}:")
        for signal in trade_signals:
            print(signal)

        # Plot the actual vs predicted prices with indicators
        plot_interactive_prices(symbol, actual_prices, predicted_prices, original_df)

    else:
        print(f"Data could not be fetched or loaded for {symbol}.")

# Process each symbol
for symbol in symbols:
    process_symbol(symbol)
