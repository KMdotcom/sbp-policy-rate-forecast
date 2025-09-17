import pandas
import matplotlib.pyplot as plot
from pmdarima import auto_arima
from pathlib import Path



data = pandas.read_csv('data_series.csv') # Read date and value columns (that is all we need for now)


data = data[['Observation Date', 'Observation Value']]


data['Observation Date'] = pandas.to_datetime(data['Observation Date'], format='%d-%b-%Y') #processible date


data = data.sort_values('Observation Date') # chronological order


data.set_index('Observation Date', inplace=True) #date is index 

# The series we’ll model
time_series = data['Observation Value']



forecast_steps = 10 # Number of steps to forecast

# Automatically find the best ARIMA model based on AIC
model = auto_arima(
    time_series,
    start_p=0, start_q=0,        # starting AR and MA terms
    max_p=2, max_q=2,            # max AR and MA terms to try
    d=1,                         # differencing order
    seasonal=False,              # no seasonal component (too less data)
    max_order=3,                 # limit complexity
    information_criterion='aic', # choose model with lowest AIC
    stepwise=True,               
    suppress_warnings=True       
)


predicted_values = model.predict(n_periods=forecast_steps) 

# Create a date range for future predictions
last_date = data.index[-1]
future_dates = pandas.date_range(
    start=last_date + pandas.DateOffset(months=1),
    periods=forecast_steps,
    freq='MS'
)


plot.figure(figsize=(12, 6)) #final step: plotting


plot.plot(data.index, time_series, label='Historical Data') # Data on which model is trained


plot.plot(future_dates, predicted_values,
         label=f'Forecast (Next {forecast_steps} months)',
         linestyle='--', color='red')  # forecasted data

plot.title("SBP Policy Rate Forecast")
plot.xlabel("Date")
plot.ylabel("Rate (%)")
plot.grid(True)
plot.legend()
plot.tight_layout()
#plot.show()  #graph

Path("results").mkdir(parents=True, exist_ok=True)
plot.savefig("results/forecast.png", dpi=150)
plot.close()

#results
print("Chosen ARIMA Order:", model.order)
print("Model Coefficients:\n", model.arima_res_.params)
print("AIC:", model.aic())
print("BIC:", model.bic())
