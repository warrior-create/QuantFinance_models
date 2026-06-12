import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import itertools
import warnings
from pylab import rcParams

warnings.filterwarnings('ignore')
plt.style.use('fivethirtyeight')
import matplotlib
matplotlib.rcParams['axes.labelsize']=14
matplotlib.rcParams['xtick.labelsize']=12
matplotlib.rcParams['ytick.labelsize']=12


dta = pd.read_excel("data.xlsx")
# print(dta)


cols_to_drop = ['Daily / Cumulative','Indicator','Event','City','Region']
dta.drop(cols_to_drop,axis=1,inplace=True)
dta['Date']=pd.to_datetime(dta['Date'])
dta=dta.sort_values('Date')

print("Missing values summary:\n",dta.isnull().sum())

dta.set_index('Date',inplace=True)
print("\nData loaded and preprocessed. Date range:")
print(f"From: {dta.index.min().date()} To: {dta.index.max().date()}")

y = dta['Cases (person)'].resample('MS').mean()

print("\nSample of monthly average cases:")
print(y.head())

y.plot(figsize=(15,6),title='Monthly Average of COVID-19 Cases')
plt.ylabel('Average Daily Cases per Month')
plt.show()


p=d=q=range(0,2)
pdq=list(itertools.product(p,d,q))
seasonal_pdq=[(x[0],x[1],x[2],12) for x in pdq]

best_aic=np.inf
best_pdq=None
best_seasonal_pdq=None
best_model=None

print("\n--- Starting Grid Search for best SARIMAX parameters ---")
for param in pdq:
    for param_seasonal in seasonal_pdq:
        try:
            mod = sm.tsa.statespace.SARIMAX(y,
                        order=param,
                        seasonal_order=param_seasonal,
                        enforce_stationarity=False,
                        enforce_invertibility=False)
            results = mod.fit(disp=False)
            if results.aic < best_aic:
                best_aic=results.aic
                best_pdq=param
                best_seasonal_pdq=param_seasonal
                best_model=results
        except:
            continue

print(f"\nBest SARIMAX Model Found:\nARIMA{best_pdq}x{best_seasonal_pdq}12 - AIC:{best_aic:.2f}")


final_model = sm.tsa.statespace.SARIMAX(y,
                order=best_pdq,
                seasonal_order=best_seasonal_pdq,
                enforce_stationarity=False,
                enforce_invertibility=False)

final_results = final_model.fit(disp=False)

print("\n--- Model Summary ---")
print(final_results.summary().tables[1])

pred_start_date = y.index[-12]
prediction = final_results.get_prediction(start=pd.to_datetime(pred_start_date), dynamic=False)
prediction_ci = prediction.conf_int()

n_steps = 24
forecast = final_results.get_forecast(steps=n_steps)
forecast_ci = forecast.conf_int()


ax=y.plot(label='Observed',figsize=(20,10))
prediction.predicted_mean.plot(ax=ax,label='In-sample Forecast',alpha=.7)
ax.fill_between(prediction_ci.index,
                prediction_ci.iloc[:,0],
                prediction_ci.iloc[:,1],
                color='k',alpha=.2,label='In-sample Confidence Interval')
forecast.predicted_mean.plot(ax=ax,label='Future Forecast')
ax.fill_between(forecast_ci.index,
                forecast_ci.iloc[:,0],
                forecast_ci.iloc[:,1],
                color='k',alpha=.25,label='Future Confidence Interval')

ax.set_xlabel('Date')
ax.set_ylabel('Average Daily Cases')
plt.title('COVID-19 Cases: Observed, In-sample, and Future Forecast')
plt.legend(loc='upper left')
plt.show()


y_truth = y[pred_start_date:]
y_hat = prediction.predicted_mean
mse = ((y_hat - y_truth)**2).mean()
rmse = np.sqrt(mse)
print(f'\nThe Root Mean Squared Error (RMSE) of the in-sample forecast is: {rmse:.2f}')
