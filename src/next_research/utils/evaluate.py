import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import time
import glob
from darts.metrics import mse, mape, rmse, r2_score
from darts import TimeSeries, concatenate

from next_research.utils.data_procesing import convert_to_timeseries


def generate_hindcast(model,t, y_test, X_test, number_ens_members = 100):
    
    y_test = convert_to_timeseries(y_test)
    X_test = convert_to_timeseries(X_test)

    srs_pred = model.predict(
        n = 72,
        series = y_test,
        future_covariates = X_test,
        num_samples = number_ens_members
    )
    
    ds_preds = generate_leadtime(srs_pred.data_array().to_dataset(name = 'next'))
    ds_obs = generate_leadtime(y_test)
    
    return ds_preds, ds_obs

    
def generate_leadtime(ds):
    
    t0 = ds.time.values[0]

    # Calculate the Timedelta objects
    timedelta = [pd.Timedelta(t - t0, unit='hours') for t in ds.time.values]

    # Define a Timedelta representing one hour
    one_hour = pd.Timedelta(hours=1)

    # Convert Timedeltas to floats representing hours
    lead_time_hours = [td / one_hour for td in timedelta]
    
    ds = ds.assign_coords({'init':t0}).expand_dims('init')
    
    ds = ds.assign_coords(lead = ('time', lead_time_hours)).swap_dims({'time':'lead_time'}).drop('time')
    
    if "sample" in list(ds.dims):
    
        ds = ds.rename({'sample':'member'})

        if len(ds.member.values) == 1:
            ds = ds.isel(member = 0)
            
    # Assign attributes for climpred
    ds.lead.attrs['units'] = 'hours'
    return ds


def run_historical_forecast(model, series, cov_past, cov_future, forecast_horizon):
    '''
    Historical Forecast, stride is not specified so assume seamless forecast
    all inputs are xarray, assum scaling has already been applied
    '''
    series = convert_to_timeseries(series)
    cov_past = convert_to_timeseries(cov_past)
    cov_future = convert_to_timeseries(cov_future)

    pred = model.historical_forecasts(
        series = series,
        past_covariates = cov_past,
        future_covariates = cov_future,
        forecast_horizon = forecast_horizon,
        num_samples = 500,
        retrain = False,
        verbose = False)
    return pred


def generate_prediction_results(
    pred, 
    y_scaler, 
    actual_scaled, 
    nwp_scaler, 
    nwp_scaled, 
    quantiles=[0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95], 
    normalizer=0.0006
    ):
    '''
    Generate quantile predictions & metrics
    Concatenate with actual and forecasts
    Calculate rmse scores
    actual and predict needs to de-normalized
    '''
    metrics_scores = {}
    actual = y_scaler.inverse_transform(actual_scaled)*normalizer
    # filter out zero valued actual for MAPE calculation
    actual_df = actual.pd_dataframe()
    actual_filtered = actual_df[actual_df[actual.columns[0]]>0]
    actual_ts = TimeSeries.from_dataframe(actual_filtered, freq='10T')
#     mape_scores = []
    # get mean forecasts
    mean_forecast = pred.mean()
    mean_forecast = mean_forecast.with_columns_renamed(
        mean_forecast.columns[0], 
        mean_forecast.columns[0]+"_avg"
        )
    mean_forecast = y_scaler.inverse_transform(mean_forecast)*normalizer
    rmse_score = rmse(actual, mean_forecast, intersect=True)
    metrics_scores["rmse_mean"] = rmse_score
    r2 = r2_score(actual, mean_forecast, intersect=True)
    metrics_scores["r2_mean"] = r2
    mape_score = mape(actual_ts, mean_forecast, intersect=True)
    metrics_scores["mape_mean"] = mape_score
    if len(quantiles)>0:
        # run quantile prediction
        q_pred_list = []
        for q in quantiles:
            ts_tpred_q = pred.quantile_timeseries(float(q))
            ts_pred_q = y_scaler.inverse_transform(ts_tpred_q)*normalizer
            # Compute evaluation metrics
    #         mape_score = mape(actual, ts_pred_q, intersect=True)
            q_pred_list.append(ts_pred_q)
            # if q == 0.5:
            #     rmse_score = rmse(actual, ts_pred_q, intersect=True)
            #     header = "Q" + format(int(q * 100), "02d")
            #     metrics_scores["rmse_"+header] = rmse_score
            #     r2 = r2_score(actual, ts_pred_q, intersect=True)
            #     metrics_scores["r2_"+header] = r2
            #     mape_score = mape(actual_ts, ts_pred_q, intersect=True)
            #     metrics_scores["mape_"+header] = mape_score
    #         mape_scores.append(mape_score)
        # concatenate all quantile predictions
        q_preds = concatenate(q_pred_list, axis=1)
    else:
        # for models with no likelihood parameter specified, i.e deterministic
        q_preds = pred
    actual = actual.slice_intersect(q_preds)
    # print("actual data column: ", actual.columns)
    # handle forecasts
    forecasts = nwp_scaler.inverse_transform(nwp_scaled)
    forecasts = forecasts.slice_intersect(q_preds)
    # concatenate actual, predictions and forecasts
    results = concatenate(
        [actual, mean_forecast, q_preds, forecasts], 
        axis=1, 
        ignore_static_covariates=True
        )
    # print("eval result columns: ", results.columns)
    # generate metrics for benchmarking
    for col in ["mos", "climatology"]:
        if col in forecasts.columns:
            rmse_score = rmse(actual, forecasts[col], intersect=True)
            r2 = r2_score(actual, forecasts[col], intersect=True)
            mape_score = mape(actual_ts, forecasts[col], intersect=True)
            metrics_scores["rmse_"+col] = rmse_score
            metrics_scores["r2_"+col] = r2
            metrics_scores["mape_"+col] = mape_score
    return results, metrics_scores


def save_prediction_results(results, file_path):
    '''
    Generate prediction results, input data type is TimeSeries objects
    '''
    # concatenate with actual observation
    df_preds = results.pd_dataframe()
    df_preds.to_csv(file_path)
    return 


def save_metrics(
    loc, 
    varname, 
    model, 
    experiment,
    model_params, 
    metrics_scores, 
    file_path
    ):
    '''
    Save model metrics
    '''
    model_params_copy = model_params.copy()
    # if "log_tensorboard" in model_params_copy.keys():
    #     del model_params_copy["log_tensorboard"]
    # if "work_dir" in model_params_copy.keys():
    #     del model_params_copy["work_dir"]
    # if "likelihood" in model_params_copy.keys():
    #     del model_params_copy["likelihood"]
    if "model_name" in model_params_copy.keys():
        model_name = model_params_copy["model_name"]
        del model_params_copy["model_name"]
    else:
        model_name = "unknown"
    curr_time = time.strftime("%y-%m-%d %H:%M:%S", time.localtime())
    model_info = {
        "model_name": model_name, 
        "curr_time": curr_time,
        "varname": varname,
        "loc": loc,
        "model": model,
        "experiment": experiment
        }
    df_metrics_new = pd.DataFrame(index=[0], 
                              data={**model_info, **metrics_scores, **model_params_copy})
    file_exist = glob.glob(file_path)
    if len(file_exist)>0:
        df_metrics = pd.read_csv(file_path)
        df_metrics = pd.concat([df_metrics, df_metrics_new], axis=0)
    else:
        df_metrics = df_metrics_new
    df_metrics.to_csv(file_path, index=False)
    return


def generate_plots():
    pass


def run_prediction(
        model, 
        series, 
        cov_past, 
        cov_future, 
        forecast_horizon, 
        input_chunk_length,
        output_chunk_length,
        stride=36,
        num_samples=100
    ):
    ''' 
    simulated forecast for test data
    run prediction in parallel manner to speed up historical forecasts
    '''
    df_preds = pd.DataFrame()
    forecast_horizon = stride # make forecast horizon the same as stride
    end_index = len(series) - input_chunk_length - max(forecast_horizon, output_chunk_length)
    series_list = []
    cov_past_list = []
    cov_future_list = []
    # Iterate through test data and perform prediction one window at a time
    all_time = time.time()
    start_time = time.time()
    for i in np.arange(0, end_index, stride):
        past_end = i + input_chunk_length
        future_start = i + input_chunk_length
        future_end = future_start + max(forecast_horizon, output_chunk_length)
        series_list.append(series[i:past_end])
        cov_past_list.append(cov_past[i:past_end])
        cov_future_list.append(cov_future[i:future_end])

    print(f'Data compile time: {time.time() - start_time}')

    start_time = time.time()
    # for models which support future covariate
    pred = model.predict(
        n = forecast_horizon,
        series = series_list,
        num_samples = num_samples,
        past_covariates = cov_past_list,
        future_covariates = cov_future_list,
        verbose = False,
        num_loader_workers = 5
    )
    print(f'Predict time: {time.time() - start_time}')
    pred = [e[0:stride] for e in pred]
    return concatenate(pred)


# def run_hindcast(pred_list):
#     ''' Predict '''
#     stride = 6*6 # 6 hours. from six 10 minute chunks per hour, times 6.
#     intervals= np.arange(144, len(X_test) - 72, stride)

#     preds_list = []
#     mos_list = []

#     obs_list = []
#     persist_list = []

#     for i in intervals[:500]:
#         preds, mos, obs, persist = generate_hindcast(
#             t = i, # index
#             model = loaded_model, # trained model
#             series = X_test, # last 24 hours of observation data
#             nwp = y_test, # last 24 hours and future 12 hours of nwp data
#             number_ens_members = 500, # number of ens members to predict
#             plot = False
#         )
        
#         preds_list.append(preds)
#         mos_list.append(mos)
#         obs_list.append(obs)
#         persist_list.append(persist)

#     preds_hindcasts= xr.concat(preds_list, dim = 'init')
#     mos_hindcasts= xr.concat(mos_list, dim = 'init')
#     obs_hindcasts= xr.concat(obs_list, dim = 'init')
#     return preds_hindcasts, mos_hindcasts, obs_hindcasts


# def plot_results(preds_hindcasts, mos_hindcasts, obs_hindcasts, fig_path):
#     ''' Plots '''
#     fig, ax = plt.subplots(1,2, figsize = (20,5))

#     ax2 = ax[0].twinx()

#     xs.rmse(preds_hindcasts['next'], obs_hindcasts['observations'], dim = 'init').mean('member').plot(ax =ax[0], label = 'nextmean')
#     xs.rmse(mos_hindcasts['nwpmos'], obs_hindcasts['observations'], dim = 'init').plot(ax =ax[0], label = 'nwpmos')

#     xs.pearson_r(preds_hindcasts['next'], obs_hindcasts['observations'], dim = 'init').mean('member').plot(ax =ax2, label = 'nextmean', linestyle = ':')
#     xs.pearson_r(mos_hindcasts['nwpmos'], obs_hindcasts['observations'], dim = 'init').plot(ax =ax2, label = 'nwpmos', linestyle = ':')

#     next_rmse = xs.rmse(preds_hindcasts['next'], obs_hindcasts['observations'], dim=['init', 'lead']).mean('member').values
#     next_corr = xs.pearson_r(preds_hindcasts['next'], obs_hindcasts['observations'], dim=['init', 'lead']).mean('member').values
#     mos_rmse = xs.rmse(mos_hindcasts['nwpmos'], obs_hindcasts['observations']).values
#     mos_corr = xs.pearson_r(mos_hindcasts['nwpmos'], obs_hindcasts['observations']).values

#     ax[0].set_label('RMSE')
#     ax2.set_label('Pearson Correlation')

#     xs.crps_ensemble(obs_hindcasts['observations'], preds_hindcasts['next'], dim=['init']).plot( ax = ax[1])

#     next_crps = xs.crps_ensemble(obs_hindcasts['observations'], preds_hindcasts['next'], dim=['init', 'lead'])

#     ax[0].set_title(f'''
#         Next RMSE, Corr = {next_rmse:.2f}, {next_corr:.2f}
#         MOS RMSE, Corr = {mos_rmse:.2f}, {mos_corr:.2f}
#         '''
#     )
#     ax[1].set_title(f'''
#         Next CRPS = {next_crps:.2f}
#         '''
#                 )
#     plt.savefig(fig_path)


# def run_prediction(self, model):
#     ''' 
#     simulated forecast for test data
#     run prediction in parallel manner
#     '''
#     df_preds = pd.DataFrame()
#     end_index = len(self.train_data.ts_test) - model.input_chunk_length
#     target_ts = []
#     cov_ts_past = []
#     cov_ts_future = []
#     # Iterate through test data and perform prediction one window at a time
#     all_time = time.time()
#     start_time = time.time()
#     for i in np.arange(0, end_index, self.forecast_horizon):
#         past_end = i+model.input_chunk_length
#         future_start = i+model.input_chunk_length
#         future_end = future_start+self.forecast_horizon
#         target_ts.append(self.train_data.ts_test[i:past_end])
#         if self.train_data.cov_test_past is not None:
#             cov_ts_past.append(self.train_data.cov_test_past[i:past_end])
#         if self.train_data.cov_test_future is not None:
#             cov_ts_future.append(self.train_data.cov_test_future[future_start:future_end])

#     print(f'Data compile time: {time.time() - start_time}')
#     start_time = time.time()
#     if self.train_data.cov_test_future is None:
#         # for models which do not support future covariate
#         pred = self.model.predict(
#             n=self.forecast_horizon,
#             series=target_ts,
#             num_samples=model.num_samples,
#             past_covariates=cov_ts_past,
#             verbose=False,
#             num_loader_workers=2
#         )
#     else: 
#         # for models which support future covariate
#         pred = self.model.predict(
#             n=self.forecast_horizon,
#             series=target_ts,
#             num_samples=model.num_samples,
#             past_covariates=cov_ts_past,
#             future_covariates=cov_ts_future,
#             verbose=False,
#             num_loader_workers=2
#         )
#     print(f'Predict time: {time.time() - start_time}')
#     start_time = time.time()
#     pred_list = []
#     for i in range(0, len(pred)):
#         # run quantile prediction
#         q_pred_list = []
#         for q in self.quantiles:
#             ts_tpred_q = pred[i].quantile_timeseries(float(q))
#             ts_pred_q = self.train_data.scaler_target.inverse_transform(ts_tpred_q)
#             q_pred_list.append(ts_pred_q)
#         # concatenate all quantile predictions
#         q_preds = concatenate(q_pred_list, axis=1)
#         pred_list.append(q_preds)
#     # concatenate all predictions in time axis
#     preds = concatenate(pred_list, axis=0)
#     # concatenate with actual observation
#     df_preds = preds.pd_dataframe()
#     ts_test = self.train_data.scaler_target.inverse_transform(self.train_data.ts_test)
#     df_preds = ts_test.pd_dataframe().join(df_preds, how="left")
#     print(f'Quantile predict time: {time.time() - start_time}')
#     return df_preds



