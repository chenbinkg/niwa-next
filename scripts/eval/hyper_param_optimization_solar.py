import xarray as xr
import pandas as pd
import numpy as np
# from darts.models import  TFTModel
from darts.dataprocessing.transformers import Scaler
import torch
import glob
torch.set_float32_matmul_precision('medium')
import json
import argparse
import pathlib
import sys
import datetime
import os
import matplotlib.pyplot as plt
import optuna
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_contour,
    plot_param_importances,
)
from optuna.integration import PyTorchLightningPruningCallback
sys.path.append('..')
from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import save_scaler_model, load_scaler_model, save_json, wrap_up_model_config_json
from next_research.utils.evaluate import run_historical_forecast, generate_prediction_results
from next_research.utils.evaluate import save_prediction_results, save_metrics, run_prediction
from next_research.utils.find_nearest import find_adj_station
from next_research.utils.utilities import get_alt

class OptimizeSolar:

    def __init__(self, loc, varname, model, experiment=None, use_circulation=True):
        self.loc = loc
        self.varname = varname
        self.model = model
        self.experiment = experiment
        self.use_circulation = use_circulation

    def generate_mos(self, loc, varname):
        '''
        Generate mos prediction based on location (must have observation)
        '''
        nextdata = NextData(loc = loc, varname = varname)
        nextdata.load_obs(imputed = True)

        # instantiate models
        model_nwp = Model(varname = varname, loc = loc, model = 'nwp')
        model_climo =  Model(varname = varname, loc = loc, model = 'climatology')
        model_mos = Model(varname = varname, loc = loc, model = 'mos')

        # fit them 
        model_climo.model.fit()
        model_nwp.model.fit(latest_forecast=False)
        model_mos.model.load_model()

        observations = nextdata.site_observations

        # Generate Climatology and NWP predictions for the obersvation period
        predictions_climo = model_climo.model.predict(observations)
        predictions_nwp = model_nwp.model.predict(observations)

        # Make sure that all the timesteps of the predictors are the same. 
        predictions_climo, predictions_nwp, observations = xr.align(
            predictions_climo, 
            predictions_nwp, 
            observations
            )

        # generate mos-corrected forecast from the mos model.
        mos_predictors = xr.merge([predictions_climo, predictions_nwp])
        mos = model_mos.model.predict(mos_predictors)
        return mos, predictions_climo, observations

    def dataprep(self):
        '''
        prep data
        '''
        # 500_850hpa atmospheric circulation predictors
        # parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        if self.experiment == "CirculationParamRH":
            parameters = ["std_lev_rh"]
        elif self.experiment == "CirculationParamRHTemp":
            parameters = ["std_lev_rh", "std_lev_temp"]
        elif self.experiment == "CirculationParamTemp":
            parameters = ["std_lev_temp"]
        elif self.experiment == "CirculationParamWind":
            parameters = ["std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        elif self.experiment == "CirculationParamAll":
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        else:
            parameters = ["std_lev_rh", "std_lev_temp"]

        spatial_feats = []
        for param in parameters:
            nxt = NextData(loc = self.loc, varname = param)
            nxt.extract_nzra_feature()
            spatial_feats.append(nxt.extracted_features)
        extracted_500_850hpa = xr.merge(spatial_feats)

        # data preparation
        # generate mos for the target site
        mos, predictions_climo, observations = self.generate_mos(self.loc, self.varname)

        # declare and generate the series and covariates
        nextdata = NextData(loc = self.loc, varname = self.varname)
        past_covariates = nextdata.generate_past_covariates_from_obs()
        future_covariates = xr.merge(
            [
                mos, 
                predictions_climo,
                # mos_future
            ]
        )

        # check if to use circulation data as future covariates
        if self.use_circulation:
            future_covariates = xr.merge([future_covariates, extracted_500_850hpa])
        
    #     future_covariates = xr.merge([predictions_nwp[f'{varname}_{loc}'], predictions_climo])

        # drop nan past covariates: obs sites which has shorter time span in collecting obs
        loc_list = [
            5535, 17067, 23872, 25643, 3925, 24945, 24120, 26117, 37852, 
            21938, 17838, 2006, 15876, 21963, 26381, 15752
            ]
        null_counts = past_covariates.to_dataframe().isnull().sum().sort_values()
        null_vars = null_counts[null_counts>0].index.tolist()
        non_null_vars = null_counts[null_counts==0].index.tolist()
        non_select_vars = [e for e in non_null_vars if int(e.split("_")[0]) not in loc_list]
        past_covariates = past_covariates.drop_vars(null_vars)
        past_covariates = past_covariates.drop_vars(non_select_vars)

        series = observations
        # make sure the time aligns
        future_covariates, series, past_covariates = xr.align(
            future_covariates, 
            series, 
            past_covariates
        )

        # Define a training/testing split
        if self.use_circulation:
            training_start = pd.to_datetime('2017-01-01') # limit due to missing data before 2017
            training_split = pd.to_datetime('2018-04-01') # 2018-01-01 (original 5 months validation)
        else:
            training_start = None
            training_split = pd.to_datetime('2018-01-01') # 2018-01-01 (original 5 months validation)
        validation_split = pd.to_datetime('2018-06-01') # no change

        X_train = future_covariates.sel( time = slice(training_start, training_split))
        y_train = series.sel( time = slice(training_start, training_split))
        z_train = past_covariates.sel( time = slice(training_start, training_split))

        X_val = future_covariates.sel(time = slice(training_split + pd.Timedelta(24, 'H'), validation_split))
        y_val = series.sel(time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))
        z_val = past_covariates.sel( time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))

        X_test = future_covariates.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
        y_test = series.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
        z_test = past_covariates.sel( time = slice(validation_split + pd.Timedelta(24, 'H'), None))
        

        # create scaler models
        self.X_scaler= Scaler()
        self.y_scaler=Scaler()
        self.z_scaler=Scaler()
        
        # fit scaler models
        self.X_train_scaled = self.X_scaler.fit_transform(convert_to_timeseries(X_train))
        self.y_train_scaled = self.y_scaler.fit_transform(convert_to_timeseries(y_train))
        self.z_train_scaled = self.z_scaler.fit_transform(convert_to_timeseries(z_train))

        # perform scaler transform
        self.X_val_scaled = self.X_scaler.transform(convert_to_timeseries(X_val))
        self.X_test_scaled = self.X_scaler.transform(convert_to_timeseries(X_test))
        
        self.y_val_scaled = self.y_scaler.transform(convert_to_timeseries(y_val))
        self.y_test_scaled = self.y_scaler.transform(convert_to_timeseries(y_test))

        self.z_val_scaled = self.z_scaler.transform(convert_to_timeseries(z_val))
        self.z_test_scaled = self.z_scaler.transform(convert_to_timeseries(z_test))

        return 

    def train(self, trial_model_param):
        # call model
        train_model = Model(varname = self.varname, loc=self.loc, model=self.model, experiment=self.experiment)

        # modify model param by trial value
        model_params = train_model.model.model_params
        for key, value in trial_model_param.items():
            model_params[key] = value
        self.model_params = model_params

        train_model.model.fit(
            series = self.y_train_scaled,
            future_covariates = self.X_train_scaled,
            val_series = self.y_val_scaled,
            val_future_covariates = self.X_val_scaled,
            past_covariates = self.z_train_scaled,
            val_past_covariates = self.z_val_scaled,
            model_params = model_params,
            GPU = True, # if you have access to a GPU
            #params = {...}, # you can add your own parameter dictionary here. It needs to have all the minimum requirements for the model though
        )

        # load model from checkpoint for best performance
        workd_dir = str(train_model.model.model_params["work_dir"])
        self.model_name = train_model.model.model_params['model_name']
        self.model_folder = train_model.model.model_folder
        train_model.model.load_model(mpath=workd_dir, model_name=self.model_name)
        print("loaded trained model checkpoint ", workd_dir)
        return train_model.model.fitted_model

    def objective(self, trial):
        callback = [PyTorchLightningPruningCallback(trial, monitor="val_loss")]

        # set input_chunk_length, between 1 and 5 half-days
        days_in = trial.suggest_int("half_days_in", 1, 5)
        # input time_step is 10min, 6 tim_steps per hour, 24hours per day
        in_len = int(days_in/2 * 6 * 24)

        # # set out_len, between 1 and 13 days (it has to be strictly shorter than in_len).
        # days_out = trial.suggest_int("days_out", 1, days_in - 1)
        # out_len = days_out * DAY_DURATION

        # Other hyperparameters
        hidden_size = trial.suggest_int("hidden_size", 32, 512, 32)
        batch_size = trial.suggest_int("batch_size", 50, 800, 100)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 5e-5, 1e-3, log=True)

        trial_model_param = {
        'input_chunk_length': in_len,
        'hidden_size': hidden_size,
        'dropout': dropout,
        'batch_size': batch_size,
        'optimizer_kwargs': {"lr": float(lr)}
        }

        # build and train the TCN model with these hyper-parameters:
        model = self.train(
            trial_model_param=trial_model_param
        )
        # determine number of samples
        if "likelihood" in self.model_params:
            num_samples = 100
            quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
        else:
            num_samples = 1
            quantiles = []
        # Evaluate how good it is on the validation set
        pred = run_prediction(
            model, 
            series = self.y_val_scaled, 
            cov_past = self.z_val_scaled, 
            cov_future = self.X_val_scaled, 
            forecast_horizon = self.model_params["output_chunk_length"], 
            input_chunk_length = in_len,
            output_chunk_length = self.model_params["output_chunk_length"],
            stride=self.model_params["output_chunk_length"],
            num_samples=num_samples
        )

        results, metrics_scores = generate_prediction_results(
            pred, 
            self.y_scaler, 
            self.y_val_scaled, 
            self.X_scaler, 
            self.X_val_scaled,
            quantiles = quantiles
        )

        rmse_score = metrics_scores["rmse_mean"]
        print(f"rmse_score: {rmse_score}")
        return rmse_score

    def print_callback(self, study, trial):
        print(f"Current value: {trial.value}, Current params: {trial.params}")
        print(f"Best value: {study.best_value}, Best params: {study.best_trial.params}")

    def run_optimization(self):
        '''
        perform optuna optimization
        '''
        self.dataprep()
        study = optuna.create_study(direction="minimize")

        timeout_secs = 10800 #3hours
        study.optimize(self.objective, timeout=timeout_secs, callbacks=[self.print_callback])

        
        param_impt_fig = os.path.join(self.model_folder, f"{self.model_name}_param_importance.png")
        plot_param_importances(study)
        plt.savefig(param_impt_fig, bbox_inches='tight')
        plt.close()

        opt_hist_fig = os.path.join(self.model_folder, f"{self.model_name}_opt_history.png")
        plot_optimization_history(study)
        plt.savefig(opt_hist_fig, bbox_inches='tight')
        plt.close()

        # We could also have used a command as follows to limit the number of trials instead:
        # study.optimize(objective, n_trials=100, callbacks=[print_callback])

        # Finally, print the best value and best hyperparameters:
        print(f"Best value: {study.best_value}, Best params: {study.best_trial.params}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-model",
        type=str,
        help="Type of model to train.",
    )

    parser.add_argument(
        "-loc",
        type=str,
        help="Which agent number to train for"
    )

    parser.add_argument(
        "-varname",
        type=str,
        help="Which variable to train"
    )

    parser.add_argument(
        "-experiment",
        type=str,
        help="Experiment name, no space"
    )

    parser.add_argument(
        "-circulation",
        type=str,
        help="True or False"
    )
    args = parser.parse_args()
    model = args.model
    loc = args.loc
    varname = args.varname
    if args.experiment.lower() == "none":
        experiment = None
        print("No experiment, use standard model!")
    else:
        experiment = args.experiment
    circulation = eval(args.circulation)
    optimizer = OptimizeSolar(
        loc=loc, 
        varname=varname, 
        model=model,
        experiment=experiment, 
        use_circulation=circulation
        )
    optimizer.run_optimization()