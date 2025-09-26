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

class OptimizeWind:

    def __init__(self, loc, varname, model, experiment=None, use_circulation=True):
        self.loc = loc
        self.varname = varname
        self.model = model
        self.experiment = experiment
        self.use_circulation = use_circulation

    def generate_mos(self, loc, varname):
        # data preparation
        uwind = NextData(loc = loc, varname = 'sfc_zonal_wind')
        vwind = NextData(loc = loc, varname = 'sfc_merid_wind')
        srad = NextData(loc = loc, varname = 'mean_sfc_dw_sw_flux')

        uwind.load_obs(imputed = True)
        vwind.load_obs(imputed = True)
        srad.load_obs(imputed = True)

        lat, lon, height = uwind.get_site_info()

        # instantiate models for u
        model_nwp_u = Model(varname = 'sfc_zonal_wind', loc =loc, model = 'nwp')
        model_climo_u =  Model(varname = 'sfc_zonal_wind', loc =loc, model = 'climatology')
        model_mos_u = Model(varname = 'sfc_zonal_wind', loc = loc, model = 'mos')

        # instantiate models for v
        model_nwp_v = Model(varname = 'sfc_merid_wind', loc =loc, model = 'nwp')
        model_climo_v =  Model(varname = 'sfc_merid_wind', loc =loc, model = 'climatology')
        model_mos_v = Model(varname = 'sfc_merid_wind', loc = loc, model = 'mos')

        # fit them 
        model_climo_u.model.fit()
        model_nwp_u.model.fit(latest_forecast=False)
        model_mos_u.model.load_model()

        model_climo_v.model.fit()
        model_nwp_v.model.fit(latest_forecast=False)
        model_mos_v.model.load_model()

        observations_u = uwind.site_observations
        observations_v = vwind.site_observations
        observations_srad = srad.site_observations

        # Generate Climatology and NWP predictions for the obersvation period
        predictions_climo_u = model_climo_u.model.predict(observations_u)
        predictions_nwp_u = model_nwp_u.model.predict(observations_u)

        # Make sure that all the timesteps of the predictors are the same. 
        predictions_climo_u, predictions_nwp_u, observations_u = xr.align(
            predictions_climo_u, 
            predictions_nwp_u, 
            observations_u
            )

        # generate mos-corrected forecast from the mos model.
        mos_predictors_u = xr.merge([predictions_climo_u, predictions_nwp_u])
        mos_u = model_mos_u.model.predict(mos_predictors_u)

        ## V
        # Generate Climatology and NWP predictions for the obersvation period
        predictions_climo_v = model_climo_v.model.predict(observations_v)
        predictions_nwp_v = model_nwp_v.model.predict(observations_v)

        # Make sure that all the timesteps of the predictors are the same. 
        predictions_climo_v, predictions_nwp_v, observations_v = xr.align(
            predictions_climo_v, 
            predictions_nwp_v, 
            observations_v
        )

        # generate mos-corrected forecast from the mos model.
        mos_predictors_v = xr.merge(
            [
                predictions_climo_v, 
                predictions_nwp_v
            ]
        )
        mos_v = model_mos_v.model.predict(mos_predictors_v)
        return mos_u, predictions_climo_u, observations_u, mos_v, predictions_climo_v, observations_v, observations_srad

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
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]

        spatial_feats = []
        for param in parameters:
            nxt = NextData(loc = self.loc, varname = param)
            nxt.extract_nzra_feature()
            spatial_feats.append(nxt.extracted_features)
        extracted_500_850hpa = xr.merge(spatial_feats)
        lat, lon, height = nxt.get_site_info()

        # generate mos for the target site
        mos_u, predictions_climo_u, \
        observations_u, mos_v, \
        predictions_climo_v, observations_v,\
        observations_srad = self.generate_mos(self.loc, self.varname)

        # declare and generate the series and covariates
        past_covariates = xr.merge(
            [
                observations_u, 
                observations_v, 
                observations_srad
            ]
        )
        future_covariates = xr.merge(
            [
                np.sqrt(mos_u**2 + mos_v**2), 
                np.sqrt(predictions_climo_u**2 + predictions_climo_v**2)
            ]
        )

        # check if to use circulation data as future covariates
        if self.use_circulation:
            future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

        # future_covariates = xr.merge([predictions_nwp[f'{varname}_{loc}'], predictions_climo])
        series = np.sqrt(
            observations_u.sfc_zonal_wind**2 + observations_v.sfc_merid_wind**2
            ).to_dataset(name = 'sfc_windspeed')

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
        validation_split = pd.to_datetime('2018-06-01') # 2018-06-01 until 2019-03-01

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
        self.y_train_scaled = self.y_scaler.fit_transform(convert_to_timeseries(y_train)).with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
        self.z_train_scaled = self.z_scaler.fit_transform(convert_to_timeseries(z_train))

        # perform scaler transform
        self.X_val_scaled = self.X_scaler.transform(convert_to_timeseries(X_val))
        self.X_test_scaled = self.X_scaler.transform(convert_to_timeseries(X_test))

        self.y_val_scaled = self.y_scaler.transform(convert_to_timeseries(y_val)).with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
        self.y_test_scaled = self.y_scaler.transform(convert_to_timeseries(y_test)).with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )

        self.z_val_scaled = self.z_scaler.transform(convert_to_timeseries(z_val))
        self.z_test_scaled = self.z_scaler.transform(convert_to_timeseries(z_test))

        return 

    def train(self, trial_model_param):
        # slurm_id = os.environ["SLURM_JOB_ID"]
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

        # search for existence of model already trained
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
        num_encoder_layers = trial.suggest_int("num_encoder_layers", 1, 5, 1)
        num_decoder_layers = trial.suggest_int("num_decoder_layers", 1, 5, 1)
        decoder_output_dim = trial.suggest_int("decoder_output_dim", 4, 72, 4)
        temporal_width_past = trial.suggest_int("temporal_width_past", 2, 16, 2)
        temporal_width_future = trial.suggest_int("temporal_width_future", 2, 16, 2)
        temporal_decoder_hidden = trial.suggest_int("temporal_decoder_hidden", 8, 128, 8)
        # use_layer_norm = trial.suggest_categorical("use_layer_norm", [False, True])
        batch_size = trial.suggest_int("batch_size", 30, 200, 20)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 5e-5, 1e-3, log=True)

        trial_model_param = {
        'input_chunk_length': in_len,
        'hidden_size': hidden_size,
        'num_encoder_layers': num_encoder_layers,
        'num_decoder_layers': num_decoder_layers,
        'decoder_output_dim': decoder_output_dim,
        'temporal_width_past': temporal_width_past,
        'dropout': dropout,
        'temporal_width_future': temporal_width_future,
        'temporal_decoder_hidden': temporal_decoder_hidden,
        # 'use_layer_norm': use_layer_norm,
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
            quantiles = quantiles,
            normalizer = 1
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
    optimizer = OptimizeWind(
        loc=loc, 
        varname=varname, 
        model=model,
        experiment=experiment, 
        use_circulation=circulation
        )
    optimizer.run_optimization()