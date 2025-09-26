import xarray as xr
import pandas as pd
import numpy as np
# from darts.models import  TFTModel
from darts.dataprocessing.transformers import Scaler
import torch
import yaml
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
from darts.dataprocessing.transformers import Scaler, MissingValuesFiller
sys.path.append('..')
from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import save_scaler_model, load_scaler_model, save_json, wrap_up_model_config_json
from next_research.utils.evaluate import run_historical_forecast, generate_prediction_results
from next_research.utils.evaluate import save_prediction_results, save_metrics, run_prediction
from next_research.utils.find_nearest import find_adj_station
from next_research.utils.utilities import get_alt

class OptimizeHyperParameters:

    def __init__(
            self, 
            locs, 
            varname, 
            model, 
            model_type, 
            experiment=None, 
            use_circulation=True, 
            retrain=True,
            use_static_covariate=True,
            use_fullrange_data=False
            ):
        self.varname = varname
        self.model = model
        self.model_type = model_type
        self.experiment = experiment
        self.use_circulation = use_circulation
        self.locs = locs
        self.retrain = retrain
        self.use_static_covariate = use_static_covariate
        self.use_fullrange_data = use_fullrange_data
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent # scripts/ folder
        training_config_file = f"{lib_path}/config/training.yaml"
        #  load data extract configurations
        with open(training_config_file) as f:
            self.config = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        self.root_path = self.config["root_path"]
        self.result_folder = os.path.join(
            self.root_path,
            self.config["result_folder"]
        )
        self.old_sites = self.config["old_sites"]
    
    def data_prep_solar(
            self, 
            loc, 
            varname, 
            use_himawari, 
            extract_method="svd", 
            himawari_bands=["B03", "B09", "B13"],
            svd_n_components=100,
            himawari_as_fc=False
            ):
        '''
        Generate mos prediction based on location (must have observation)
        '''
        past_covariates = None
        nextdata = NextData(loc = loc, varname = varname)
        # check if old site: old sites needs 12hour time shift due to query problem
        if int(loc) in self.old_sites:
            time_shift = True
        else:
            time_shift = False
        nextdata.load_obs(imputed=True, time_shift=time_shift)
        lat, lon, height = nextdata.get_site_info()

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
        future_covariates = xr.merge(
                [
                    mos, 
                    predictions_climo,
                    # mos_future
                ]
            )
        series = observations
        # himawari inclusion
        if use_himawari:
            try:
                model_satellite = Model(varname = varname, loc = loc, model = 'satellite')
                model_satellite.model.fit(
                    latest_obs=False, 
                    extract_method=extract_method,
                    himawari_bands=himawari_bands,
                    svd_n_components=svd_n_components
                    )
                # Generate Satellite predictions for the observation period
                predictions_satellite = model_satellite.model.predict(observations)
                # at this stage satellites are past observation data aligned with ts obs
                
                series, _ = xr.align(series, predictions_satellite)
                # generate sun's altitude
                df_s = series.to_dataframe()
                df_s["sun_alt"] = df_s.index
                df_s["sun_alt"] = df_s["sun_alt"].apply(
                    lambda x: get_alt(lon, lat, x.strftime('%Y/%m/%d %H:%M:%S'))
                    )
                sun_alt = df_s["sun_alt"].to_xarray().to_dataset()
                sun_alt = sun_alt.assign_coords({'time':pd.to_datetime(sun_alt['time'].values)})
                future_covariates = xr.merge([future_covariates, sun_alt])
                print(f"use sun's altitude as future covariates")
                future_covariates, _ = xr.align(future_covariates, predictions_satellite)
                if himawari_as_fc:
                    future_covariates = xr.merge([future_covariates, predictions_satellite])
                    print(f"use himawari feature as future covariates")
                else:
                    past_covariates = predictions_satellite
                    print(f"use himawari feature as past covariates")
            except Exception as e:
                print(f"himawari feature extraction failed: {e}")

        return future_covariates, series, past_covariates

    def data_prep_wind(
            self, 
            loc, 
            varname,
            use_himawari, 
            extract_method="svd", 
            himawari_bands=["B03", "B09", "B13"],
            svd_n_components=100
            ):
        uwind = NextData(loc = loc, varname = 'sfc_zonal_wind')
        vwind = NextData(loc = loc, varname = 'sfc_merid_wind')
        srad = NextData(loc = loc, varname = 'mean_sfc_dw_sw_flux')

        # check if old site: old sites needs 12hour time shift due to query problem
        if int(loc) in self.old_sites:
            time_shift = True
        else:
            time_shift = False
        uwind.load_obs(imputed=True, time_shift=time_shift)
        vwind.load_obs(imputed=True, time_shift=time_shift)
        srad.load_obs(imputed=True, time_shift=time_shift)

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

        # declare and generate the series and covariates
        if varname == "sfc_zonal_wind":
            past_covariates = xr.merge(
                [
                    observations_u, 
                    observations_srad
                ]
            )
            future_covariates = xr.merge(
                [
                    mos_u, 
                    predictions_climo_u
                ]
            )
            series = observations_u.sfc_zonal_wind.to_dataset()
        elif varname == "sfc_merid_wind":
            past_covariates = xr.merge(
                [
                    observations_v, 
                    observations_srad
                ]
            )
            future_covariates = xr.merge(
                [
                    mos_v, 
                    predictions_climo_v
                ]
            )
            series = observations_v.sfc_merid_wind.to_dataset()
        else:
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
            series = np.sqrt(
                observations_u.sfc_zonal_wind**2 + observations_v.sfc_merid_wind**2
                ).to_dataset(name = 'sfc_windspeed')
        
        # himawari inclusion
        if use_himawari:
            try:
                model_satellite = Model(varname = "sfc_zonal_wind", loc = loc, model = 'satellite')
                model_satellite.model.fit(
                    latest_obs=False, 
                    extract_method=extract_method,
                    himawari_bands=himawari_bands,
                    svd_n_components=svd_n_components
                    )
                # Generate Satellite predictions for the observation period
                predictions_satellite = model_satellite.model.predict(observations_u)
                # at this stage satellites are past observation data aligned with ts obs
                past_covariates, _ = xr.align(past_covariates, predictions_satellite)
                series, _ = xr.align(series, predictions_satellite)
                future_covariates, _ = xr.align(future_covariates, predictions_satellite)
                past_covariates = xr.merge([past_covariates, predictions_satellite])
            except Exception as e:
                print(f"himawari feature extraction failed: {e}")
        return future_covariates, series, past_covariates

    def preprocess_data(
            self, 
            varname, 
            model, 
            model_type="multiseries",
            experiment=None, 
            retrain=True, 
            use_circulation=False, 
            save_hist=False,
            use_static_covariate=True,
            use_himawari=False,
            himawari_extract_method="svd",
            himawari_bands=["B03", "B09", "B13"],
            himawari_svd_n_components=100,
            himawari_as_fc=False,
            use_fullrange_data=False
        ):
        """
        proprocess data for wind or solar models

        :param varname: varname to train
        :param model: modelling algo, accepts tide, tft, tsmixer, dlinear, xgb, lstm
        :param model_type: multiseries or singleseries
        """
        # slurm_id = os.environ["SLURM_JOB_ID"]
        train_locs = self.locs.split(",")

        # define loc_key as either multiseries or the single location itself
        if model_type == "multiseries":
            loc_key = "multiseries"
        elif model_type == "singleseries":
            loc_key = "singleseries"
            experiment = f"{train_locs[0]}_{experiment}"
        else:
            raise Exception(f"model_type: {model_type}, train sites: {train_locs}, pls check config!")

        # call model
        # TO-DO: check if singleseries location can be used
        train_model = Model(varname = varname, loc=loc_key, model=model, experiment=experiment)

        if varname == "mean_sfc_dw_sw_flux":
            normalizer = 0.0006
        else:
            normalizer = 1
            train_model.model.model_params['n_epochs'] = 20
            train_model.model.model_params['batch_size'] = 50
        print(f"normalizer: {normalizer}, this is only used for pred output normalization, not training!!")
        
        if experiment is None:
            model_json_file = f"model_config_{varname}_{loc_key}_{model}.json"
        else:
            model_json_file = f"model_config_{varname}_{loc_key}_{model}_{experiment}.json"
        
        # scaler dir: /data/model/nowcast/multiseries/nowcast_model_name/scaler
        # scaler dir: /data/model/nowcast/singleseries/nowcast_model_name/scaler
        scaler_dir = os.path.join(
            train_model.model.model_dir, 
            train_model.model.model_params["model_name"],
            "scaler"
            )
        # os.makedirs(scaler_dir, exist_ok=True)

        model_json_path = os.path.join(
            train_model.model.model_dir,
            train_model.model.model_params["model_name"],
            model_json_file
            )
        
        series_list = []
        val_series_list = []
        test_series_list = []
        future_covariate_list = []
        val_future_covariate_list = []
        test_future_covariate_list = []
        past_covariates_list = []
        val_past_covariates_list = []
        test_past_covariates_list = []
        past_covariates_scaler_dict = {}
        future_covariates_scaler_dict = {}
        series_scaler_dict = {}
        past_covariates_dict = {}
        future_covariates_dict = {}
        series_dict = {}

        # 500_850hpa atmospheric circulation predictors
        if varname == "sfc_windspeed":
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        elif varname == "sfc_zonal_wind":
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB"]
        elif varname == "sfc_merid_wind":
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_v_notB"]
        elif varname == "mean_sfc_dw_sw_flux":
            parameters = ["std_lev_rh", "std_lev_temp"]
        else:
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        
        # generate global obs past covariates for solar model
        if varname == "mean_sfc_dw_sw_flux":
            # same past covariate sites for all solar sites
            # drop nan past covariates: obs sites which has shorter time span in collecting obs
            loc_list = [
                5535, 17067, 23872, 25643, 3925, 24945, 24120, 26117, 37852, 
                21938, 17838, 2006, 15876, 21963, 26381, 15752
                ]
            nextdata = NextData(loc=loc_key, varname=varname)
            past_covariates_obs = nextdata.generate_past_covariates_from_obs()
            null_counts = past_covariates_obs.to_dataframe().isnull().sum().sort_values()
            null_vars = null_counts[null_counts>0].index.tolist()
            non_null_vars = null_counts[null_counts==0].index.tolist()
            non_select_vars = [e for e in non_null_vars if int(e.split("_")[0]) not in loc_list]
            past_covariates_obs = past_covariates_obs.drop_vars(null_vars)
            past_covariates_obs = past_covariates_obs.drop_vars(non_select_vars)

        for loc in train_locs:
            spatial_feats = []
            for param in parameters:
                nxt = NextData(loc = loc, varname = param)
                nxt.extract_nzra_feature()
                spatial_feats.append(nxt.extracted_features)
            extracted_500_850hpa = xr.merge(spatial_feats)
            # extracted_500_850hpa = extracted_500_850hpa.drop_vars(
            #     ["pressure21"], errors="ignore")
            # print(f"dropped pressure21 from future covariate")

            # data preparation
            # generate mos for the target site
            if varname == "mean_sfc_dw_sw_flux":
                # perform data prep for other input data
                future_covariates, series, past_covariates_sat = self.data_prep_solar(
                    loc, 
                    varname, 
                    use_himawari,
                    extract_method=himawari_extract_method,
                    himawari_bands=himawari_bands,
                    svd_n_components=himawari_svd_n_components,
                    himawari_as_fc=himawari_as_fc
                    )
                if past_covariates_sat is not None:
                    past_covariates_obs, _ = xr.align(
                        past_covariates_obs, 
                        past_covariates_sat
                        )
                    past_covariates_all = xr.merge(
                        [past_covariates_obs,
                        past_covariates_sat]
                    )
                else:
                    past_covariates_all = past_covariates_obs
                nextdata = NextData(loc = loc, varname = varname)

            elif varname in ["sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]:
                future_covariates, series, past_covariates_all = self.data_prep_wind(
                    loc, 
                    varname,
                    use_himawari,
                    extract_method=himawari_extract_method,
                    himawari_bands=himawari_bands,
                    svd_n_components=himawari_svd_n_components
                    )
                nextdata = NextData(loc = loc, varname = 'sfc_zonal_wind')
            
            # get static covariate info
            lat, lon, height = nextdata.get_site_info()

            # check if to use circulation data as future covariates
            if use_circulation:
                future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

            # make sure the time aligns
            future_covariates, series, past_covariates = xr.align(
                future_covariates, 
                series, 
                past_covariates_all
            )
            obs_min_dt = series.time.min().values
            obs_max_dt = series.time.max().values
            print(f"{loc} data start time: {obs_min_dt}, data end time: {obs_max_dt}")
            # Define a training/testing split, data availability: 2013-03-05 to 2019-03-01
            if not use_fullrange_data:
                training_start = pd.to_datetime('2017-01-01') # limit due to missing data before 2017
                training_split = pd.to_datetime('2018-04-01') # 2018-01-01 (original 5 months validation)
            else:
                training_start = None # start_time will be 2013-03-05
                training_split = pd.to_datetime('2018-01-01') # 2018-01-01 (original 5 months validation)
            validation_split = pd.to_datetime('2018-06-01') # no change, test end datetime: 2019-03-01 02:00:00

            # check data range is a within valid date range
            if training_start is not None and obs_max_dt < training_start:
                print(f"obs date max {obs_max_dt} < train start dt {training_start}, no train data, skip {loc}")
                continue
            if obs_min_dt > training_split:
                print(f"obs date min {obs_min_dt} > train end dt {training_split}, no train data, skip {loc}")
                continue
            if obs_max_dt < validation_split:
                print(f"obs date max {obs_max_dt} < test start dt {validation_split}, no test/valid data, skip {loc}")
                continue

            X_train = future_covariates.sel( time = slice(training_start, training_split))
            y_train = series.sel( time = slice(training_start, training_split))
            z_train = past_covariates.sel( time = slice(training_start, training_split))

            X_val = future_covariates.sel(time = slice(training_split + pd.Timedelta(24, 'H'), validation_split))
            y_val = series.sel(time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))
            z_val = past_covariates.sel( time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))

            X_test = future_covariates.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
            y_test = series.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
            z_test = past_covariates.sel( time = slice(validation_split + pd.Timedelta(24, 'H'), None))

            print(f"{loc} actual start time: {y_train.time.min().values}, actual end time: {y_test.time.max().values}")

            if experiment is None:
                x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}.save"
                y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}.save"
                z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}.save"
            else:
                x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}_{experiment}.save"
                y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}_{experiment}.save"
                z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}_{experiment}.save"
            
            if retrain == True:
                # remove pressure21 during training
                X_train = X_train.drop_vars(
                    ["pressure21"], errors="ignore")
                X_val = X_val.drop_vars(
                    ["pressure21"], errors="ignore")
                X_test = X_test.drop_vars(
                    ["pressure21"], errors="ignore")
                print(f"dropped pressure21 from X_train/val/test")
                # create scaler models
                X_scaler= Scaler()
                y_scaler=Scaler()
                z_scaler=Scaler()
                
                # fit scaler models
                X_train_scaled = X_scaler.fit_transform(convert_to_timeseries(X_train))
                z_train_scaled = z_scaler.fit_transform(convert_to_timeseries(z_train))
                y_train_scaled = y_scaler.fit_transform(convert_to_timeseries(y_train))

                if use_static_covariate:
                    y_train_scaled = y_train_scaled.with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                        )

            # perform scaler transform
            X_val_scaled = X_scaler.transform(convert_to_timeseries(X_val))
            X_test_scaled = X_scaler.transform(convert_to_timeseries(X_test))

            z_val_scaled = z_scaler.transform(convert_to_timeseries(z_val))
            z_test_scaled = z_scaler.transform(convert_to_timeseries(z_test))

            y_val_scaled = y_scaler.transform(convert_to_timeseries(y_val))
            y_test_scaled = y_scaler.transform(convert_to_timeseries(y_test))

            if use_static_covariate:
                y_val_scaled = y_val_scaled.with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
                y_test_scaled = y_test_scaled.with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
            
            # fill missing values
            filler = MissingValuesFiller()
            X_train_scaled = filler.transform(X_train_scaled)
            z_train_scaled = filler.transform(z_train_scaled)
            y_train_scaled = filler.transform(y_train_scaled)
            X_val_scaled = filler.transform(X_val_scaled)
            z_val_scaled = filler.transform(z_val_scaled)
            y_val_scaled = filler.transform(y_val_scaled)
            X_test_scaled = filler.transform(X_test_scaled)
            z_test_scaled = filler.transform(z_test_scaled)
            y_test_scaled = filler.transform(y_test_scaled)

            # save data to list
            series_list.append(y_train_scaled)
            val_series_list.append(y_val_scaled)
            test_series_list.append(y_test_scaled)
            future_covariate_list.append(X_train_scaled)
            val_future_covariate_list.append(X_val_scaled)
            test_future_covariate_list.append(X_test_scaled)
            past_covariates_list.append(z_train_scaled)
            val_past_covariates_list.append(z_val_scaled)
            test_past_covariates_list.append(z_test_scaled)

            # save data to dictionaries
            past_covariates_scaler_dict[loc] = z_scaler
            future_covariates_scaler_dict[loc] = X_scaler
            series_scaler_dict[loc] = y_scaler
            past_covariates_dict[loc] = z_train_scaled.columns.tolist()
            future_covariates_dict[loc] = X_train_scaled.columns.tolist()
            series_dict[loc] = y_train_scaled.columns.tolist()
        
        self.series_list = series_list
        self.val_series_list = val_series_list
        self.test_series_list = test_series_list
        self.future_covariate_list = future_covariate_list
        self.val_future_covariate_list = val_future_covariate_list
        self.test_future_covariate_list = test_future_covariate_list
        self.past_covariates_list = past_covariates_list
        self.val_past_covariates_list = val_past_covariates_list
        self.test_past_covariates_list = test_past_covariates_list
        self.past_covariates_scaler_dict = past_covariates_scaler_dict
        self.future_covariates_scaler_dict = future_covariates_scaler_dict
        self.series_scaler_dict = series_scaler_dict
        self.past_covariates_dict = past_covariates_dict
        self.future_covariates_dict = future_covariates_dict
        self.series_dict = series_dict

        return

    def train(self, trial_model_param):
        # call model
        # to-do: change self.locs to multiseries or single series
        train_model = Model(varname = self.varname, loc=self.locs, model=self.model, experiment=self.experiment)

        # modify model param by trial value
        model_params = train_model.model.model_params
        for key, value in trial_model_param.items():
            model_params[key] = value
        self.model_params = model_params

        train_model.model.fit(
                series = self.series_list,
                future_covariates = self.future_covariate_list,
                val_series = self.val_series_list,
                val_future_covariates = self.val_future_covariate_list,
                past_covariates = self.past_covariates_list,
                val_past_covariates = self.val_past_covariates_list,
                GPU = True, # if you have access to a GPU
            #params = {...}, # you can add your own parameter dictionary here. It needs to have all the minimum requirements for the model though
        )

        # load model from checkpoint for best performance
        workd_dir = str(train_model.model.model_params["work_dir"])
        self.model_name = train_model.model.model_params['model_name']
        self.model_folder = train_model.model.mpath
        fitted_model = train_model.model.load_model(mpath=workd_dir, model_name=self.model_name)
        print("loaded trained model checkpoint ", workd_dir)
        # save model to .pt and .ckpt files
        model_dir = os.path.join(self.model_folder, "checkpoints")
        os.makedirs(model_dir, exist_ok=True)
        mpath = os.path.join(model_dir, f"_model.pt")
        fitted_model.save(mpath)
        print(f"saved model to local: {mpath}")
        # load model from checkpoint for best performance
        fitted_model = train_model.model.load(mpath=mpath)
        return fitted_model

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
        fitted_model = self.train(
            trial_model_param=trial_model_param
        )
        # determine number of samples
        if "likelihood" in self.model_params:
            num_samples = 100
            quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
        else:
            num_samples = 1
            quantiles = []
        # Evaluate how good it is on the test set
        if self.varname == "mean_sfc_dw_sw_flux":
            normalizer = 0.0006
        else:
            normalizer = 1
        # run evaluation location by location
        rmse_scores = []
        train_locs = self.locs.split(",")
        for i, loc in enumerate(train_locs):
            try:
                pred = run_prediction(
                    fitted_model, 
                    series = self.test_series_list[i], 
                    cov_past = self.test_past_covariates_list[i], 
                    cov_future = self.test_future_covariate_list[i], 
                    forecast_horizon = self.model_params["output_chunk_length"], 
                    input_chunk_length = in_len,
                    output_chunk_length = self.model_params["output_chunk_length"],
                    stride=self.model_params["output_chunk_length"],
                    num_samples=num_samples
                )

                results, metrics_scores = generate_prediction_results(
                    pred, 
                    self.series_scaler_dict[loc], 
                    self.test_series_list[i], 
                    self.future_covariates_scaler_dict[loc], 
                    self.test_future_covariate_list[i],
                    quantiles=quantiles,
                    normalizer=normalizer
                )
                rmse_score = metrics_scores["rmse_mean"]
                print(f"rmse_score: {rmse_score}")
                rmse_scores.append(rmse_score)
            except Exception as e:
                print(f"evaluation failed for {loc}, {e}, continue")
                continue

        return np.mean(rmse_scores)

    def print_callback(self, study, trial):
        print(f"Current value: {trial.value}, Current params: {trial.params}")
        print(f"Best value: {study.best_value}, Best params: {study.best_trial.params}")

    def run_optimization(self):
        '''
        perform optuna optimization
        '''
        self.preprocess_data(
            varname=self.varname, 
            model=self.model, 
            model_type=self.model_type,
            experiment=self.experiment, 
            use_circulation=self.use_circulation,
            use_static_covariate=self.use_static_covariate,
            use_fullrange_data=self.use_fullrange_data
        )
        study = optuna.create_study(direction="minimize")

        timeout_secs = 21600 #6hours
        study.optimize(self.objective, timeout=timeout_secs, callbacks=[self.print_callback])
        opt_dir = os.path.join(self.model_folder, "opt_hist")
        os.makedirs(opt_dir, exist_ok=True)
        param_impt_fig = os.path.join(opt_dir, f"{self.model_name}_param_importance.png")
        plot_param_importances(study)
        plt.savefig(param_impt_fig, bbox_inches='tight')
        plt.close()

        opt_hist_fig = os.path.join(opt_dir, f"{self.model_name}_opt_history.png")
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
        default="tide",
        help="Type of model to train.",
    )

    parser.add_argument(
        "-locs",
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
        default="",
        help="Experiment name, no space"
    )

    parser.add_argument(
        "-circulation",
        type=str,
        default="True",
        help="True or False, whether to use 500_850hPa parameters"
    )

    parser.add_argument(
        "-use_static_covariate",
        type=str,
        default="True",
        help="True or False, whether to use static covariates"
    )
    
    parser.add_argument(
        "-use_himawari",
        type=str,
        default="False",
        help="True or False, whether to use himawari data"
    )

    parser.add_argument(
        "-use_fullrange_data",
        type=str,
        default="False",
        help="True or False, whether to use full range days of data to train"
    )
    args = parser.parse_args()
    model = args.model
    locs = args.locs
    varname = args.varname
    if len(args.experiment) == 0:
        experiment = None
        print("No experiment, use standard model!")
    else:
        experiment = args.experiment
    circulation = eval(args.circulation)
    use_static_covariate = eval(args.use_static_covariate)
    use_himawari = eval(args.use_himawari)
    use_fullrange_data = eval(args.use_fullrange_data)
    train_locs = locs.split(",")
    if len(train_locs)>1:
        # multiseries model whether train or retrain
        model_type = "multiseries"
    else:
        # single series model in retrain mode
        model_type = "singleseries"
    print(f"train {model_type} model!")
    optimizer = OptimizeHyperParameters(
        locs=locs, 
        varname=varname, 
        model=model,
        model_type=model_type,
        experiment=experiment, 
        use_circulation=circulation,
        use_static_covariate=use_static_covariate,
        use_fullrange_data=use_fullrange_data
        )
    optimizer.run_optimization()