import xarray as xr
import pandas as pd
import numpy as np
import torch
import logging
torch.set_float32_matmul_precision('medium')
import json
import argparse
import pathlib
import sys
import datetime
import os
import yaml
import xgboost as xgb
from darts.dataprocessing.transformers import Scaler, MissingValuesFiller
sys.path.append('..')
from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import save_scaler_model, load_scaler_model, save_json, wrap_up_model_config_json
from next_research.utils.evaluate import run_historical_forecast, generate_prediction_results
from next_research.utils.evaluate import save_prediction_results, save_metrics, run_prediction
from next_research.utils.utilities import get_alt, calc_geo_distance
from xgboost import XGBRegressor
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, mean_absolute_percentage_error
_logger = logging.getLogger()

class Train:
    '''
    Perform inference on solar sites
    # to-do: remove pressure21 from future covariates
    '''
    def __init__ (self, locs, g_flag=False):
        '''
        :param locs: location in comma separated strings
        :param g_flag: generator flag, true if training generator model
        if g_flag is true, the model will be trained using the nearest obs site
        and locs should contain both poc_code and gen_code separated by @
        '''
        self.locs = locs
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
        self.preprocess_data_folder = os.path.join(
            self.root_path,
            self.config["preprocess_data_folder"]
        )
        os.makedirs(self.result_folder, exist_ok=True)
        self.g_flag = g_flag # if generator model

    def find_nearest_wind_obs_site(self, ls_file, lat, lon):
        '''
        find nearest wind obs site based on given lat and lon
        return agent_no

        :param ls_file: land station file path, containing obs site metadata
        :param lat: latitude for the query location
        :param lon: longitude for the query location
        '''
        df_ls = pd.read_csv(ls_file, index_col="AGENT_NO")
        point = (lat, lon)
        df_ls_wind = df_ls[df_ls.index.isin(self.config["old_wind_sites"]+self.config["new_wind_sites"])]
        wind_obs_sites = [(x, y) for x, y in zip(df_ls_wind["LAT"].tolist(), df_ls_wind["LONGT"].tolist())]
        dist = calc_geo_distance(point, wind_obs_sites) # Calculate distances
        wind_idx = np.argpartition(np.array(dist), 1)[:1] # Get nearest station indexes
        nearest_wind_idx = wind_idx[0]
        nearest_wind_site = df_ls_wind.index[nearest_wind_idx]
        return nearest_wind_site
    
    def find_nearest_solar_obs_site(self, ls_file, lat, lon):
        '''
        find nearest solar obs site based on given lat and lon
        return agent_no

        :param ls_file: land station file path, containing obs site metadata
        :param lat: latitude for the query location
        :param lon: longitude for the query location
        '''
        df_ls = pd.read_csv(ls_file, index_col="AGENT_NO")
        point = (lat, lon)
        df_ls_solar = df_ls[df_ls.index.isin(self.config["old_solar_sites"]+self.config["new_solar_sites"])]
        solar_obs_sites = [(x, y) for x, y in zip(df_ls_solar["LAT"].tolist(), df_ls_solar["LONGT"].tolist())]
        dist = calc_geo_distance(point, solar_obs_sites) # Calculate distances
        solar_idx = np.argpartition(np.array(dist), 1)[:1] # Get nearest station indexes
        nearest_solar_idx = solar_idx[0]
        nearest_solar_site = df_ls_solar.index[nearest_solar_idx]
        return nearest_solar_site
    
    def train_solar_xbg_model(
            self, 
            nearest_solar_site, 
            recent_obs, 
            obs_gen, 
            poc_code, 
            gen_code, 
            model_dir
            ):
        '''
        Train solar xgboost custom model

        :param nearest_solar_site: nearest solar obs site
        :param recent_obs: recent obs data in pandas df
        :param obs_gen: generation data
        :param poc_code: point of connection code
        :param gen_code: generator code
        :param model_dir: model directory
        '''

        xgb_param = {
        'verbosity': 0,
        'max_depth': 15, 
        'eta': .1,
        'lambda': 5, 
        'alpha': 20, 
        'objective': 'reg:absoluteerror', 
        'subsample': .9 ,
        'colsample_bytree': 0.9, 
        'min_child_weight': 7, 
        'gamma': 0.1,
        'tree_method': 'hist', 
        'early_stopping_rounds' : 10,
        'n_estimators': 100,
        'booster' : 'gbtree',
            'learning_rate': 0.1,
            'random_state': 42
        }
        # customize start dt to avoid unstable periods
        if poc_code == "KOE1101":
            start_dt = "2024-01-24"
        elif poc_code == "EDG0331":
            start_dt = "2024-03-22"
        else:
            start_dt = "2024-01-01"
        recent_obs = recent_obs[(recent_obs.index>start_dt)&(recent_obs.index<"2024-10-01")]
        df_gen = obs_gen.to_dataframe()
        df_gen = df_gen.reset_index()
        df_gen["time"] = pd.to_datetime(df_gen["time"])
        df_gen = df_gen.set_index("time")
        df_x = recent_obs.join(df_gen[["value"]].rename(columns={"value": "generation"}))
        df_x = df_x.reset_index()
        df_x["time"] = pd.to_datetime(df_x["time"])
        df_x["month"] = df_x["time"].dt.month
        df_x["day"] = df_x["time"].dt.day
        df_x["hour"] = df_x["time"].dt.hour
        df_x["doy"] = df_x["time"].dt.dayofyear
        X = df_x[["month", "day", "hour", "doy", "mean_sfc_dw_sw_flux"]].values
        df_x["generation"] = df_x["generation"].interpolate(method="linear")
        Y = df_x[["generation"]].values
        
        # split data
        train_X, test_X, train_y, test_y = train_test_split(X, Y, test_size=0.2)

        xgb_model = XGBRegressor(**xgb_param)
        # Add silent=True to avoid printing out updates with each cycle
        xgb_model.fit(train_X, train_y, 
                    eval_set = [(train_X, train_y),(test_X, test_y)],
                    verbose=False,
                    )
        # make predictions
        predictions = xgb_model.predict(test_X)
        print(f"RMSE ({poc_code}@{gen_code}) : " + str(sqrt(mean_squared_error(predictions, test_y))))
        print(f"R2 Score ({poc_code}@{gen_code}) :" + str(r2_score(predictions, test_y)))
        print(f"MAE ({poc_code}@{gen_code}) : " + str(mean_absolute_error(predictions, test_y)))
        print(f"MAPE ({poc_code}@{gen_code}) : " + str(mean_absolute_percentage_error(predictions, test_y)))
        
        # save model
        model_file_name = f"mean_sfc_dw_sw_flux_{poc_code}@{gen_code}_{nearest_solar_site}_xgb.json"
        mpath = os.path.join(model_dir, model_file_name)
        xgb_model.save_model(mpath)
        print(f"saved xgb model {mpath}.")

    def eval_solar_xgb_model(
            self, 
            results, 
            poc_code, 
            gen_code, 
            nearest_solar_site, 
            model_dir
            ):
        '''
        Evaluate solar xgboost custom model, return predictions

        :param results: results in TS object format from solar model
        :param poc_code: point of connection code
        :param gen_code: generator code
        :param nearest_solar_site: nearest solar obs site
        :param model_dir: model directory
        '''
        results = results.pd_dataframe()
        results = results.reset_index()
        results["time"] = pd.to_datetime(results["time"])
        results["month"] = results["time"].dt.month
        results["day"] = results["time"].dt.day
        results["hour"] = results["time"].dt.hour
        results["doy"] = results["time"].dt.dayofyear
        cols_to_pred = [e for e in results.columns if "mean_sfc_dw_sw_flux" in e]
        for col in cols_to_pred:
            X = results[["month", "day", "hour", "doy", col]].values
            X_DM = xgb.DMatrix(X)
            # load model
            model_file_name = f"mean_sfc_dw_sw_flux_{poc_code}@{gen_code}_{nearest_solar_site}_xgb.json"
            mpath = os.path.join(model_dir, model_file_name)
            reg = xgb.Booster()
            loaded_model = xgb.Booster(model_file=mpath)
            preds = loaded_model.predict(X_DM)
            results[col] = preds
        results = results.set_index("time")
        results = convert_to_timeseries(results)
        return results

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
        Generate future, past covariates and observation series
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

        # retrieve nwp coordinates
        nwp_coords = model_nwp.model.coordinates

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

        return future_covariates, series, past_covariates, nwp_coords
    
    def data_prep_wind(
            self, 
            loc, 
            varname,
            use_himawari, 
            extract_method="svd", 
            himawari_bands=["B03", "B09", "B13"],
            svd_n_components=100
            ):
        '''
        Generate future, past covariates and observation series
        '''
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

        # retrieve nwp coordinates
        nwp_coords = model_nwp_u.model.coordinates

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
        return future_covariates, series, past_covariates, nwp_coords

    def train_multiseries(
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
            use_fullrange_data=False,
            stride=None,
            output_length=None
        ):
        """
        train multiseries wind or solar models

        :param varname: varname to train
        :param model: modelling algo, accepts tide, tft, tsmixer, dlinear, xgb, lstm
        :param model_type: multiseries or singleseries
        :param himawari_as_fc: use himawari as future cov, to test for local feature instead of svd
        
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
        train_model = Model(varname = varname, loc=loc_key, model=model, experiment=experiment)
        if output_length is not None:
            train_model.model.model_params['output_chunk_length'] = output_length

        if varname == "mean_sfc_dw_sw_flux":
            normalizer = 0.0006
            if model == "tide":
                train_model.model.model_params['optimizer_kwargs'] = {"lr": float(5e-5)}
                train_model.model.model_params['batch_size'] = 500
                train_model.model.model_params['hidden_size'] = 256
                train_model.model.model_params['n_epochs'] = 40
            elif model == "tsmixer":
                train_model.model.model_params['optimizer_kwargs'] = {"lr": float(1e-4)}
                train_model.model.model_params['batch_size'] = 300
                train_model.model.model_params['hidden_size'] = 256
                train_model.model.model_params['n_epochs'] = 40
        else:
            normalizer = 1
            if model == "tide":
                train_model.model.model_params['optimizer_kwargs'] = {"lr": float(2e-4)}
                train_model.model.model_params['batch_size'] = 500
                train_model.model.model_params['hidden_size'] = 256
                train_model.model.model_params['n_epochs'] = 40
            elif model == "tsmixer":
                train_model.model.model_params['optimizer_kwargs'] = {"lr": float(5e-4)}
                train_model.model.model_params['batch_size'] = 250
                train_model.model.model_params['hidden_size'] = 128
                train_model.model.model_params['n_epochs'] = 40
        
        if self.g_flag and varname != "mean_sfc_dw_sw_flux":
            # note that for solar gen model, normalizer is still 0.0006
            # difference is solar gen model uses xgb model for second stage
            normalizer = 1 # for wind generation output only

        print(f"normalizer: {normalizer}, this is only used for pred output normalization, not training!!")
        
        if experiment is None:
            model_json_file = f"model_config_{varname}_{loc_key}_{model}.json"
        else:
            model_json_file = f"model_config_{varname}_{loc_key}_{model}_{experiment}.json"
        
        # scaler dir: /data/model/nowcast/multiseries/nowcast_model_name/scaler
        # scaler dir: /data/model/nowcast/singleseries/nowcast_model_name/scaler
        # TO-DO: change model_dir to use model_folder for all this script
        scaler_dir = os.path.join(
            train_model.model.model_dir, 
            train_model.model.model_params["model_name"],
            "scaler"
            )
        os.makedirs(scaler_dir, exist_ok=True)

        model_json_path = os.path.join(
            train_model.model.model_dir,
            train_model.model.model_params["model_name"],
            model_json_file
            )
        if not retrain:
            with open(model_json_path) as f:
                model_config_json = json.load(f)
                print("loaded model config json: ", model_config_json)
        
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
        nwp_coords_dict = {}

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

        for train_loc in train_locs:
            if self.g_flag:
                # loc is in format of poc_code@gen_code
                loc = train_loc.split("@")[0]
                gen_code = train_loc.split("@")[1]
                poc_code = train_loc.split("@")[0] # keep poc_code
            else:
                loc = train_loc
            # extract spatial features for 500_850hpa
            if self.g_flag and varname == "mean_sfc_dw_sw_flux":
                print(f"solar generator model, extract 500_850hpa later using nearest solar site")
            else:
                spatial_feats = []
                for param in parameters:
                    nxt = NextData(loc=loc, varname=param)
                    nxt.extract_nzra_feature()
                    spatial_feats.append(nxt.extracted_features)
                extracted_500_850hpa = xr.merge(spatial_feats)

            # data preparation
            # generate mos for the target site
            if varname == "mean_sfc_dw_sw_flux":
                # for generator model only extra xgb model is trained for second stage
                # mean_sfc_dw_sw_flux is still modelled in first stage
                if self.g_flag:
                    # data collection using gen_code
                    nxt_gen = NextData(loc=poc_code, varname=varname)
                    ls_file = nxt_gen.ls_path
                    # find generator lat and lon
                    lat, lon, height = nxt_gen.get_site_info()
                    # find nearest solar site based on generator coordinates
                    nearest_solar_site = self.find_nearest_solar_obs_site(
                        ls_file=ls_file,
                        lat=lat,
                        lon=lon
                        )
                    nearest_solar_site = str(nearest_solar_site)
                    print(f"nearest solar site: {nearest_solar_site}")
                    # extract spatial features for 500_850hpa nearest solar site
                    print(f"extract 500_850hpa using nearest solar site now...")
                    spatial_feats = []
                    for param in parameters:
                        nxt = NextData(loc=nearest_solar_site, varname=param)
                        nxt.extract_nzra_feature()
                        spatial_feats.append(nxt.extracted_features)
                    extracted_500_850hpa = xr.merge(spatial_feats)
                    # find generation data
                    obs_gen = nxt_gen.get_generation_data(gen_code=gen_code)
                    # find nearest solar site recent obs data as pandas df
                    nxt_obs = NextData(loc=nearest_solar_site, varname=varname)
                    recent_obs = nxt_obs.load_recent_obs()
                    
                    # train xgboost model for generator output
                    model_dir = os.path.join(
                        train_model.model.model_dir,
                        train_model.model.model_params["model_name"]
                        )
                    self.train_solar_xbg_model(
                        nearest_solar_site=nearest_solar_site, 
                        recent_obs=recent_obs,
                        obs_gen=obs_gen, 
                        poc_code=poc_code,
                        gen_code=gen_code, 
                        model_dir=model_dir
                        )
                    # switch loc id to nearest solar site for subsequent script execution
                    # note that this is for solar gen model only
                    # because it still uses the nearest solar site obs for nowcast model training
                    # and only convert the nowcasted nearest solar site obs to generator output
                    loc = nearest_solar_site

                # perform data prep for other input data
                future_covariates, series, \
                    past_covariates_sat, nwp_coords = self.data_prep_solar(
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
                nextdata = NextData(loc=loc, varname=varname)

            elif varname in ["sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]:
                # check if for generator modelling
                nxt = NextData(loc=loc, varname="sfc_zonal_wind")
                if self.g_flag:
                    # find nearest obs site
                    ls_file = nxt.ls_path
                    lat, lon, height = nxt.get_site_info()
                    nearest_wind_site = self.find_nearest_wind_obs_site(
                        ls_file=ls_file,
                        lat=lat,
                        lon=lon
                        )
                    # find generation data
                    obs_gen = nxt.get_generation_data(gen_code=gen_code)
                    print(f"generator min: {obs_gen.time.min().values}"
                          f"generator max: {obs_gen.time.max().values}")
                    # prep data using nearest wind site obs
                    future_covariates, obs, \
                        past_covariates_all, nwp_coords = self.data_prep_wind(
                        nearest_wind_site, 
                        varname,
                        use_himawari,
                        extract_method=himawari_extract_method,
                        himawari_bands=himawari_bands,
                        svd_n_components=himawari_svd_n_components
                    )
                    print(f"future_covariates min: {future_covariates.time.min().values}"
                          f"future_covariates max: {future_covariates.time.max().values}")
                    print(f"obs min: {obs.time.min().values}"
                          f"obs max: {obs.time.max().values}")
                    print(f"past_covariates_all min: {past_covariates_all.time.min().values}"
                          f"past_covariates_all max: {past_covariates_all.time.max().values}")
                    # merge past covariates (u, v, rad) with ws for nearest obs site
                    past_covariates_all = xr.merge([past_covariates_all, obs])
                    # generate spatial features for generator site
                    gen_spatial_feats = []
                    for param in ["sfc_zonal_wind", "sfc_merid_wind", "mean_sfc_dw_sw_flux"]:
                        nxt = NextData(loc=loc, varname=param)
                        nxt.extract_nzra_feature()
                        gen_spatial_feats.append(nxt.extracted_features)
                    extracted_gen_spatial_feats = xr.merge(gen_spatial_feats)
                    print(f"extracted_gen_spatial_feats min: {extracted_gen_spatial_feats.time.min().values}"
                          f"extracted_gen_spatial_feats max: {extracted_gen_spatial_feats.time.max().values}")
                    # align time dimension for generation and obs NZRA (mos and climo)
                    # use generator output as series (target)
                    future_covariates, series = xr.align(
                        future_covariates, 
                        obs_gen
                    )
                    # align generator spatial features and obs NZRA
                    future_covariates, extracted_gen_spatial_feats = xr.align(
                        future_covariates,
                        extracted_gen_spatial_feats
                    )
                    # merge future covariates
                    future_covariates = xr.merge(
                            [
                            future_covariates,
                            extracted_gen_spatial_feats
                            ]
                        )
                else:
                    future_covariates, series, \
                        past_covariates_all, nwp_coords = self.data_prep_wind(
                            loc, 
                            varname,
                            use_himawari,
                            extract_method=himawari_extract_method,
                            himawari_bands=himawari_bands,
                            svd_n_components=himawari_svd_n_components
                        )
                nextdata = NextData(loc=loc, varname='sfc_zonal_wind')
            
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
            print(f"{train_loc} data start time: {obs_min_dt}, data end time: {obs_max_dt}")
            # Define a training/testing split, data availability: 2013-03-05 to 2019-03-01
            if not use_fullrange_data:
                training_start = pd.to_datetime('2017-01-01') # limit due to missing data before 2017
                training_split = pd.to_datetime('2018-04-01') # 2018-01-01 (original 5 months validation)
            else:
                training_start = None # start_time will be 2013-03-05
                training_split = pd.to_datetime('2018-01-01') # 2018-01-01 (original 5 months validation)
            validation_split = pd.to_datetime('2018-06-01') # no change, test end datetime: 2019-03-01 02:00:00

            if loc in ['WWD1102', 'WWD1103']:
                # suspect maintenance or network change beyond this point
                testing_end = pd.to_datetime('2019-01-16 15:30:00')
            else:
                testing_end = None

            # check data range is a within valid date range
            if training_start is not None and obs_max_dt < training_start:
                print(f"obs date max {obs_max_dt} < train start dt {training_start}, no train data, skip {train_loc}")
                continue
            if obs_min_dt > training_split:
                print(f"obs date min {obs_min_dt} > train end dt {training_split}, no train data, skip {train_loc}")
                continue
            if obs_max_dt < validation_split:
                print(f"obs date max {obs_max_dt} < test start dt {validation_split}, no test/valid data, skip {train_loc}")
                continue

            X_train = future_covariates.sel( time = slice(training_start, training_split))
            y_train = series.sel( time = slice(training_start, training_split))
            z_train = past_covariates.sel( time = slice(training_start, training_split))

            X_val = future_covariates.sel(time = slice(training_split + pd.Timedelta(24, 'H'), validation_split))
            y_val = series.sel(time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))
            z_val = past_covariates.sel( time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))

            X_test = future_covariates.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), testing_end))
            y_test = series.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), testing_end))
            z_test = past_covariates.sel( time = slice(validation_split + pd.Timedelta(24, 'H'), testing_end))

            print(f"{train_loc} actual start time: {y_train.time.min().values}, actual end time: {y_test.time.max().values}")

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
                    ["pressure21", "latitude", "longitude"], errors="ignore")
                X_val = X_val.drop_vars(
                    ["pressure21", "latitude", "longitude"], errors="ignore")
                X_test = X_test.drop_vars(
                    ["pressure21", "latitude", "longitude"], errors="ignore")
                print(f"dropped pressure21, latitude and longitude from X_train/val/test")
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

                # save scaler models
                save_scaler_model(X_scaler, os.path.join(scaler_dir, x_scaler_fname))
                save_scaler_model(y_scaler, os.path.join(scaler_dir, y_scaler_fname))
                save_scaler_model(z_scaler, os.path.join(scaler_dir, z_scaler_fname))
            else:
                # take first loc as sample
                loc1 = list(model_config_json["future_covariates"].keys())[0]
                # remove pressure21
                if "pressure21" not in model_config_json["future_covariates"][loc1]:
                    X_train = X_train.drop_vars(
                        ["pressure21"], errors="ignore")
                    X_val = X_val.drop_vars(
                        ["pressure21"], errors="ignore")
                    X_test = X_test.drop_vars(
                        ["pressure21"], errors="ignore")
                    print(f"dropped pressure21 from X_train/val/test")
                # model already trained, for eval purpose --> load scaler model from saved path
                if loc in model_config_json["future_covariates_scaler"].keys():
                    x_scaler_fname = model_config_json["future_covariates_scaler"][loc]
                    X_scaler = load_scaler_model(os.path.join(scaler_dir, x_scaler_fname))
                    X_train_scaled = X_scaler.transform(convert_to_timeseries(X_train))
                else:
                    # for transfer learning
                    X_scaler= Scaler()
                    X_train_scaled = X_scaler.fit_transform(convert_to_timeseries(X_train))
                    save_scaler_model(X_scaler, os.path.join(scaler_dir, x_scaler_fname))

                if loc in model_config_json["series_scaler"].keys():
                    y_scaler_fname = model_config_json["series_scaler"][loc]
                    y_scaler = load_scaler_model(os.path.join(scaler_dir, y_scaler_fname))
                    if use_static_covariate:
                        y_train_scaled = y_scaler.transform(
                            convert_to_timeseries(y_train).with_static_covariates(
                            pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                            )
                        )
                    else:
                        y_train_scaled = y_scaler.transform(
                            convert_to_timeseries(y_train)
                        )
                else:
                    # for transfer learning
                    y_scaler = Scaler()
                    if use_static_covariate:
                        y_train_scaled = y_scaler.fit_transform(
                            convert_to_timeseries(y_train).with_static_covariates(
                            pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                            )
                        )
                    else:
                        y_train_scaled = y_scaler.fit_transform(
                            convert_to_timeseries(y_train)
                        )
                    save_scaler_model(y_scaler, os.path.join(scaler_dir, y_scaler_fname))
                
                if loc in model_config_json["past_covariates_scaler"].keys():
                    z_scaler_fname = model_config_json["past_covariates_scaler"][loc]
                    z_scaler = load_scaler_model(os.path.join(scaler_dir, z_scaler_fname))
                    z_train_scaled = z_scaler.transform(convert_to_timeseries(z_train))
                else:
                    # for transfer learning
                    z_scaler = Scaler()
                    z_train_scaled = z_scaler.fit_transform(convert_to_timeseries(z_train))
                    save_scaler_model(z_scaler, os.path.join(scaler_dir, z_scaler_fname))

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

            # save preprocessed data
            preprocess_dir = os.path.join(
                self.preprocess_data_folder, 
                train_model.model.model_params["model_name"],
            )
            os.makedirs(preprocess_dir, exist_ok=True)
            X_train_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_X_train_scaled.csv")
                )
            z_train_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_z_train_scaled.csv")
                )
            y_train_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_y_train_scaled.csv")
                )
            X_val_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_X_val_scaled.csv")
                )
            z_val_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_z_val_scaled.csv")
                )
            y_val_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_y_val_scaled.csv")
                )
            X_test_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_X_test_scaled.csv")
                )
            z_test_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_z_test_scaled.csv")
                )
            y_test_scaled.pd_dataframe().to_csv(
                os.path.join(preprocess_dir, f"{loc}_y_test_scaled.csv")
                )
            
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
            past_covariates_scaler_dict[loc] = z_scaler_fname
            future_covariates_scaler_dict[loc] = x_scaler_fname
            series_scaler_dict[loc] = y_scaler_fname
            past_covariates_dict[loc] = z_train_scaled.columns.tolist()
            future_covariates_dict[loc] = X_train_scaled.columns.tolist()
            series_dict[loc] = y_train_scaled.columns.tolist()
            nwp_coords_dict[loc] = nwp_coords

        # workd_dir: experiment_root/logs
        workd_dir = str(train_model.model.model_params["work_dir"])
        model_name = train_model.model.model_params['model_name']
        # model folder: experiment_root/data/model/nowcast/multiseries/model_name
        model_folder = train_model.model.mpath
        model_dir = os.path.join(model_folder, "checkpoints")
        mpath = os.path.join(model_dir, f"_model.pt")
        model_checkpoint = os.path.join(workd_dir, model_name, "_model.pth.tar")
        # check if retrain
        if retrain == False:
            # load trained model if retrain flag is off
            if os.path.exists(mpath):
                fitted_model = train_model.model.load(mpath)
                print(f"loaded model from file {mpath}")
            elif os.path.exists(model_checkpoint):
                fitted_model = train_model.model.load_model(mpath=workd_dir, model_name=model_name)
                print(f"loaded model from checkpoint {model_checkpoint}")
                # save model to directory
                os.makedirs(model_dir, exist_ok=True)
                # save model to .pt and .ckpt files
                fitted_model.save(mpath)
                print(f"saved model checkpoint to {mpath}")
                fitted_model = train_model.model.load(mpath)
                print(f"loaded model from file {mpath}")
        else:
            # train model
            model_param1 = train_model.model.model_params.copy()
            model_config_json = wrap_up_model_config_json(
                nwp_coords_dict = nwp_coords_dict,
                past_covariates_scaler = past_covariates_scaler_dict,
                future_covariates_scaler = future_covariates_scaler_dict,
                series_scaler = series_scaler_dict,
                past_covariates = past_covariates_dict, 
                future_covariates = future_covariates_dict,
                series = series_dict,
                model = model, 
                varname = varname,
                experiment = experiment,
                model_params = model_param1, 
                mpath = str(train_model.model.mpath_relative)
            )
            print(model_config_json)
            # save model json
            save_json(
                model_json_path, 
                model_config_json
            )
            # fit model
            train_model.model.fit(
                series = series_list,
                future_covariates = future_covariate_list,
                val_series = val_series_list,
                val_future_covariates = val_future_covariate_list,
                past_covariates = past_covariates_list,
                val_past_covariates = val_past_covariates_list,
                GPU = True, # if you have access to a GPU
                #params = {...}, # you can add your own parameter dictionary here. It needs to have all the minimum requirements for the model though
            )
            # load model from checkpoint for best performance
            fitted_model = train_model.model.load_model(mpath=workd_dir, model_name=model_name)
            # save model to .pt and .ckpt files
            os.makedirs(model_dir, exist_ok=True)
            fitted_model.save(mpath)
            print(f"saved model to local: {mpath}")

        # load model from checkpoint for best performance
        fitted_model = train_model.model.load(mpath=mpath)
        print("loaded trained model checkpoint ", workd_dir)
        if "likelihood" in train_model.model.model_params:
            num_samples = 100
            quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
        else:
            num_samples = 1
            quantiles = []
        # run evaluation location by location
        if stride is None:
            eval_stride = train_model.model.model_params["output_chunk_length"]
            print("use stride equal to output_length ", eval_stride)
        elif stride>train_model.model.model_params["output_chunk_length"]:
            eval_stride = train_model.model.model_params["output_chunk_length"]
            print("use stride equal to output_length ", eval_stride)
        else:
            eval_stride = stride
            print("use stride ", eval_stride)

        print(f"evaluation stride: {eval_stride}")
        for i, train_loc in enumerate(train_locs):
            if self.g_flag:
                loc = train_loc.split("@")[0] # use gen_code in place for loc id
                gen_code = train_loc.split("@")[1] # keep gen_code
                poc_code = train_loc.split("@")[0] # keep poc_code
                if varname == "mean_sfc_dw_sw_flux":
                    # data collection using gen_code
                    nxt_gen = NextData(loc=poc_code, varname=varname)
                    ls_file = nxt_gen.ls_path
                    # find generator lat and lon
                    lat, lon, height = nxt_gen.get_site_info()
                    # find nearest solar site based on generator coordinates
                    nearest_solar_site = self.find_nearest_solar_obs_site(
                        ls_file=ls_file,
                        lat=lat,
                        lon=lon
                        )
                    # TO-DO: or read the loc from the model_json file?
                    loc = nearest_solar_site # switch loc to nearest solar site
            else:
                loc = train_loc
                gen_code = None
            try:
                pred = run_prediction(
                    fitted_model, 
                    series = test_series_list[i], 
                    cov_past = test_past_covariates_list[i], 
                    cov_future = test_future_covariate_list[i], 
                    forecast_horizon = train_model.model.model_params["output_chunk_length"], 
                    input_chunk_length = train_model.model.model_params["input_chunk_length"],
                    output_chunk_length = train_model.model.model_params["output_chunk_length"],
                    stride=eval_stride,
                    num_samples=num_samples
                )
                with open(model_json_path) as f:
                    model_config_json = json.load(f)
                    if loc in model_config_json["future_covariates_scaler"]:
                        x_scaler_fname = model_config_json["future_covariates_scaler"][loc]
                    else:
                        # for transfer learning
                        if experiment is None:
                            x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}.save"
                        else:
                            x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}_{experiment}.save"
                    
                    if loc in model_config_json["series_scaler"]:
                        y_scaler_fname = model_config_json["series_scaler"][loc]
                    else:
                        # for transfer learning
                        if experiment is None:
                            y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}.save"
                        else:
                            y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}_{experiment}.save"
                    
                    if loc in model_config_json["past_covariates_scaler"]:
                        z_scaler_fname = model_config_json["past_covariates_scaler"][loc]
                    else:
                        # for transfer learning
                        if experiment is None:
                            z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}.save"
                        else:
                            z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}_{experiment}.save"

                    X_scaler = load_scaler_model(os.path.join(scaler_dir, x_scaler_fname))
                    y_scaler = load_scaler_model(os.path.join(scaler_dir, y_scaler_fname))
                    z_scaler = load_scaler_model(os.path.join(scaler_dir, z_scaler_fname))
                    print("loaded scaler models.")

                results, metrics_scores = generate_prediction_results(
                    pred = pred, 
                    y_scaler = y_scaler, 
                    actual_scaled = test_series_list[i], 
                    nwp_scaler = X_scaler, 
                    nwp_scaled = test_future_covariate_list[i],
                    quantiles = quantiles,
                    normalizer = normalizer
                )
                if self.g_flag and varname == "mean_sfc_dw_sw_flux":
                    # convert solar radiation to generation
                    results = self.eval_solar_xgb_model(
                        results=results,
                        poc_code=poc_code,
                        gen_code=gen_code,
                        nearest_solar_site=nearest_solar_site,
                        model_dir=model_folder
                    )
                    _logger.info(f"solar xbg inference completed for {train_loc}.")

                if save_hist:
                    metrics_file_path = os.path.join(self.result_folder, "model_history.csv")
                    save_metrics(
                        loc = train_loc, 
                        varname = varname, 
                        model = model, 
                        experiment = experiment,
                        stride = eval_stride,
                        model_params = train_model.model.model_params, 
                        metrics_scores = metrics_scores, 
                        file_path = metrics_file_path            
                    )
                    _logger.info(f"saved model metrics for {train_loc}.")

                model_name = train_model.model.model_params["model_name"]
                result_folder = os.path.join(self.result_folder, model_name)
                os.makedirs(result_folder, exist_ok=True)
                results_file_path = os.path.join(
                    result_folder, f"{varname}_{train_loc}_results.csv"
                    )
                save_prediction_results(
                    results = results, 
                    file_path = results_file_path
                )
                _logger.info(f"saved prediction results for {train_loc}.")
                _logger.info(f"evaluation completed for {train_loc}.")
            except Exception as e:
                _logger.error(f"evaluation failed for {train_loc}, {e}, continue.", exec_info=True)
                continue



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
        default="1905,2006,3925,5535,11234,15752,15876,17067,17244,17603,17838,18125,18183,18437,18593,18594,21938,21963,23872,24120,24926,24945,25119,25643,26117,26163,26381,26607,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389,42975",
        help="Which agent numbers to train for"
    )

    parser.add_argument(
        "-varname",
        type=str,
        default="mean_sfc_dw_sw_flux",
        help="Which variable to train"
    )

    parser.add_argument(
        "-experiment",
        type=str,
        default="",
        help="Experiment name, no space"
    )

    parser.add_argument(
        "-retrain",
        type=str,
        default="True",
        help="True or False"
    )

    parser.add_argument(
        "-circulation",
        type=str,
        default="True",
        help="True or False, whether to use 500_850hPa parameters"
    )

    parser.add_argument(
        "-save_hist",
        type=str,
        default="True",
        help="True or False, whether to add eval results to model history"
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
        "-himawari_extract_method",
        type=str,
        default="svd",
        help="enter 'svd' or 'local', for himawari feature extraction method"
    )
    parser.add_argument(
        "-himawari_bands",
        type=str,
        default="B03,B09,B13",
        help="himawari bands to use, comma separated bands"
    )
    parser.add_argument(
        "-himawari_svd_n_components",
        type=str,
        default="100",
        help="enter 0 to 100, for himawari svd components to use"
    )
    parser.add_argument(
        "-himawari_as_fc",
        type=str,
        default="False",
        help="True or False, whether to use himawari as future covariate"
    )
    parser.add_argument(
        "-use_fullrange_data",
        type=str,
        default="False",
        help="True or False, whether to use full range days of data to train"
    )
    parser.add_argument(
        "-stride",
        type=int,
        default=None,
        help="stride in the unit of 10min, 216 means 2160min which is 36hours"
    ) 
    parser.add_argument(
        "-generation_model",
        type=str,
        default="False",
        help="True or False, whether to train a generation model"
    ) 
    parser.add_argument(
        "-output_length",
        type=int,
        default=None,
        help="output_length in the unit of 10min, 216 means 2160min which is 36hours"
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
    retrain = eval(args.retrain)
    circulation = eval(args.circulation)
    save_hist = eval(args.save_hist)
    use_static_covariate = eval(args.use_static_covariate)
    use_himawari = eval(args.use_himawari)
    himawari_as_fc = eval(args.himawari_as_fc)
    use_fullrange_data = eval(args.use_fullrange_data)
    g_flag = eval(args.generation_model)
    train_locs = locs.split(",")
    if len(train_locs)>1:
        # multiseries model whether train or retrain
        model_type = "multiseries"
    else:
        # single series model in retrain mode
        model_type = "singleseries"
    print(f"train {model_type} model!")
    stride = args.stride
    tr = Train(locs, g_flag=g_flag)
    tr.train_multiseries(
        varname=varname, 
        model=model, 
        model_type=model_type,
        experiment=experiment, 
        retrain=retrain, 
        use_circulation=circulation,
        save_hist=save_hist,
        use_static_covariate=use_static_covariate,
        use_himawari=use_himawari,
        himawari_extract_method=args.himawari_extract_method,
        himawari_bands=args.himawari_bands.split(","),
        himawari_svd_n_components=int(args.himawari_svd_n_components),
        himawari_as_fc=himawari_as_fc,
        use_fullrange_data=use_fullrange_data,
        stride=args.stride,
        output_length=args.output_length
        )