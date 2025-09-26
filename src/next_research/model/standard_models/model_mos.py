import pandas as pd
import xarray as xr
import numpy as np
import xgboost as xgb
import logging
import sys
import yaml
import os
import pathlib
import warnings
warnings.filterwarnings('ignore')

from next_research.utils.data_procesing import convert_to_dataframe
logging.getLogger("pytorch_lightning.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning.accelerators.cuda").setLevel(logging.WARNING)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger()

class MOS:
    def __init__(self, loc, varname):
        # TODO: add type = "random forest, linear"

        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1]
        # root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[2]
        self.varname = varname
        self.loc = loc
        self.config = {}
        training_config_file = lib_path / "config/mos.yaml"
        with open(training_config_file) as f:
            self.config["training-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        self.xgb_param = self.config["training-config"]["model_params"]
        root_path = self.config["training-config"]["root_path"]
        self.model_folder = os.path.join(root_path, self.config["training-config"]["model_folder"])
        self.model_dir = os.path.join(self.model_folder, f"{self.loc}")
        self.model_file_name = f"{self.varname}_{self.loc}_mos-xgboost.json"
        self.mpath = os.path.join(self.model_dir, self.model_file_name)
        self.fitted_model = None
        self.imputed_obs_data_dir = os.path.join(root_path, self.config["training-config"]["imputed_obs_data_dir"])
 
        
    def fit(self, X_train, X_val, y_train, y_val, GPU = False, mpath=None, save_model=True):
       
        X_train = convert_to_dataframe(X_train)
        X_val = convert_to_dataframe(X_val)
        y_train = convert_to_dataframe(y_train)
        y_val = convert_to_dataframe(y_val)

        if GPU:
            reg = xgb.XGBRegressor(
                **self.xgb_param,
                device="cuda"
            )
        else:
                reg = xgb.XGBRegressor(
                **self.xgb_param
            )
        reg.fit(
            X_train, y_train,
            eval_set = [(X_train, y_train),(X_val, y_val)],
            verbose = 1
        )

        if mpath is None:
            # use default mpath if mpath is not defined
            mpath = self.mpath
            pathlib.Path(mpath).parent.mkdir(parents = True, exist_ok=True)
        
        if save_model:
            reg.save_model(mpath)

        self.fitted_model = reg
            
    def predict(self, X_test):

        if self.fitted_model == None:
            try:
                self.load_model() #TODO: make it try: except: for loading this model. 
            except:
                raise FileNotFoundError(f"mos model path not found: {self.mpath}")

        X_test  = convert_to_dataframe(X_test)
        X_test_DM = xgb.DMatrix(X_test)

        preds = self.fitted_model.predict(X_test_DM)

        preds = xr.DataArray(
             data = preds,
             dims = 'time',
             coords = {'time': X_test.index}
        ).to_dataset(name = 'mos')

        # Correct for less than zero preds.
        if self.varname == 'mean_sfc_dw_sw_flux':
            preds['mos'] = xr.where(preds['mos']<0, 0, preds['mos'])
            #preds['mos'] = xr.where(preds['mos']> X_test['climatology']*1.5, X_test['climatology']*1.5, preds['mos'])

        preds.attrs['model'] = 'MOS-xgboost'

        return preds

    def load_model(self, mpath=None):
        reg = xgb.Booster()
        if mpath == None:
            _logger.info(f"imputation model path: {self.mpath}")
            loaded_model = xgb.Booster(model_file=self.mpath)
        else:
            loaded_model = xgb.Booster(model_file=mpath)

        self.fitted_model = loaded_model
    
    def impute_obs(self, obs, X, save=False, imputed_obs_data_dir=None):
        
        # Get the name of the observed variable that needs to be imputed.
        obs_var = list(obs.data_vars)[0]

        # Make sure data is in correct format.
        X = convert_to_dataframe(X)
        first_timestep = pd.to_datetime(X.index.values[0])
        last_timestep = pd.to_datetime(X.index.values[-1])

        # Subset the obs based on the predictors.
        _logger.info(f'Imputing from {first_timestep.strftime("%Y%m%d %H:%M")} '
                     f'to {last_timestep.strftime("%Y%m%d %H:%M")} UTC')
        obs = obs.sel(time = slice(first_timestep, last_timestep))

        # Print out a quick summary of how much imputation is being done. 
        no_nans = xr.where(np.isnan(obs),1,0)[obs_var].sum().values
        size_dataset = len(obs[obs_var].values)
        percent_nans = no_nans/size_dataset

        _logger.info(f'There are {no_nans} in this dataset for {obs_var} out of {size_dataset} '
                     f'observations {percent_nans:.1%} is NaN.')

        # Run the imputation, turn into a xarray dataset.
        imputation = self.predict(X)

        # imputation = xr.DataArray(
        #      data = imputation,
        #      dims = 'time',
        #      coords = {'time': X.index}
        # ).to_dataset(name = 'imputation')

        # Melt the imputation into the obs using "xr.where"
        combined_obs_imputation = xr.merge([imputation, obs])
        imputed_obs = xr.where(
            np.isnan(combined_obs_imputation[obs_var]), 
            combined_obs_imputation['mos'], 
            combined_obs_imputation[obs_var]
            )

        # We subset the imputed obs based on the first and last times of the predictors.
        imputed_obs = imputed_obs.sel(time = slice(imputation.time.values[0], imputation.time.values[-1]))
        imputed_obs = imputed_obs.to_dataset(name = f'imputed_{obs_var}')

        # Check to make sure that all NaNs are dropped.
        check_imputation = imputed_obs.dropna('time')

        assert len(imputed_obs.time.values) == len(check_imputation.time.values), "There are still NaNs in the imputed dataset!"

        if save:
            imputed_obs_csv = imputed_obs.to_dataframe()
            if imputed_obs_data_dir is None:
                # use default directory
                output_dir = self.imputed_obs_data_dir
            else:
                # use input directory
                output_dir = imputed_obs_data_dir
            save_name = os.path.join(output_dir, f'obs_{self.varname}_{self.loc}_imputed.csv')
            _logger.info(f'----------> Saving imputed data to {save_name}')
            imputed_obs_csv.to_csv(save_name)


        # Add metadata.
        imputed_obs.attrs['imputation_method'] = 'MOS-xgboost'

        return imputed_obs
