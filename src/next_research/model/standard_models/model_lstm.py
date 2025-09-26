import torch
from darts.dataprocessing.transformers import Scaler
from darts.models import RNNModel
from darts.utils.likelihood_models import QuantileRegression
from torch.optim.lr_scheduler import ReduceLROnPlateau

import os
import yaml
import pathlib

from next_research.utils.data_procesing import convert_to_timeseries

class LSTM:

    def __init__(self, varname, loc, experiment=None):
        self.model_name = "lstm"
        self.config = {}
        self.varname = varname
        self.loc = loc
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1]
        # root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[2]
        model_config_file = lib_path/f"config/{self.model_name}.yaml"
        # load configurations
        with open(model_config_file) as f:
            self.config["model_params"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        root_path = self.config["model_params"]["root_path"]
        self.model_params = self.config["model_params"]["model_params"]
        self.model_params['likelihood'] = QuantileRegression([0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95])
        self.model_params['optimizer_kwargs'] = {"lr": float(1e-4)}
        self.model_params['lr_scheduler_cls'] = ReduceLROnPlateau
        self.model_params['work_dir'] = os.path.join(root_path, "logs")
        if experiment is not None:
            self.model_params['model_name'] = f"{self.varname}_{self.loc}_lstm_{experiment}"
        else:
            self.model_params['model_name'] = f"{self.varname}_{self.loc}_lstm"
        
        self.model_folder = os.path.join(root_path, self.config["model_params"]["model_folder"])
        self.model_dir = os.path.join(self.model_folder, f"{self.loc}")
        self.mpath = os.path.join(self.model_dir, self.model_params['model_name'])
        
    def fit(self, series, past_covariates, future_covariates, val_series, val_past_covariates, val_future_covariates, model_params = None, GPU = False):

        series = convert_to_timeseries(series)
        past_covariates = convert_to_timeseries(past_covariates)
        future_covariates = convert_to_timeseries(future_covariates)
        val_series = convert_to_timeseries(val_series)
        val_past_covariates = convert_to_timeseries(val_past_covariates)
        val_future_covariates = convert_to_timeseries(val_future_covariates)
        if model_params == None:
            LSTM_params = self.model_params
        
        if GPU:
            LSTM_params['pl_trainer_kwargs'] = {"accelerator": "gpu", "devices": -1}
        
        model = RNNModel(**LSTM_params)

        model.fit(
            series = series,
            past_covariates = past_covariates,
            future_covariates= future_covariates, 
            val_series= val_series,
            val_past_covariates = val_past_covariates,
            val_future_covariates= val_future_covariates,
            verbose=True)
        print(f"have saved the model after training:{str(self.model_dir /  self.model_params['model_name'])}")
        model.save(str(self.model_dir /  self.model_params['model_name']))
    
        self.fitted_model = model
        
        return model
    
    def load_model(self, mpath = None, model_name = None):

        if mpath == None or model_name == None:
            loaded_model = RNNModel.load_from_checkpoint( 
                model_name=self.model_name,
                work_dir = self.mpath,
                map_location=torch.device('cpu') 
            )
        else:
            loaded_model = RNNModel.load_from_checkpoint( 
                model_name=model_name,
                work_dir = mpath,
                map_location=torch.device('cpu') 
            )   
        loaded_model.to_cpu()
        self.fitted_model = loaded_model
