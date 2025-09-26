import torch
from darts.dataprocessing.transformers import Scaler
from darts.models import TiDEModel
from darts.utils.likelihood_models import QuantileRegression
from torch.optim.lr_scheduler import ReduceLROnPlateau

import os
import yaml
import pathlib

from next_research.utils.data_procesing import convert_to_timeseries

class TiDE:

    def __init__(self, varname, loc, experiment=None):
        self.model_name = "tide"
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
        self.model_params['optimizer_kwargs'] = {"lr": float(1e-3)}
        self.model_params['lr_scheduler_cls'] = ReduceLROnPlateau
        self.model_params['work_dir'] = os.path.join(root_path, "logs")
        # self.model_params["use_reversible_instance_norm"] = True # turn on Reversible Instance Normalization. 
        # https://openreview.net/forum?id=cGDAkQo1C0p
        if experiment is not None:
            self.model_params['model_name'] = f"{self.varname}_{self.loc}_{self.model_name}_{experiment}"
        else:
            self.model_params['model_name'] = f"{self.varname}_{self.loc}_{self.model_name}"
        
        self.model_folder = os.path.join(root_path, self.config["model_params"]["model_folder"])
        self.model_dir = os.path.join(self.model_folder, f"{self.loc}")
        self.mpath = os.path.join(self.model_dir, self.model_params["model_name"])
        self.mpath_relative = os.path.join(
            self.config["model_params"]["model_folder"],
            f"{self.loc}",
            self.model_params["model_name"]
        )
        os.makedirs(self.mpath, exist_ok=True)
        
        
    def fit(self, series, past_covariates, future_covariates, val_series, val_past_covariates, 
            val_future_covariates, model_params=None,  GPU=False):
        '''
        fit the model, all inputs are ts objects or list, assume scaling has already been applied
        '''
        TiDE_params = model_params
        if model_params == None:
            TiDE_params = self.model_params
        
        if GPU:
            TiDE_params['pl_trainer_kwargs'] = {"accelerator": "gpu", "devices": -1}
        
        model = TiDEModel(**TiDE_params)

        model.fit(
            series = series,
            past_covariates = past_covariates,
            future_covariates = future_covariates, 
            val_series = val_series,
            val_past_covariates = val_past_covariates,
            val_future_covariates = val_future_covariates,
            verbose=True)
        
        # model.save(str(self.mpath))
        print("have saved the model after training:", self.mpath)
        self.fitted_model = model
        
        return model
    
    def load_model(self, mpath=None, model_name=None):
        """
        load model from checkpoint
        """
        # loaded_model = TiDEModel.load(mpath, map_location=torch.device('cpu'))
        if mpath == None or model_name == None:
            loaded_model = TiDEModel.load_from_checkpoint( 
                model_name=self.model_name,
                work_dir = self.mpath,
                map_location=torch.device('cpu') 
            )
        else:
            loaded_model = TiDEModel.load_from_checkpoint( 
                model_name=model_name,
                work_dir = mpath,
                map_location=torch.device('cpu') 
            )   
        loaded_model.to_cpu()
        self.fitted_model = loaded_model

        return loaded_model
    
    def load(self, mpath):
        """
        load model directly from saved directory
        the directory needs to have both .pt and .ckpt files

        :param mpath: model path ends with .pt
        """
        try:
            model = TiDEModel.load(mpath)
            print(f"loaded model checkpoint from {mpath}")

            return model
        except ValueError:
            print(f"Error loading model file {mpath}")
            return None
        except FileNotFoundError:
            print(f"Model file not available at {mpath}")
            return None
