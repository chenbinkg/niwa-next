import pandas as pd
import xarray as xr
import pathlib
import numpy as np
import darts

from next_research.model.standard_models import model_climatology, model_tft, model_nwp, model_mos, model_dlinear, model_lstm, model_xgb, model_tide, model_tsmixer, model_satellite

class Model:
    def __init__(self, varname, loc, model, experiment=None):
        self.model_name = model
        self.loc = loc
        self.varname = varname

        if model == 'climatology':
            self.model = model_climatology.Climatology(
                varname=self.varname, 
                loc = self.loc
            )
        elif model == 'mos': # bias-corrected NWP
            self.model = model_mos.MOS(
                varname=self.varname, 
                loc = self.loc
            )
        elif model == 'nwp':
            self.model = model_nwp.NWP(
                varname=self.varname, 
                loc = self.loc
            )
        elif model == 'satellite':
            self.model = model_satellite.Satellite(
                varname=self.varname, 
                loc = self.loc,
            )
        elif model == 'dlinear':
            self.model = model_dlinear.DLinear(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        elif model == 'lstm':
            self.model = model_lstm.LSTM(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        elif model == 'tft':
            self.model = model_tft.TFT(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        elif model == 'xgb':
            self.model = model_xgb.XGB(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        elif model == 'tide':
            self.model = model_tide.TiDE(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        elif model == 'tsmixer':
            self.model = model_tsmixer.TSMixer(
                varname=self.varname, 
                loc = self.loc,
                experiment = experiment
            )
        else:
            raise ValueError("Invalid model type.")
    
    def evaluate_model(self, y_test, X_test, stride = 10*24, baselines=True):

        if baselines:
            climo = model_climatology.Climatology(varname=self.varname, loc = self.loc).model.fit()
            nwp = model_nwp.NWP(varname=self.varname, loc = self.loc).model.fit()
            mos = model_mos.MOS(varname=self.varname, loc = self.loc).model.load()


        
    


            
