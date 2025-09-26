import pandas as pd
import xarray as xr
import numpy as np
import darts

from next_research.data_processing.next_data import NextData
from next_research.inference.load_himawari import LoadHimawari

class Satellite:
    def __init__(self, loc, varname):

        self.varname = varname
        self.loc = loc
        self.nextdata = NextData(varname = self.varname, loc = self.loc)
        

    def fit(
            self, 
            latest_obs=False, 
            extracted_satellite_dir=None,
            extract_method="svd", 
            himawari_bands=["B03", "B09", "B13"],
            svd_n_components=100, 
            ):
        '''
        retrieve extracted himawari data
        for inference, run feature extraction on postprocessed data
        in operational directory and return xarray
        '''
        if latest_obs:
            self.fitted_model = self.retrieve_himawari(
                extracted_satellite_dir=extracted_satellite_dir,
                extract_method=extract_method,
                himawari_bands=himawari_bands,
                svd_n_components=svd_n_components
                )
        else:
            try:
                self.nextdata.hima_data
            except AttributeError as e:
                print('Compiling Himawari data')
                # transform csv into xarray
                self.nextdata.load_himawari(
                    extract_method=extract_method,
                    himawari_bands=himawari_bands,
                    svd_n_components=svd_n_components
                    )
            # drop the obs
            self.fitted_model = self.nextdata.hima_data

    def retrieve_himawari(
            self, 
            extracted_satellite_dir, 
            extract_method="svd",
            himawari_bands=["B03", "B09", "B13"],
            svd_n_components=100
            ):
        '''
        Retrieves the latest himawari from the operational directory. 
        Returns a timeseries of himawari features, at 10 minutely. 
        This is part of inference script
        '''
        load_data = LoadHimawari(extracted_satellite_dir)
        try:
            load_data.load_himawari(
                extract_method=extract_method,
                himawari_bands=himawari_bands,
                svd_n_components=svd_n_components
                ) # load features into xarray
        except Exception as e:
            print(f'Compiling Himawari data failed: {e}')
        self.fitted_model = load_data.hima_data
    
    def predict(self, X_test):
        '''
        align with input time frame
        '''
        # preds = self.fitted_model.sel(time = slice(start_time, end_time))
        preds, _ = xr.align(self.fitted_model, X_test)

        preds.attrs['satellite'] = 'Himawari'

        return preds
