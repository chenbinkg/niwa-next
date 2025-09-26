import pandas as pd
import xarray as xr
import numpy as np
import darts

from next_research.data_processing.next_data import NextData
from next_research.inference.load_nzcsm import LoadNZCSM


class NWP:
    def __init__(self, loc, varname):

        self.varname = varname
        self.loc = loc
        self.nextdata = NextData(varname = self.varname, loc = self.loc)
        

    def fit(self, latest_forecast = False, extracted_nzcsm_dir=None):
        
        if latest_forecast:
            fitted_model = self.retrieve_nwp(extracted_nzcsm_dir)
        else:
            try:
                self.nextdata.extracted_nzra
            except AttributeError as e:
                print('Compiling NZRA data')
                self.nextdata.load_nzra()
            
            cutoff_slice = slice('2013-02-10', None) # There is missing NZRA data prior to this. We can fix this later.

            # drop the obs
            fitted_model = self.nextdata.extracted_nzra.sel(time = cutoff_slice)
        
        if self.nextdata.nzra_extract_method != "svd":
            # convert nzra map to lat, lon features by time using pivotting
            data_arrays = []
            for var in list(fitted_model.data_vars):
                if "latitude" in fitted_model[var].coords and "longitude" in fitted_model[var].coords:
                    _ = fitted_model[var].to_dataframe().reset_index().pivot(
                                index="time",
                                columns=["latitude", "longitude"], 
                                values=[var]
                                )
                    
                    _.columns = [f"{i}_Lat{lat}_Lon{lon}" for i, lat, lon in _.columns]
                    data_arrays.append(_.to_xarray())
                else:
                    data_arrays.append(fitted_model[var])
            fitted_model = xr.merge(data_arrays)
        self.fitted_model = fitted_model

    def retrieve_nwp(self, extracted_nzcsm_dir):
        '''
        Retrieves the latest NZCSM from the operational directory. Stitches models together to make a timeseries of the last 24 hours of NZCSM by a weighted average,
        with a preference on latest initiation times. Returns a timeseries of NWP at a location and for a surrounding grid, interpolated to 10 minutely. 

        TODO: Make the attribute 'modelling_system' == NZCSM
        '''
        load_data = LoadNZCSM(extracted_nzcsm_dir)
        try:
            load_data.load_nzcsm(self.loc, self.varname)
            return load_data.extracted_nzcsm
        except Exception as e:
            print(f'Compiling NZCSM data failed: {e}')
    
    def predict(self, X_test):
        if type(X_test) == xr.core.dataset.Dataset:
            if 'time' not in list(X_test.coords):
                raise AttributeError('time must be a dimension of the xarray dataset.')
            start_time = pd.to_datetime(X_test.time.values[0])
            end_time = pd.to_datetime(X_test.time.values[-1])
        elif type(X_test) == pd.core.frame.DataFrame:
            if X_test.index.name != 'time':
                raise AttributeError('time must be the index of the pandas dataframe')
            start_time = pd.to_datetime(X_test.index.values[0])
            end_time = pd.to_datetime(X_test.index.values[-1])
            X_test = X_test.to_xarray()
        elif type(X_test) == darts.timeseries.TimeSeries:
            X_test = X_test.data_array()
            start_time = pd.to_datetime(X_test.time.values[0])
            end_time = pd.to_datetime(X_test.time.values[-1])
        # preds = self.fitted_model.sel(time = slice(start_time, end_time))
        preds, _ = xr.align(self.fitted_model, X_test)

        preds.attrs['model'] = 'NWP'

        return preds
