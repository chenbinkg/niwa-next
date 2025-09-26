import argparse
import pathlib





def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-csv",
        type=str,
        help="Path to the csv file that has the timeseries for training.",
    )

    parser.add_argument(
        "-opath",
        type=str,
        help="directory where you want to save the files"
    )

    args = parser.parse_args()
    opath = pathlib.Path(args.opath)

    import pandas as pd
    import numpy as np
    
    df = pd.read_csv(args.csv).set_index('time')
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
   

    print(f'<<-------- Loading in the csv: {args.csv}. Head:\n')
    print(df.head())

    import darts
    from darts.utils import missing_values
    from darts.timeseries import TimeSeries
    from darts.dataprocessing.transformers import Scaler
    from darts.utils.timeseries_generation import datetime_attribute_timeseries
    from darts.models import TFTModel
    from darts.utils.likelihood_models import QuantileRegression
    from darts.metrics import mape
    from darts.utils.model_selection import train_test_split as d_train_test_split
    import torch
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from pytorch_lightning.callbacks import EarlyStopping
    torch.set_float32_matmul_precision('medium')

    # Generate darts time series objects
    series = TimeSeries.from_dataframe(pd.DataFrame(df['imputed_obs']), fill_missing_dates=True, freq='10min')
    # nwp = TimeSeries.from_dataframe(pd.DataFrame(df.drop(columns=['imputed_obs', 'obs_sfc_wind_speed', 'imputation'])), fill_missing_dates=True, freq='10min')
    nwp = TimeSeries.from_dataframe(pd.DataFrame(df['imputation']), fill_missing_dates=True, freq='10min')

    # fill in any missing data.
    # TODO: Put in test for large data gaps here. 
    series = missing_values.fill_missing_values(series)
    nwp= missing_values.fill_missing_values(nwp)

    
    # define splits in the data for testing, training, validation 
    # TODO: make these not aribitrary (i.e. 70, 20, 10 training, testing, validation split)
    training_cutoff = pd.Timestamp("20180101")
    validation_cutoff = pd.Timestamp("20180601")


    y_train, y_val = series.split_after(training_cutoff)
    X_train, X_val = nwp.split_after(training_cutoff)
    y_val, y_test = y_val.split_after(validation_cutoff)
    X_val, X_test = X_val.split_after(validation_cutoff)

    obs_scaler = Scaler()

    y_train_scaled = obs_scaler.fit_transform(y_train).astype(np.float32)
    y_val_scaled = obs_scaler.transform(y_val).astype(np.float32)
    y_test_scaled = obs_scaler.transform(y_test).astype(np.float32)

    nwp_scaler = Scaler()

    X_train_scaled = nwp_scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = nwp_scaler.transform(X_val).astype(np.float32)
    X_test_scaled = nwp_scaler.transform(X_test).astype(np.float32)


    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        min_delta=0.1,
        mode='min',
    )

    params_TFT = dict(
        input_chunk_length=6*24,
        output_chunk_length=6*12,
        model_name = 'TFT_test',
        work_dir = '/nesi/project/niwa03156/meyerstj/tensorboard/',
        hidden_size=64,
        lstm_layers=1,
        num_attention_heads=4,
        dropout=0.2,
        batch_size=1024,
        n_epochs=70,
        add_relative_index=False,
        add_encoders=None,
        likelihood=QuantileRegression(quantiles=[0.01, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.99]),
        optimizer_cls = torch.optim.Adam,
        optimizer_kwargs={'lr':1e-3 },
        lr_scheduler_cls = ReduceLROnPlateau,
        lr_scheduler_kwargs = {'patience':5, 'factor':0.5, 'verbose':True},
        random_state=0,
        log_tensorboard = True,
        force_reset = True,
        save_checkpoints=True,
        pl_trainer_kwargs={
            "accelerator": "gpu",
            "devices": [0], 
            # "callbacks": [early_stopping]
        }
    )


    # Model
    model = TFTModel(**params_TFT)

    print(f'Model summary:\n{model}')

    model.fit(
        series = y_train_scaled,
        future_covariates=X_train_scaled, 
        val_series=y_val_scaled,
        val_future_covariates=X_val_scaled,
        verbose=True)

    model.save('/nesi/project/niwa03156/meyerstj/projects/nowcasting/models/TFT_test.pt')

if __name__ == '__main__':
    main()