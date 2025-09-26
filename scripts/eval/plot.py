from packaging import version
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
import scipy
import tensorboard as tb
import matplotlib.pyplot as plt
import glob
import argparse
import os
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def plot_scatters(x1, y1, x2, y2, target, file_name):
    fig_height = 8*1
    fig_width = 8*1
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
    # x = df_val[train_target].values
    # y = df_val["pred"].values
    #         f, ax = plt.subplots()
    ax.scatter(x1, y1, color="tab:red")
    #         m, b = np.polyfit(x, y, deg=1)
    m, b, r_value, p_value, std_err = scipy.stats.linregress(x1, y1)
    ax.plot(x1, m*x1+b, color="tab:red")
    ax.text(0.02,0.93,'R^2(mos) = %0.2f' % r_value**2, color="tab:red", transform=ax.transAxes, fontsize=18)
    
    ax.scatter(x2, y2, color="tab:blue")
    #         m, b = np.polyfit(x, y, deg=1)
    m, b, r_value, p_value, std_err = scipy.stats.linregress(x2, y2)
    ax.plot(x2, m*x2+b, color="tab:blue")
    ax.text(0.7,0.93,'R^2(next) = %0.2f' % r_value**2, color="tab:blue", transform=ax.transAxes, fontsize=18)
    ax.set_title(f"Actual vs Prediction Correlation: {target}", fontsize=18)
    ax.set_ylabel("Forecasts", fontsize=16)
    ax.set_xlabel("Observation", fontsize=16)
    plt.tight_layout()
    plt.savefig(file_name)
    plt.close()
    return 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-varname",
        type=str,
        help="Which variable to train"
    )
    args = parser.parse_args()
    varname = args.varname
    dir_name = "/nesi/project/niwa03661/renewables/next/next_research/plots"
    # varname = "sfc_windspeed"
    forecast_mean = f"{varname}_avg"
    forecast_25pct = f"{varname}_0.25"
    forecast_75pct = f"{varname}_0.75"
    files = glob.glob(f"/nesi/project/niwa03661/renewables/next/next_research/data/model/mos/{varname}_*_tft_results.csv")
    for file in files:
        df = pd.read_csv(file)
        df.index = pd.to_datetime(df["time"])
        title = file.split("/")[-1].split(".csv")[0]
        loc = title.split("_")[-3]
        
        # plot scatter diagram
        scatter_plot_name = f"{loc}_{varname}_scatter.png"
        plot_scatters(
            x1=df[varname], 
            y1=df["mos"],
            x2=df[varname], 
            y2=df[forecast_mean],
            target=varname,
            file_name=os.path.join(dir_name, scatter_plot_name)
        )
        
        # plot Error Histogram
        histogram_plot_name = f"{loc}_{varname}_error_histogram.png"
        df["next_pred_error"] = df[forecast_mean] - df[varname]
        df["mos_pred_error"] = df["mos"] - df[varname]
        df["next_better_off"] = np.where(df["climatology"]!=0, np.where(abs(df["mos_pred_error"])>abs(df["next_pred_error"]), 1, -1), 0)
        fig, ax = plt.subplots(figsize=(10, 6))
        df[df["next_better_off"]!=0]["mos_pred_error"].hist(bins=30, ax=ax, color="tab:red", label="mos_pred_error")
        df[df["next_better_off"]!=0]["next_pred_error"].hist(bins=30, ax=ax, color="tab:blue", label="next_pred_error", alpha=0.6)
        plt.title(f"{loc} {varname} Forecast Error Histogram", fontsize=18)
        plt.xlabel("Forecast Error", fontsize=16)
        plt.ylabel("Counts", fontsize=16)
        plt.legend(fontsize=15)
        plt.savefig(os.path.join(dir_name, histogram_plot_name))
        plt.close()
        
        # plot MAE against lead time minutes
        mae_plot_name = f"{loc}_{varname}_mae.png"
        lead_time = np.arange(10,(72+1)*10,10)
        df["lead_time_minutes"] = list(lead_time)*(df.shape[0]//len(lead_time))
        df["next_MAE"] = abs(df["next_pred_error"])
        df["mos_MAE"] = abs(df["mos_pred_error"])
        fig, ax = plt.subplots(figsize=(13, 5))
        df.groupby(["lead_time_minutes"])[['mos_MAE']].mean().plot(figsize=(13,5), marker="x", ax=ax, color="tab:red")
        df.groupby(["lead_time_minutes"])[['next_MAE']].mean().plot(figsize=(13,5), marker="x", ax=ax, color="tab:blue")
        plt.title(f"{loc} {varname} Forecast Error", fontsize=18)
        plt.ylabel("Mean Absolute Error", fontsize=16)
        plt.xlabel("Lead Time in Minutes", fontsize=16)
        plt.legend(fontsize=15)
        plt.savefig(os.path.join(dir_name, mae_plot_name))
        plt.close()
        
        # plot trend
        trend_plot_name = f"{loc}_{varname}_trend_sample.png"
        fig, ax = plt.subplots(figsize=(13, 5))
        sample_plots = 1000
        df.rename(
            columns={
            varname: "observed",
            forecast_mean: "next",
            forecast_25pct: "next_25%",
            forecast_75pct: "next_75%"},
        inplace=True)
        df[['observed']].iloc[0:sample_plots].plot(color="tab:orange", label="observed", ax=ax)
    #     df[['next_25%']].iloc[0:sample_plots].plot(color="tab:blue", ls="-.", label="next_25%", ax=ax)
    #     df[['next_75%']].iloc[0:sample_plots].plot(color="tab:blue", ls="-.", label="next_75%", ax=ax)
        df[['mos']].iloc[0:sample_plots].plot(color="tab:red", label="mos", ax=ax)
        ax.fill_between(
            x=df.iloc[0:sample_plots].index,
            y1=df.iloc[0:sample_plots]['next_25%'],
            y2=df.iloc[0:sample_plots]['next_75%'], 
            color='tab:blue', alpha=0.5)
        df[['next']].iloc[0:sample_plots].plot(color="tab:blue", label="next", ax=ax)
        plt.title(f"{loc} {varname} Time Trend Comparison", fontsize=18)
        plt.ylabel(f"{varname}", fontsize=16)
        plt.xlabel("Date Time", fontsize=16)
        plt.legend(fontsize=15)
        plt.tight_layout()
        plt.savefig(os.path.join(dir_name, trend_plot_name))
        plt.close()
        
        # plot learning curves
        log_files = glob.glob(f"/nesi/project/niwa03661/renewables/next/next_research/logs/{varname}_{loc}_tft/logs/events.out.tfevents.*.0")
        for log_file in log_files:
            acc = EventAccumulator(
                log_file
            )
            acc.Reload()
            if "train_loss" in acc.Tags()["scalars"]:
                train_loss = pd.DataFrame(acc.Scalars("train_loss")).set_index("step").rename(columns={"value":"train_loss"})
                val_loss = pd.DataFrame(acc.Scalars("val_loss")).set_index("step").rename(columns={"value":"val_loss"})
                # plot learning curves
                lc_plot_name = f"{loc}_{varname}_learning_curves.png"
                fig, ax = plt.subplots(figsize=(8, 5))
                train_loss[['train_loss']].plot(color="tab:orange", label="train", ax=ax)
                val_loss[['val_loss']].plot(color="tab:blue", label="val", ax=ax)
                plt.title(f"{loc} {varname} {model} Learning Curves", fontsize=18)
                plt.xlabel("Time Step", fontsize=16)
                plt.ylabel("Loss", fontsize=16)
                plt.legend(fontsize=15)
                plt.tight_layout()
            #     plt.show()
                plt.savefig(os.path.join(dir_name, lc_plot_name))
                plt.close()