import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from climanet.dataset import DataLoaderConfig, STDataset
from climanet.predict import PredictionConfig, predict_monthly_var
from climanet.utils import (
    configure_compute_resources,
    load_model,
    read_st_data,
    set_seed,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=str,
        default=Path("./run_dir").resolve(),
    )
    parser.add_argument(
        "--prepared-data-dir",
        type=str,
        default=Path("./data").resolve(),
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default=Path("./data").resolve(),
    )
    parser.add_argument(
        "--lsm-dir",
        type=str,
        default=Path("./data").resolve(),
    )
    parser.add_argument(
        "--raw-data-folder",
        type=str,
        default=Path("./data").resolve(),
    )
    args = parser.parse_args()

    var_name = "tos"  # or "prw"
    device = "cuda"
    prepared_data_dir = Path(args.prepared_data_dir).resolve()
    lsm_dir = Path(args.lsm_dir).resolve()
    train_dir = Path(args.train_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    raw_data_folder = Path(args.raw_data_folder).resolve()

    # set the random seed for reproducibility
    set_seed()

    # Load the trained model for prediction
    model_path = train_dir / "best_model.pth"
    model = load_model(model_path, device)
    model_patch_size = model.config["patch_size"]
    STD_TRAIN = float(model.config["target_scale"])
    print(f"STD_TRAIN: {STD_TRAIN}")

    # Build dataset for training and validation
    lsm_file_path = lsm_dir / "era5_lsm_bool.nc"  # or "era5_lsm_bool_05deg.nc" for prw
    lsm_mask = xr.open_dataset(lsm_file_path)["lsm"]  # make sure is dask array

    # For prw, crop the lsm_mask to match the lat extent of the data
    if var_name == "prw":
        lsm_mask = lsm_mask.sel(lat=slice(-79.75, 79.75))

    predict_year = 2022
    data = read_st_data(data_path=f"{prepared_data_dir}/{predict_year}", var_name=var_name)
    input_da, input_da_nan_mask, monthly_da, padded_days_mask, time_features = data

    monthly_da_norm = monthly_da / STD_TRAIN
    monthly_shape = monthly_da.shape[1:]  # the whole dataset
    # crop_size = (1, *monthly_shape)  # this gives gpu oom
    crop_size = (1, monthly_da.shape[1], monthly_da.shape[2] // 2)

    dataset_test = STDataset(
        input_da=input_da,
        input_da_nan_mask=input_da_nan_mask,
        monthly_da=monthly_da_norm,
        padded_days_mask=padded_days_mask,
        time_features=time_features,
        land_mask=lsm_mask,
        crop_size=crop_size,
        stride=None,  # no overlap for prediction
        model_patch_size=model_patch_size,
        verbose=False,
        load_lazy=False,  # load all data into memory for prediction 1 year
    )

    # Build the dataloader config
    dataloader_num_workers = 10  # adjust if needed
    use_cuda = device == "cuda"
    dataloader_config = DataLoaderConfig(
        batch_size=1, # adjust if OOM issue, monthly batch
        shuffle=False,  # for prediction and reconstruction, it should be False
        num_workers=dataloader_num_workers,
        pin_memory=use_cuda,
        persistent_workers=True,
        device=device,
        multiprocessing_context=None,  # one year fits in memory
    )

    # move the model to GPU and configure compute resources
    model = configure_compute_resources(
        model,
        device=device,
        compute_threads=None,  # on gpu, it is not used
        dataloader_num_workers=dataloader_num_workers
    )

    # Training configuration# create prediction config
    prediction_config = PredictionConfig(
        calculate_residuals=True,
        return_numpy=False,
        save_predictions=True,
        return_loss=False,
        device=device,
        verbose=False,
        store_logs=False,
    )

    # Predict residuals
    predictions_res = predict_monthly_var(
        model=model,
        dataset=dataset_test,
        dataloader_config=dataloader_config,
        prediction_config=prediction_config,
        run_dir=run_dir,
    )

    # add residuals to the averaged monthly data
    # load hourly data
    files = sorted(raw_data_folder.glob(f"{predict_year}*_hr_ERA5dc_masked_{var_name}.nc"))
    input_data = xr.open_mfdataset(files)
    input_data = input_data.sortby("lat")  # this is needed for prw

    # load prediction residuals
    files = sorted(run_dir.glob(f"{predict_year}*_{var_name}_prediction_residual.nc"))
    predictions_res = xr.open_mfdataset(files)

    # add residuals to the averaged monthly data
    input_data_averaged = input_data.resample({"time": "MS"}).mean(skipna=True)
    input_data_averaged["time"] = predictions_res["time"]
    adjusted_data = input_data_averaged[var_name] + predictions_res

    # save the adjusted data to a new NetCDF file, one file per month
    times = adjusted_data.coords["time"].values

    for t in times:
        time_str = np.datetime_as_string(t, unit="M").replace("-", "")
        file_name = f"{run_dir}/{time_str}_{var_name}_prediction.nc"
        adjusted_data.sel(time=[t]).to_netcdf(file_name)
