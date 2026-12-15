import argparse
from pathlib import Path

import xarray as xr
from dask.distributed import Client, LocalCluster

from climanet.utils import data_preparation

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--storage-path",
        type=str,
        default=Path("./tune_results").resolve(),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=Path("./data").resolve(),
    )
    args = parser.parse_args()

    data_folder = Path(args.data_dir).resolve()
    run_dir = Path(args.storage_path).resolve()
    var_name = "tos"  # or "prw"

    years = [2018, 2019, 2020, 2021, 2022]

    # Set up Dask cluster
    cluster = LocalCluster(
        n_workers=32,
        threads_per_worker=1,
        memory_limit="7GB",
        processes=True,
    )

    client = Client(cluster)
    print(client)

    # loop over years
    for year in years:
        file_name_pattern = "ERA5"

        if var_name == "tos":
            file_name_pattern = "ERA5dc"  # data with diurnal cycle

        hourly_files = [
            f for f in data_folder.glob(f"*_hr_{file_name_pattern}_masked_{var_name}.nc")
            if int(f.name[:4]) == year
        ]
        print(f"Hourly files: {hourly_files}")

        monthly_files = [
            f for f in data_folder.glob(f"*_mon_{file_name_pattern}_full_{var_name}.nc")
            if int(f.name[:4]) == year
        ]
        print(f"Monthly files: {monthly_files}")

        # read data: lazy
        with xr.open_mfdataset(sorted(hourly_files)) as input_data, \
             xr.open_mfdataset(sorted(monthly_files)) as monthly_data:

            # sort lat values, this is needed for watervapor
            input_data = input_data.sortby("lat")
            monthly_data = monthly_data.sortby("lat")

            input_data_year = input_data[var_name]
            monthly_data_year = monthly_data[var_name]

            # create subfolder for each year
            run_dir_year = run_dir / f"{year}"
            run_dir_year.mkdir(parents=True, exist_ok=True)

            # prepare data
            _ = data_preparation(
                input_data_year,
                monthly_data_year,
                run_dir=run_dir_year,
                calculate_residuals=True,
                is_hourly=True,
                save_to_zarr=True,
            )
        print(f"Data preparation for year {year} completed.")

    client.close()
    cluster.close()
