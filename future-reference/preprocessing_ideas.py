# Idea 1: Add heading as feature
import numpy as np
import pandas as pd

FEATURES = ["lat", "lon", "sog", "cog_sin", "cog_cos", "heading_sin", "heading_cos"]


def load_ais_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["# Timestamp"], dayfirst=True, low_memory=False)
    df.rename(
        columns={
            "# Timestamp": "timestamp",
            "MMSI": "mmsi",
            "Latitude": "lat",
            "Longitude": "lon",
            "SOG": "sog",
            "COG": "cog",
            "Heading": "heading",
        },
        inplace=True,
    )

    keep_cols = [
        "timestamp",
        "mmsi",
        "lat",
        "lon",
        "sog",
        "cog",
        "heading",
    ]
    return df[keep_cols]


def remove_noise_and_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["sog"] <= MAX_SOG_KN]  # type: ignore
    df = df[df["cog"].between(0.0, 360.0)]

    # Insert
    df = df[df["heading"].between(0.0, 360.0) | (df["heading"] == 511)].copy()
    df["heading"] = df["heading"].replace(511, np.nan)

    df = df.dropna(subset=["lat", "lon", "sog", "cog"])
    df.drop_duplicates(subset=["mmsi", "timestamp"], inplace=True)

    return df


def _resample_trajectory(group: pd.DataFrame) -> pd.DataFrame:
    g = group.set_index("timestamp").sort_index()

    # Adjust
    g = g[["lat", "lon", "sog", "cog", "heading"]]

    g = g.resample(RESAMPLE_FREQ).mean()  # type: ignore
    g = g.interpolate(method="linear", limit=5)
    g = g.dropna()

    g["mmsi"] = group["mmsi"].iloc[0]
    g["traj_uid"] = group.name

    return g.reset_index()


def encode_circular_features(df: pd.DataFrame) -> pd.DataFrame:
    # Adjust
    for col in ["cog", "heading"]:
        if col in df.columns:
            rad = np.deg2rad(df[col])
            df[f"{col}_sin"] = np.sin(rad)
            df[f"{col}_cos"] = np.cos(rad)
    df.drop(columns=["cog", "heading"], inplace=True)
    return df


# Idea 2: Remove stationary vessels
PASSIVE_NAV_STATUS = {"At anchor", "Moored"}


def load_ais_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["# Timestamp"], dayfirst=True, low_memory=False)
    df.rename(
        columns={
            "# Timestamp": "timestamp",
            "MMSI": "mmsi",
            "Latitude": "lat",
            "Longitude": "lon",
            "SOG": "sog",
            "COG": "cog",
            "Heading": "heading",
            "Navigational status": "nav_status",
        },
        inplace=True,
    )

    keep_cols = [
        "timestamp",
        "mmsi",
        "lat",
        "lon",
        "sog",
        "cog",
        "heading",
        "nav_status",
    ]
    return df[keep_cols]


def remove_stationary_vessels(df: pd.DataFrame) -> pd.DataFrame:
    # Insert
    df = df[~df["nav_status"].isin(PASSIVE_NAV_STATUS)]

    df = df[df["sog"] >= MIN_SOG_KN]  # type: ignore
    return df


# Idea 3: Filter short trajectories after resampling


def resample_all(df: pd.DataFrame) -> pd.DataFrame:
    df_resampled = (
        df.groupby("traj_uid", group_keys=False)
        .apply(_resample_trajectory, include_groups=False)  # type: ignore
        .reset_index(drop=True)
    )

    # Remove short trajectories -> Insert
    counts = df_resampled.groupby("traj_uid").size()
    valid = counts[counts >= 5].index

    return df_resampled[df_resampled["traj_uid"].isin(valid)]


# Idea 4: Transform lat/lon to local coordinates x/y

EARTH_RADIUS_M = 6_371_000.0
REF_LAT = (ROI["lat_min"] + ROI["lat_max"]) / 2  # type: ignore
REF_LON = (ROI["lon_min"] + ROI["lon_max"]) / 2  # type: ignore


def latlon_to_local_xy(df: pd.DataFrame) -> pd.DataFrame:
    """Equirectangular projection centred on the ROI midpoint. Units: metres."""
    lat_rad = np.deg2rad(df["lat"])
    ref_lat_rad = np.deg2rad(REF_LAT)
    df["x"] = (
        (np.deg2rad(df["lon"]) - np.deg2rad(REF_LON))
        * np.cos(ref_lat_rad)
        * EARTH_RADIUS_M
    )
    df["y"] = (lat_rad - ref_lat_rad) * EARTH_RADIUS_M
    return df
