import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

# region Constants

ROI = dict(lat_min=54.5, lat_max=56.0, lon_min=13.0, lon_max=16.0)

RESAMPLE_FREQ = "2min"
MAX_SOG_KN = 38.9  # ~ 20 m/s
MIN_SOG_KN = 0.5  # below this vessel is effectively stationary
GAP_THRESHOLD_MIN = 15
MIN_TRAJ_LEN_MIN = 10
MAX_TRAJ_LEN_HOURS = 12
MIN_POINTS_AFTER_RESAMPLE = 5

# Fixed sequence length fed to the model (steps × features).
# At 2-min resampling: 150 steps ≈ 5 h, covering the DTU dataset median.
SEQ_LEN = 150

# Sliding window stride for training sequences
STRIDE = SEQ_LEN // 2

PASSIVE_NAV_STATUS = {"At anchor", "Moored"}

FEATURE_SETS = {
    # default: 7 kinematic features (the published model)
    "base7": ["sog", "cog_sin", "cog_cos", "heading_sin", "heading_cos", "rot", "acc"],
    # ablation D: drop the motion derivatives (rate of turn + acceleration)
    "no_derivatives": ["sog", "cog_sin", "cog_cos", "heading_sin", "heading_cos"],
    # ablation A: add raw position back in
    "with_position": [
        "sog",
        "cog_sin",
        "cog_cos",
        "heading_sin",
        "heading_cos",
        "rot",
        "acc",
        "lat",
        "lon",
    ],
}

# endregion


# region Load AIS data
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


def load_multiple_csvs(paths: list[str]) -> pd.DataFrame:
    return pd.concat([load_ais_csv(p) for p in paths], ignore_index=True)


# endregion

# region Filtering


def filter_stationary_vessels(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["nav_status"].isin(PASSIVE_NAV_STATUS)]
    df = df[df["sog"] >= MIN_SOG_KN]
    return df


def filter_region(df: pd.DataFrame, keep_position: bool = False) -> pd.DataFrame:
    df = df[
        df["lat"].between(ROI["lat_min"], ROI["lat_max"])
        & df["lon"].between(ROI["lon_min"], ROI["lon_max"])
    ]
    if not keep_position:
        df = df.drop(columns=["lat", "lon"])
    return df


def remove_noise_and_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["sog"] <= MAX_SOG_KN]
    df = df[df["cog"].between(0.0, 360.0)]

    df = df[df["heading"].between(0.0, 360.0) | (df["heading"] == 511)].copy()
    df["heading"] = df["heading"].replace(511, np.nan)

    df = df.dropna(subset=["sog", "cog"])
    df.drop_duplicates(subset=["mmsi", "timestamp"], inplace=True)

    return df


# endregion

# region Segmentation


def _get_trajectory_duration(df: pd.DataFrame) -> pd.DataFrame:
    df["duration_min"] = df.groupby("traj_uid")["timestamp"].transform(
        lambda t: (t.max() - t.min()).total_seconds() / 60.0
    )
    return df[df["duration_min"] >= MIN_TRAJ_LEN_MIN]


def segment_trajectories(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.sort_values(["mmsi", "timestamp"])

    # Split trajectories with 15 min gap
    df["time_gap"] = df.groupby("mmsi")["timestamp"].diff().dt.total_seconds() / 60.0
    df["new_segment"] = df["time_gap"].isna() | (df["time_gap"] > GAP_THRESHOLD_MIN)

    df["traj_id"] = df.groupby("mmsi")["new_segment"].cumsum()
    df["traj_uid"] = df["mmsi"].astype(str) + "_" + df["traj_id"].astype(str)

    df = _get_trajectory_duration(df)

    # Split trajectories longer than MAX_TRAJ_LEN_MIN into fixed-length windows
    elapsed_hours = df.groupby("traj_uid")["timestamp"].transform(
        lambda t: (t - t.min()).dt.total_seconds() / 3600
    )
    df["long_seg"] = (elapsed_hours // MAX_TRAJ_LEN_HOURS).astype(int)
    df["traj_uid"] = df["traj_uid"] + "_part_" + df["long_seg"].astype(str)

    df = _get_trajectory_duration(df)

    return df.drop(columns=["time_gap", "new_segment", "traj_id", "long_seg"])


# endregion

# region Resampling


def _resample_trajectory(
    group: pd.DataFrame, keep_position: bool = False
) -> pd.DataFrame:
    cols = ["sog", "cog", "heading"]
    if keep_position:
        cols = cols + ["lat", "lon"]

    g = group.set_index("timestamp").sort_index()
    g = g[cols]

    g = g.resample(RESAMPLE_FREQ).mean()
    g = g.interpolate(method="linear", limit=5)
    g = g.dropna(subset=["sog", "cog"])

    g["mmsi"] = group["mmsi"].iloc[0]
    g["traj_uid"] = group.name

    return g.reset_index()


def resample_all(df: pd.DataFrame, keep_position: bool = False) -> pd.DataFrame:
    df_resampled = (
        df.groupby("traj_uid", group_keys=False)
        .apply(lambda g: _resample_trajectory(g, keep_position), include_groups=False)
        .reset_index(drop=True)
    )

    counts = df_resampled.groupby("traj_uid").size()
    valid = counts[counts >= MIN_POINTS_AFTER_RESAMPLE].index
    return df_resampled[df_resampled["traj_uid"].isin(valid)]


# endregion

# region Feature engineering


def compute_kinematic_derivatives(df: pd.DataFrame) -> pd.DataFrame:
    rot = df.groupby("traj_uid")["cog"].diff()

    # Normalize
    rot = ((rot + 180) % 360) - 180
    df["rot"] = rot.fillna(0.0)

    df["acc"] = df.groupby("traj_uid")["sog"].diff().fillna(0.0)

    return df


def encode_circular_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["cog", "heading"]:
        if col in df.columns:
            rad = np.deg2rad(df[col])
            df[f"{col}_sin"] = np.sin(rad)
            df[f"{col}_cos"] = np.cos(rad)
    df.drop(columns=["cog", "heading"], inplace=True, errors="ignore")

    if df["heading_sin"].isna().any():
        df["heading_sin"] = df["heading_sin"].fillna(df["cog_sin"])
        df["heading_cos"] = df["heading_cos"].fillna(df["cog_cos"])

    return df


# endregion

# region Normalisation + Sequence construction


def fit_scaler(df: pd.DataFrame, features: list[str]) -> StandardScaler:
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    return scaler


def transform_features(
    df: pd.DataFrame, scaler: StandardScaler, features: list[str]
) -> pd.DataFrame:
    df[features] = scaler.transform(df[features])
    return df


def pad_or_truncate(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, d = seq.shape
    out = np.zeros((SEQ_LEN, d), dtype=np.float32)
    mask = np.zeros(SEQ_LEN, dtype=bool)

    if T >= SEQ_LEN:
        start = (T - SEQ_LEN) // 2
        out[:] = seq[start : start + SEQ_LEN]
        mask[:] = True
    else:
        out[:T] = seq
        mask[:T] = True
    return out, mask


def build_sequences(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    seqs, masks, ids = [], [], []

    for traj_uid, group in df.groupby("traj_uid"):
        seq = group[features].values.astype(np.float32)
        T = len(seq)

        if T < SEQ_LEN:
            # Too short for a full window - pad and keep as single sequence
            s, m = pad_or_truncate(seq)
            seqs.append(s)
            masks.append(m)
            ids.append(traj_uid)
        else:
            # Sliding window: extract all full windows of length SEQ_LEN
            for start in range(0, T - SEQ_LEN + 1, STRIDE):
                seqs.append(seq[start : start + SEQ_LEN])
                masks.append(np.ones(SEQ_LEN, dtype=bool))
                ids.append(f"{traj_uid}@{start}")

    return np.stack(seqs), np.stack(masks), ids


# endregion


# region Full Pipeline


def run_preprocessing_pipeline(
    csv_paths: list[str],
    scaler: StandardScaler | None = None,
    feature_set: str = "base7",
) -> tuple[np.ndarray, np.ndarray, list[str], StandardScaler]:

    features = FEATURE_SETS[feature_set]
    keep_position = "lat" in features

    print("Loading CSVs …")
    df = load_multiple_csvs(csv_paths)
    print(f"Raw records: {len(df):,}")

    df = filter_region(df, keep_position=keep_position)
    df = filter_stationary_vessels(df)
    df = remove_noise_and_invalid_rows(df)
    print(f"Trajectories after filtering: {len(df):,}")

    df = segment_trajectories(df)
    print(f"Trajectories after segmentation: {df['traj_uid'].nunique():,}")

    df = resample_all(df, keep_position=keep_position)
    print(f"Trajectories after resampling: {df['traj_uid'].nunique():,}")

    df = compute_kinematic_derivatives(df)
    df = encode_circular_features(df)

    if scaler:
        df = transform_features(df, scaler, features=features)
    else:
        scaler = fit_scaler(df, features=features)

    x, masks, ids = build_sequences(df, features=features)
    print(f"  Final tensor shape : {x.shape}")
    return x, masks, ids, scaler


# endregion
