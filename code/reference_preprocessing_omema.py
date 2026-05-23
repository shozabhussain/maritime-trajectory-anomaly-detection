import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# 1. Define paths

RAW_PATH = "../data/raw/aisdk-2021-11.csv"

OUT_DIR = Path("../data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load AIS data

df = pd.read_csv(RAW_PATH)

df = df.rename(
    columns={
        "# Timestamp": "timestamp",
        "Type of mobile": "type_mobile",
        "MMSI": "mmsi",
        "Latitude": "lat",
        "Longitude": "lon",
        "Navigational status": "nav_status",
        "ROT": "rot",
        "SOG": "sog",
        "COG": "cog",
        "Heading": "heading",
        "Ship type": "ship_type",
    }
)

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")


# 3. Keep useful columns

keep_cols = [
    "timestamp",
    "mmsi",
    "lat",
    "lon",
    "nav_status",
    "sog",
    "cog",
    "heading",
    "ship_type",
]

df = df[keep_cols]


# 4. Filter Region of Interest (Bornholm ROI)

df = df[(df["lat"].between(54.5, 56.0)) & (df["lon"].between(13.0, 16.0))]

# 5. Remove invalid rows

df = df.dropna(subset=["timestamp", "mmsi", "lat", "lon", "sog", "cog"])

df = df[
    (df["lat"].between(-90, 90))
    & (df["lon"].between(-180, 180))
    & (df["sog"] >= 0)
    & (df["cog"].between(0, 360))
]

# 6. Apply speed limitation

# 20 m/s ≈ 38.9 knots
df = df[df["sog"] <= 38.9]

# 7. Remove anchored/moored vessels

df["nav_status"] = df["nav_status"].astype(str).str.lower()

df = df[~df["nav_status"].str.contains("at anchor|moored", na=False)]


# 8. Remove duplicates and sort

df = df.drop_duplicates(subset=["mmsi", "timestamp"])

df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

# 9. Segment trajectories using 15-minute gaps

df["time_gap"] = df.groupby("mmsi")["timestamp"].diff()

df["new_segment"] = (
    (df["time_gap"] > pd.Timedelta(minutes=15)) | (df["time_gap"].isna())
).astype(int)

df["traj_id"] = df.groupby("mmsi")["new_segment"].cumsum()

df["traj_uid"] = df["mmsi"].astype(str) + "_" + df["traj_id"].astype(str)


# 10. Remove short trajectories

traj_stats = df.groupby("traj_uid").agg(
    start=("timestamp", "min"),
    end=("timestamp", "max"),
    n_points=("timestamp", "count"),
)

traj_stats["duration_min"] = (
    traj_stats["end"] - traj_stats["start"]
).dt.total_seconds() / 60

valid_trajs = traj_stats[traj_stats["duration_min"] >= 10].index

df = df[df["traj_uid"].isin(valid_trajs)].copy()


# 11. Split trajectories longer than 12 hours

df["elapsed_hours"] = df.groupby("traj_uid")["timestamp"].transform(
    lambda x: (x - x.min()).dt.total_seconds() / 3600
)

df["long_part"] = (df["elapsed_hours"] // 12).astype(int)

df["traj_uid"] = df["traj_uid"] + "_part" + df["long_part"].astype(str)


# 12. Convert COG to sine/cosine representation

df["cog_rad"] = np.deg2rad(df["cog"])

df["cog_sin"] = np.sin(df["cog_rad"])
df["cog_cos"] = np.cos(df["cog_rad"])


# 13. Convert latitude/longitude to local x/y coordinates

lat0 = df["lat"].mean()
lon0 = df["lon"].mean()

df["x"] = (df["lon"] - lon0) * 111320 * np.cos(np.deg2rad(lat0))

df["y"] = (df["lat"] - lat0) * 110540

df[["x", "y"]].head()


# 14. Resample trajectories every 120 seconds


def resample_trajectory(g):
    g = g.sort_values("timestamp").set_index("timestamp")

    numeric_cols = ["x", "y", "sog", "cog_sin", "cog_cos"]

    g_resampled = g[numeric_cols].resample("120s").mean().interpolate()

    g_resampled["mmsi"] = g["mmsi"].iloc[0]
    g_resampled["traj_uid"] = g["traj_uid"].iloc[0]

    return g_resampled.reset_index()


df_resampled = (
    df.groupby("traj_uid", group_keys=False)
    .apply(resample_trajectory)
    .reset_index(drop=True)
)


# 15. Remove very short trajectories after resampling

counts = df_resampled.groupby("traj_uid").size()

valid = counts[counts >= 5].index

df_resampled = df_resampled[df_resampled["traj_uid"].isin(valid)].copy()


# 16. Normalize features

features = ["x", "y", "sog", "cog_sin", "cog_cos"]

scaler = StandardScaler()

df_resampled[features] = scaler.fit_transform(df_resampled[features])


# 17. Save processed dataframe

df_resampled.to_parquet(OUT_DIR / "ais_2021_11_processed.parquet", index=False)


# 18. Create fixed-length LSTM sequences

SEQ_LEN = 64

sequences = []
traj_ids = []

for traj_id, g in df_resampled.groupby("traj_uid"):
    arr = g.sort_values("timestamp")[features].values

    if len(arr) < SEQ_LEN:
        continue

    for start in range(0, len(arr) - SEQ_LEN + 1, SEQ_LEN):
        sequences.append(arr[start : start + SEQ_LEN])

        traj_ids.append(traj_id)

X = np.stack(sequences)


# 19. Save final LSTM input

np.save(OUT_DIR / "X_lstm_ais_2021_11.npy", X)

pd.DataFrame({"traj_uid": traj_ids}).to_csv(
    OUT_DIR / "sequence_ids_ais_2021_11.csv", index=False
)
