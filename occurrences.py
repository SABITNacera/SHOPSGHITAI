import pandas as pd

path = r"D:\Master2\PFE_STRARTUP_RETAIL2027\runs\20261201T101244Z_becc10\shelf_distance.parquet"

df = pd.read_parquet(path)

targets = ["Reyon_B", "Reyon_D", "Reyon_c"]

valid = df[
    df["shelf_geometry_valid"].eq(True)
    & df["shelf_visual_confirmed"].eq(True)
    & df["shelf_nearest_id"].isin(targets)
]

for name in targets:
    subset = valid[valid["shelf_nearest_id"] == name]

    print(f"\n{name}")
    print("Observations :", len(subset))
    print("Tracks distincts :", subset["track_id"].nunique())
    print("Frames distinctes :", subset["frame_idx"].nunique())

    print(
        subset[["frame_idx", "track_id", "point_x",
                "point_y", "distance_px"]]
        .head(10)
        .to_string(index=False)
    )