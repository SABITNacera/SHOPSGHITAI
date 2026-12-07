
from pathlib import Path

import pandas as pd

RUN_DIR = Path(
    r"D:\Master2\PFE_STRARTUP_RETAIL2027\runs\20261120T082434Z_5f8da7"
)

files = ["observations", "tracks", "reid"]

for name in files:
    matches = list(RUN_DIR.rglob(f"{name}.parquet"))

    if not matches:
        print(f"[ABSENT] {name}.parquet")
        continue

    for source in matches:
        try:
            df = pd.read_parquet(source, engine="pyarrow")

            output = source.with_name(f"{name}_export.csv")
            df.to_csv(output, index=False, encoding="utf-8-sig")

            print(f"\n[OK] {source}")
            print("Dimensions :", df.shape)
            print("Colonnes :", df.columns.tolist())
            print("Export :", output)

        except Exception as exc:
            print(f"[ERREUR] {source}: {exc}")
