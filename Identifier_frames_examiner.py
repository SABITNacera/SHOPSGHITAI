import pandas as pd

path = r"D:/Master2/PFE_STRARTUP_RETAIL2027/runs/20261201T101244Z_becc10/shelf_distance.parquet"

df = pd.read_parquet(path)

print("Dimensions :", df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nTypes :")
print(df.dtypes)

print("\nExemples :")
print(df.head(10).to_string(index=False))