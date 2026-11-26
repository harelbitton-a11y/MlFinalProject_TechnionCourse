import os
import re
import numpy as np
import pandas as pd
import geopandas as gpd

# --- 1. הגדרת תיקיית הבסיס ונתיבי הקלט/פלט ---
BASE_DIR = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile"

GDB_PATH = os.path.join(BASE_DIR, "ezorim_statistiim_2022.gdb")
POLLING_XLSX = os.path.join(BASE_DIR, "Polling Station.xlsx")

CLEAN_CACHE_PATH = os.path.join(BASE_DIR, "geocoding_cache_2026_clean.csv")
RAW_CACHE_PATH = os.path.join(BASE_DIR, "geocoding_cache_2026.csv")
CACHE_CSV = CLEAN_CACHE_PATH if os.path.exists(CLEAN_CACHE_PATH) else RAW_CACHE_PATH

OUT_CALLCENTER_GPKG = os.path.join(BASE_DIR, "kalpiot_2026_callcenter_full.gpkg")
OUT_CALLCENTER_CSV = os.path.join(BASE_DIR, "kalpiot_2026_callcenter_full.csv")
OUT_MODEL_GPKG = os.path.join(BASE_DIR, "kalpiot_2026_model_clean.gpkg")
OUT_MODEL_CSV = os.path.join(BASE_DIR, "kalpiot_2026_model_clean.csv")

# --- 2. טעינת שכבת האזורים הסטטיסטיים 2022 ---
gdf_stat = gpd.read_file(GDB_PATH, layer="statistical_areas_2022").to_crs("EPSG:2039")
gdf_stat["geometry"] = gdf_stat.geometry.make_valid()
gdf_stat["_yishuv_stat_int"] = pd.to_numeric(gdf_stat["SEMEL_YISHUV"], errors="coerce")
gdf_stat["stat_uid_2022"] = (
    gdf_stat["_yishuv_stat_int"].astype("Int64").astype(str)
    + "_"
    + gdf_stat["STAT_2022"].astype(str).str.strip()
)

stat_cities_set = set(gdf_stat["_yishuv_stat_int"].dropna().astype(int))
stat_counts_per_city = (
    gdf_stat.groupby("_yishuv_stat_int")["stat_uid_2022"]
    .nunique()
    .rename("n_stat_areas_in_city")
)

# --- 3. טעינת הקלפיות וקובץ הגאוקודינג הנקי ---
df_ps = pd.read_excel(
    POLLING_XLSX,
    sheet_name="קובץ קלפיות",
    dtype={"סמל ישוב בחירות": str, "סמל קלפי": str, "סמל רכוז": str},
).dropna(subset=["סמל ישוב בחירות"])
df_ps = df_ps.loc[:, ~df_ps.columns.str.contains("סוף מידע")].copy()

cache = pd.read_csv(CACHE_CSV, dtype={"סמל ישוב בחירות": str, "סמל רכוז": str})
kalpiot = df_ps.merge(
    cache[["סמל ישוב בחירות", "סמל רכוז", "status", "lat", "lon", "location_type", "formatted_address"]],
    on=["סמל ישוב בחירות", "סמל רכוז"],
    how="left",
)

gdf_kalpiot = gpd.GeoDataFrame(
    kalpiot,
    geometry=gpd.points_from_xy(kalpiot["lon"], kalpiot["lat"]),
    crs="EPSG:4326",
).to_crs("EPSG:2039")
gdf_kalpiot["_yishuv_kalpi_int"] = pd.to_numeric(gdf_kalpiot["סמל ישוב בחירות"], errors="coerce")

# --- 4. הצלבה מרחבית ליישובים שקיימים בשכבת 2022 ---
joined = gpd.sjoin(gdf_kalpiot, gdf_stat, how="left", predicate="within").drop(columns=["index_right"], errors="ignore")
joined = joined.merge(stat_counts_per_city, left_on="_yishuv_kalpi_int", right_index=True, how="left")
joined["n_stat_areas_in_city"] = joined["n_stat_areas_in_city"].fillna(1)

joined["_is_city_match"] = joined["_yishuv_kalpi_int"] == joined["_yishuv_stat_int"]
joined = joined.sort_values("_is_city_match", ascending=False).drop_duplicates(subset=["סמל ישוב בחירות", "סמל קלפי"])

stat_cols = [c for c in gdf_stat.columns if c not in ("geometry", "_yishuv_stat_int")]
for col in stat_cols:
    if pd.api.types.is_string_dtype(gdf_stat[col]) or gdf_stat[col].dtype == "object":
        joined[col] = joined[col].astype("object")

# הצמדה עד 1,000 מטר בתוך אותו יישוב לנקודות מדויקות שנפלו מחוץ לגבול הפוליגון
snap_mask = (
    (~joined["_is_city_match"])
    & (joined["_yishuv_kalpi_int"].isin(stat_cities_set))
    & (joined["location_type"].isin(["ROOFTOP", "RANGE_INTERPOLATED", "GEOMETRIC_CENTER"]))
    & (joined["formatted_address"].astype(str).str.strip() != "ישראל")
)

if snap_mask.any():
    snapped = gpd.sjoin_nearest(
        joined.loc[snap_mask, ["סמל ישוב בחירות", "סמל קלפי", "_yishuv_kalpi_int", "geometry"]],
        gdf_stat,
        how="left",
        max_distance=1000,
        distance_col="_snap_dist",
    )
    valid_snaps = snapped[snapped["_yishuv_kalpi_int"] == snapped["_yishuv_stat_int"]].copy()
    valid_snaps = valid_snaps.sort_values("_snap_dist").drop_duplicates(subset=["סמל ישוב בחירות", "סמל קלפי"])
    snap_map = valid_snaps.set_index(["סמל ישוב בחירות", "סמל קלפי"])

    for idx, row in joined.loc[snap_mask].iterrows():
        key = (row["סמל ישוב בחירות"], row["סמל קלפי"])
        if key in snap_map.index:
            for col in stat_cols:
                joined.at[idx, col] = snap_map.at[key, col]
            joined.at[idx, "_yishuv_stat_int"] = row["_yishuv_kalpi_int"]

# השלמה ליישובים עם אזור סטטיסטי יחיד בתוך ה-GDB
single_in_gdb = (
    (joined["_yishuv_kalpi_int"] != joined["_yishuv_stat_int"])
    & (joined["_yishuv_kalpi_int"].isin(stat_cities_set))
    & (joined["n_stat_areas_in_city"] == 1)
)
if single_in_gdb.any():
    single_lookup = gdf_stat.drop_duplicates(subset=["_yishuv_stat_int"]).set_index("_yishuv_stat_int")[stat_cols]
    for idx, row in joined.loc[single_in_gdb].iterrows():
        y_code = row["_yishuv_kalpi_int"]
        if y_code in single_lookup.index:
            for col in stat_cols:
                joined.at[idx, col] = single_lookup.at[y_code, col]
            joined.at[idx, "_yishuv_stat_int"] = y_code

# --- 5. שימור יישובי יו"ש ויישובים כפריים שאינם בשכבת הפוליגונים (חיבור ברמת יישוב) ---
not_in_gdb_mask = ~joined["_yishuv_kalpi_int"].isin(stat_cities_set)
joined.loc[not_in_gdb_mask, "stat_uid_2022"] = (
    joined.loc[not_in_gdb_mask, "_yishuv_kalpi_int"].astype("Int64").astype(str) + "_0"
)
joined.loc[not_in_gdb_mask, "_yishuv_stat_int"] = joined.loc[not_in_gdb_mask, "_yishuv_kalpi_int"]
joined["join_level"] = np.where(not_in_gdb_mask, "LOCALITY_LEVEL (CBS_YISHUV)", "STAT_AREA_LEVEL (POLYGON)")

# --- 6. תיוג איכות ושמירת 4 קבצי הפלט בתיקיית הפרויקט ---
institutional_regex = r"בית אבות|דיור מוגן|מעונות|מחנה"

def classify_quality(row):
    if pd.isna(row["_yishuv_stat_int"]) or row["_yishuv_kalpi_int"] != row["_yishuv_stat_int"]:
        return "EXCLUDE_SPATIAL_MISMATCH"
    if row["location_type"] == "APPROXIMATE" and row["n_stat_areas_in_city"] > 1:
        return "EXCLUDE_MULTI_CITY_APPROXIMATE"
    if re.search(institutional_regex, str(row["מקום קלפי"])):
        return "FLAG_INSTITUTIONAL"
    return "VALID_FOR_TRAINING"

joined["quality_flag"] = joined.apply(classify_quality, axis=1)

final_gdf = joined.drop(columns=["_yishuv_kalpi_int", "_yishuv_stat_int", "_is_city_match"], errors="ignore")

print("=== סיכום מעודכן (כולל שימור יישובי יו\"ש) ===")
summary = final_gdf.groupby(["quality_flag", "join_level"]).agg(
    קלפיות=("סמל קלפי", "count"),
    בוחרים=("בוחרי כנסת", "sum"),
)
print(summary.to_string())

yosh_check = final_gdf[pd.to_numeric(final_gdf["סמל ישוב בחירות"], errors="coerce").between(3500, 3899)]
print(f"\nיישובי יו\"ש שנשמרו לאימון: {(yosh_check['quality_flag'] == 'VALID_FOR_TRAINING').sum()} מתוך {len(yosh_check)} קלפיות")

# שמירת הקובץ המלא למוקד הטלפונים
final_gdf.to_file(OUT_CALLCENTER_GPKG, driver="GPKG")
final_gdf.drop(columns="geometry").to_csv(OUT_CALLCENTER_CSV, index=False, encoding="utf-8-sig")

# שמירת הקובץ הנקי לאימון המודל
clean_gdf = final_gdf[final_gdf["quality_flag"] == "VALID_FOR_TRAINING"].copy()
clean_gdf.to_file(OUT_MODEL_GPKG, driver="GPKG")
clean_gdf.drop(columns="geometry").to_csv(OUT_MODEL_CSV, index=False, encoding="utf-8-sig")

print(f"\nהושלם בהצלחה! נשמרו {len(clean_gdf):,} קלפיות נקיות לאימון מתוך {len(final_gdf):,} בתיקייה:\n{BASE_DIR}")