import os
import re
import numpy as np
import pandas as pd
import geopandas as gpd

# --- 1. הגדרת נתיבים ---
GDB_PATH = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\ezorim_statistiim_2022.gdb"
POLLING_XLSX = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\Polling Station.xlsx"
CACHE_CSV = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\geocoding_cache_2026_clean.csv" if os.path.exists(r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\geocoding_cache_2026_clean.csv") else r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\geocoding_cache_2026.csv"

# אופציונלי: אם תרצה לקבע ידנית שמות עמודות מה-GDB, החלף מ-None לשם העמודה המדויק
OVERRIDE_LAYER_NAME = None
OVERRIDE_YISHUV_COL = None
OVERRIDE_STAT_COL = None

# --- 2. טעינה רובאסטית של שכבת האזורים הסטטיסטיים (.gdb) ---
layers_df = gpd.list_layers(GDB_PATH)
print("שכבות שנמצאו ב-GDB:\n", layers_df.to_string(index=False))

if OVERRIDE_LAYER_NAME:
    target_layer = OVERRIDE_LAYER_NAME
else:
    poly_layers = layers_df[layers_df["geometry_type"].astype(str).str.contains("Polygon", case=False, na=False)]
    if poly_layers.empty:
        raise ValueError("לא נמצאה שכבת פוליגונים בתוך קובץ ה-GDB.")
    # העדפה לשכבה ששמה כולל stat, אחרת שכבת הפוליגונים הראשונה
    stat_named = poly_layers[poly_layers["name"].str.contains("stat", case=False, na=False)]
    target_layer = stat_named.iloc[0]["name"] if not stat_named.empty else poly_layers.iloc[0]["name"]

print(f"\nטוען שכבה: {target_layer}")
gdf_stat = gpd.read_file(GDB_PATH, layer=target_layer)

# טיפול ב-CRS חסר או שונה מ-EPSG:2039
if gdf_stat.crs is None:
    minx, miny, _, _ = gdf_stat.total_bounds
    if minx > 100000:
        gdf_stat = gdf_stat.set_crs("EPSG:2039")
    else:
        gdf_stat = gdf_stat.set_crs("EPSG:4326").to_crs("EPSG:2039")
else:
    gdf_stat = gdf_stat.to_crs("EPSG:2039")

# תיקון גאומטריות לא תקינות למניעת TopologyException
gdf_stat["geometry"] = gdf_stat.geometry.make_valid()
gdf_stat = gdf_stat[~gdf_stat.geometry.is_empty & gdf_stat.geometry.notna()].copy()

# זיהוי אוטומטי של עמודות סמל יישוב ואזור סטטיסטי
cols_upper = {c.upper(): c for c in gdf_stat.columns if c != "geometry"}

def find_col(candidates, override):
    if override:
        return override
    for cand in candidates:
        if cand in cols_upper:
            return cols_upper[cand]
    for cand in candidates:
        for cu, orig in cols_upper.items():
            if cand in cu:
                return orig
    return None

yishuv_col = find_col(["SEMEL_YISH", "SEMEL_YISHUV", "SETL_CODE", "YISHUV_CODE", "YISHUV", "סמל_ישוב"], OVERRIDE_YISHUV_COL)
stat_col = find_col(["STAT_2022", "STAT2022", "STAT_AREA", "YISHUV_STAT", "STAT", "אזור_סטטיסטי"], OVERRIDE_STAT_COL)

if not yishuv_col or not stat_col:
    raise KeyError(f"לא זוהו אוטומטית עמודות יישוב/אזור. עמודות קיימות: {list(gdf_stat.columns)}")

print(f"עמודות שזוהו -> סמל יישוב: '{yishuv_col}' | אזור סטטיסטי: '{stat_col}'")

gdf_stat["_yishuv_stat_int"] = pd.to_numeric(gdf_stat[yishuv_col], errors="coerce")
gdf_stat["_stat_uid"] = gdf_stat["_yishuv_stat_int"].astype("Int64").astype(str) + "_" + gdf_stat[stat_col].astype(str).str.strip()

stat_counts_per_city = (
    gdf_stat.groupby("_yishuv_stat_int")["_stat_uid"]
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
kalpiot_merged = df_ps.merge(
    cache[["סמל ישוב בחירות", "סמל רכוז", "status", "lat", "lon", "location_type", "formatted_address"]],
    on=["סמל ישוב בחירות", "סמל רכוז"],
    how="left",
)

gdf_kalpiot = gpd.GeoDataFrame(
    kalpiot_merged,
    geometry=gpd.points_from_xy(kalpiot_merged["lon"], kalpiot_merged["lat"]),
    crs="EPSG:4326",
).to_crs("EPSG:2039")
gdf_kalpiot["_yishuv_kalpi_int"] = pd.to_numeric(gdf_kalpiot["סמל ישוב בחירות"], errors="coerce")

# --- 4. הצלבה מרחבית תלת-שלבית ---
# שלב א': נקודה בתוך פוליגון (within)
joined = gpd.sjoin(gdf_kalpiot, gdf_stat, how="left", predicate="within").drop(columns=["index_right"], errors="ignore")
joined = joined.merge(stat_counts_per_city, left_on="_yishuv_kalpi_int", right_index=True, how="left")

# טיפול במקרה נדיר של פוליגונים חופפים (שמירת התאמת יישוב תקינה ראשונה)
joined["_is_city_match"] = joined["_yishuv_kalpi_int"] == joined["_yishuv_stat_int"]
joined = joined.sort_values("_is_city_match", ascending=False).drop_duplicates(subset=["סמל ישוב בחירות", "סמל קלפי"])

stat_cols = [c for c in gdf_stat.columns if c not in ("geometry", "_yishuv_stat_int", "_stat_uid")]

# שלב ב': הצמדה עד 150 מטר בתוך אותו יישוב (לנקודות מדויקות שנפלו על גבול/חוף)
unmatched_precise = (
    (~joined["_is_city_match"])
    & (joined["location_type"].isin(["ROOFTOP", "RANGE_INTERPOLATED", "GEOMETRIC_CENTER"]))
    & (joined["formatted_address"].astype(str).str.strip() != "ישראל")
)

if unmatched_precise.any():
    near_candidates = gpd.sjoin_nearest(
        joined.loc[unmatched_precise, ["סמל ישוב בחירות", "סמל קלפי", "_yishuv_kalpi_int", "geometry"]],
        gdf_stat,
        how="left",
        max_distance=150,
        distance_col="_snap_dist",
    )
    valid_snaps = near_candidates[near_candidates["_yishuv_kalpi_int"] == near_candidates["_yishuv_stat_int"]].copy()
    valid_snaps = valid_snaps.sort_values("_snap_dist").drop_duplicates(subset=["סמל ישוב בחירות", "סמל קלפי"])

    if not valid_snaps.empty:
        snap_map = valid_snaps.set_index(["סמל ישוב בחירות", "סמל קלפי"])
        for idx, row in joined.loc[unmatched_precise].iterrows():
            key = (row["סמל ישוב בחירות"], row["סמל קלפי"])
            if key in snap_map.index:
                for col in stat_cols + ["_yishuv_stat_int", "_stat_uid"]:
                    joined.at[idx, col] = snap_map.at[key, col]

# שלב ג': השלמה אוטומטית ליישובים בעלי אזור סטטיסטי יחיד (קיבוצים, מושבים, יו"ש)
still_unmatched = joined["_yishuv_kalpi_int"] != joined["_yishuv_stat_int"]
single_stat_mask = still_unmatched & (joined["n_stat_areas_in_city"] == 1)

if single_stat_mask.any():
    single_lookup = (
        gdf_stat.drop_duplicates(subset=["_yishuv_stat_int"])
        .set_index("_yishuv_stat_int")[stat_cols + ["_stat_uid"]]
    )
    for idx, row in joined.loc[single_stat_mask].iterrows():
        y_code = row["_yishuv_kalpi_int"]
        if y_code in single_lookup.index:
            for col in stat_cols + ["_stat_uid"]:
                joined.at[idx, col] = single_lookup.at[y_code, col]
            joined.at[idx, "_yishuv_stat_int"] = y_code

# --- 5. תיוג איכות וייצוא קבצים סופיים ---
institutional_regex = r"בית אבות|דיור מוגן|מעונות|מחנה"

def classify_quality(row):
    if pd.isna(row["_yishuv_stat_int"]) or row["_yishuv_kalpi_int"] != row["_yishuv_stat_int"]:
        return "EXCLUDE_SPATIAL_MISMATCH"
    if row["location_type"] == "APPROXIMATE" and row.get("n_stat_areas_in_city", 0) > 1:
        return "EXCLUDE_MULTI_CITY_APPROXIMATE"
    if re.search(institutional_regex, str(row["מקום קלפי"])):
        return "FLAG_INSTITUTIONAL"
    return "VALID_FOR_TRAINING"

joined["quality_flag"] = joined.apply(classify_quality, axis=1)
joined["stat_uid_2022"] = joined["_stat_uid"]

helper_cols = ["_yishuv_kalpi_int", "_yishuv_stat_int", "_stat_uid", "_is_city_match"]
final_gdf = joined.drop(columns=helper_cols, errors="ignore")

print("\n=== סיכום תוצאות הצלבה וסינון (12,018 קלפיות) ===")
summary = final_gdf.groupby("quality_flag").agg(
    קלפיות=("סמל קלפי", "count"),
    בוחרים=("בוחרי כנסת", "sum"),
)
summary["אחוז_קלפיות"] = (summary["קלפיות"] / len(final_gdf) * 100).round(2)
print(summary.to_string())

# שמירת קובץ מלא למוקד הטלפונים (מפה + טבלה)
final_gdf.to_file(r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\kalpiot_2026_callcenter_full.gpkg", driver="GPKG")
final_gdf.drop(columns="geometry").to_csv("kalpiot_2026_callcenter_full.csv", index=False, encoding="utf-8-sig")

# שמירת קובץ נקי לאימון עץ ההחלטות
clean_gdf = final_gdf[final_gdf["quality_flag"] == "VALID_FOR_TRAINING"].copy()
clean_gdf.to_file("kalpiot_2026_model_clean.gpkg", driver="GPKG")
clean_gdf.drop(columns="geometry").to_csv("kalpiot_2026_model_clean.csv", index=False, encoding="utf-8-sig")

print(f"\nהושלם בהצלחה! נשמרו {len(clean_gdf):,} קלפיות נקיות לאימון מתוך {len(final_gdf):,}.")