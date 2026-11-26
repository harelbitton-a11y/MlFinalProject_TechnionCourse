import os
import re
import time
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from dotenv import load_dotenv


load_dotenv()
API_KEY = os.getenv("API_KEY_GOOGLEMAPS")
if not API_KEY:
    raise ValueError("לא נמצא מפתח GOOGLE_MAPS_API_KEY בקובץ .env")

# הגדרת מגבלת הרצה לבדיקה: 30 כתובות ראשונות (שנה ל-None להרצה מלאה)
MAX_REQUESTS = None  # None = אין הגבלה, מספר שלם = מגבלת בדיקה 

INPUT_FILE = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\Polling Station.xlsx"
CACHE_FILE = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\geocoding_cache_2026.csv"
STAT_2022_FILE = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\stat_areas_2022.gpkg"  # קובץ האזורים הסטטיסטיים (אם קיים בתיקייה)
CLEAN_CACHE_FILE = r"C:\Users\harel\OneDrive\Desktop\tech&math\course technion\ml\FinalProj\projfile\geocoding_cache_2026_clean.csv"
# 1. טעינת נתוני הקלפיות וה-Cache הקיים
df_ps = pd.read_excel(
    INPUT_FILE,
    sheet_name="קובץ קלפיות",
    dtype={"סמל ישוב בחירות": str, "סמל קלפי": str, "סמל רכוז": str},
).dropna(subset=["סמל ישוב בחירות"])
df_ps = df_ps.loc[:, ~df_ps.columns.str.contains("סוף מידע")].copy()

center_meta = (
    df_ps.groupby(["סמל ישוב בחירות", "סמל רכוז"], as_index=False)
    .agg(
        שם_ישוב=("שם ישוב בחירות", "first"),
        שם_ועדה=("שם ועדה", "first"),
        כתובת_קלפי=("כתובת קלפי", "first"),
        מקום_קלפי=("מקום קלפי", "first"),
    )
)
centers_per_city = center_meta.groupby("סמל ישוב בחירות").size().rename("מרכזים_בישוב")
center_meta = center_meta.merge(centers_per_city, on="סמל ישוב בחירות", how="left")

cache = pd.read_csv(CACHE_FILE, dtype={"סמל ישוב בחירות": str, "סמל רכוז": str})
merged = center_meta.merge(cache, on=["סמל ישוב בחירות", "סמל רכוז"], how="left")

# 2. חישוב מרכז חציוני לכל יישוב לזיהוי חריגות מרחק (> 10 ק"מ)
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

good_pts = merged[
    (merged["location_type"] != "APPROXIMATE")
    & (merged["formatted_address"].astype(str).str.strip() != "ישראל")
]
city_medians = (
    good_pts.groupby("סמל ישוב בחירות")
    .agg(med_lat=("lat", "median"), med_lon=("lon", "median"), good_cnt=("lat", "count"))
    .reset_index()
)
merged = merged.merge(city_medians, on="סמל ישוב בחירות", how="left")
merged["dist_km"] = haversine_km(merged["lat"], merged["lon"], merged["med_lat"], merged["med_lon"])

# זיהוי הרשומות שדורשות סבב תיקון ממוקד
is_country_centroid = merged["formatted_address"].astype(str).str.strip() == "ישראל"
is_multi_approx = (merged["location_type"] == "APPROXIMATE") & (merged["מרכזים_בישוב"] > 1)
is_spatial_outlier = (merged["good_cnt"] >= 2) & (merged["dist_km"] > 10.0)

needs_retry = is_country_centroid | is_multi_approx | is_spatial_outlier
print(f"סה״כ ריכוזים שיישלחו לסבב תיקון ממוקד: {needs_retry.sum()}")

# 3. פונקציית בניית שאילתת תיקון חכמה
def build_fallback_queries(row):
    addr = str(row["כתובת_קלפי"]).strip().replace(",", " ")
    addr = re.sub(r"\s+", " ", addr)
    # הרחבת קיצורי משרד הפנים
    addr_expanded = re.sub(r"^שד['\"]?\s+", "שדרות ", addr)
    addr_expanded = re.sub(r"^רח['\"]?\s+", "רחוב ", addr_expanded)
    addr_expanded = re.sub(r"^סמ['\"]?\s+", "סמטת ", addr_expanded)

    place = str(row["מקום_קלפי"]).strip()
    city = str(row["שם_ישוב"]).strip()
    is_yosh = str(row["שם_ועדה"]).strip() in ("יהודה", "מרכז-צפון") or str(row["formatted_address"]).strip() == "ישראל"

    queries = []
    # ניקוי כפילות שם יישוב או קודי שכונות (שכ 33)
    if addr == city or re.search(r"(^|\s)שכ(\s|\d|$)", addr):
        queries.append(f"{place}, {city}")
    else:
        # ניסיון א': כתובת מורחבת + עיר (ללא 'ישראל' ביו"ש כדי למנוע נפילה למרכז המדינה)
        suffix = "" if is_yosh else ", ישראל"
        if addr_expanded != addr:
            queries.append(f"{addr_expanded}, {city}{suffix}")
        # ניסיון ב': שם מוסד החינוך + עיר (יעיל במיוחד לבתי ספר ומתנ"סים)
        queries.append(f"{place}, {city}{suffix}")

    return list(dict.fromkeys(queries))

session = requests.Session()

def query_google(q):
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {"address": q, "key": API_KEY, "language": "he", "region": "il"}
    resp = session.get(url, params=params, timeout=15).json()
    if resp.get("status") == "OK":
        top = resp["results"][0]
        loc = top["geometry"]["location"]
        return "OK", loc["lat"], loc["lng"], top["geometry"].get("location_type"), top.get("formatted_address")
    return resp.get("status"), None, None, None, None

def is_valid_fix(row, lat, lon, loc_type, fmt_addr):
    if lat is None or str(fmt_addr).strip() == "ישראל":
        return False
    # אם ליישוב כבר יש נקודות טובות, ודא שהתיקון החדש נמצא בטווח 10 ק"מ מהיישוב
    if pd.notna(row["med_lat"]) and row["good_cnt"] >= 2:
        if haversine_km(lat, lon, row["med_lat"], row["med_lon"]) > 10.0:
            return False
    return loc_type in ("ROOFTOP", "RANGE_INTERPOLATED", "GEOMETRIC_CENTER") or str(row["שם_ישוב"]) in str(fmt_addr)

# 4. הרצת התיקון ושמירת תוצאות
fixed_count = 0
updated_rows = []

for idx, row in merged.iterrows():
    if not needs_retry.loc[idx]:
        updated_rows.append(row[cache.columns].to_dict())
        continue

    best_result = row[cache.columns].to_dict()
    for q in build_fallback_queries(row):
        status, lat, lon, loc_type, fmt_addr = query_google(q)
        time.sleep(0.08)
        if status == "OK" and is_valid_fix(row, lat, lon, loc_type, fmt_addr):
            best_result.update({
                "clean_query": q,
                "status": status,
                "lat": lat,
                "lon": lon,
                "location_type": loc_type,
                "formatted_address": fmt_addr,
            })
            fixed_count += 1
            break

    updated_rows.append(best_result)

clean_cache = pd.DataFrame(updated_rows)
clean_cache.to_csv(CLEAN_CACHE_FILE, index=False, encoding="utf-8-sig")

print(f"\nהושלם! תוקנו בהצלחה {fixed_count} מתוך {needs_retry.sum()} ריכוזים.")
print("\n--- התפלגות רמת דיוק מעודכנת ---")
print(clean_cache["location_type"].value_counts(dropna=False))

# 5. יצירת שכבת נקודות נקייה (וביצוע sjoin אם שכבת 2022 קיימת)
kalpiot_clean = df_ps.merge(
    clean_cache[["סמל ישוב בחירות", "סמל רכוז", "lat", "lon", "location_type", "formatted_address"]],
    on=["סמל ישוב בחירות", "סמל רכוז"],
    how="inner",
)
gdf_clean = gpd.GeoDataFrame(
    kalpiot_clean,
    geometry=gpd.points_from_xy(kalpiot_clean["lon"], kalpiot_clean["lat"]),
    crs="EPSG:4326",
).to_crs("EPSG:2039")

if os.path.exists(STAT_2022_FILE):
    gdf_stat = gpd.read_file(STAT_2022_FILE).to_crs("EPSG:2039")
    gdf_matched = gpd.sjoin(gdf_clean, gdf_stat, how="left", predicate="within")
    gdf_matched.to_file("kalpiot_2026_clean_matched.gpkg", driver="GPKG")
    print("נשמר קובץ מאוחד ונקי: kalpiot_2026_clean_matched.gpkg")
else:
    gdf_clean.to_file("kalpiot_2026_clean.gpkg", driver="GPKG")
    print("נשמר קובץ נקודות נקי: kalpiot_2026_clean.gpkg")