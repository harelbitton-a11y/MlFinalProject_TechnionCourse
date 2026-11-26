import os
import re
import time
import requests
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

# 1. טעינת קובץ הקלפיות וניקוי שורת הסיום ועמודות ריקות
df = pd.read_excel(
    INPUT_FILE,
    sheet_name="קובץ קלפיות",
    dtype={"סמל ישוב בחירות": str, "סמל קלפי": str, "סמל רכוז": str},
)
df = df.dropna(subset=["סמל ישוב בחירות"]).copy()
df = df.loc[:, ~df.columns.str.contains("סוף מידע")]

# 2. בניית שאילתת כתובת נקייה לכל ריכוז קלפיות
def build_query(row):
    addr = str(row["כתובת קלפי"]).strip().replace(",", " ")
    addr = re.sub(r"\s+", " ", addr)
    place = str(row["מקום קלפי"]).strip()
    city = str(row["שם ישוב בחירות"]).strip()

    if any(ch.isdigit() for ch in addr):
        return f"{addr}, {city}, ישראל"
    return f"{place}, {addr}, {city}, ישראל"

df["clean_query"] = df.apply(build_query, axis=1)

centers = (
    df[["סמל ישוב בחירות", "סמל רכוז", "שם ישוב בחירות", "כתובת קלפי", "מקום קלפי", "clean_query"]]
    .drop_duplicates(subset=["סמל ישוב בחירות", "סמל רכוז"])
    .copy()
)

# 3. טעינת Cache קיים
if os.path.exists(CACHE_FILE):
    cache_df = pd.read_csv(CACHE_FILE, dtype={"סמל ישוב בחירות": str, "סמל רכוז": str})
    valid_cache = cache_df[cache_df["status"].isin(["OK", "ZERO_RESULTS"])].copy()
    done_keys = set(zip(valid_cache["סמל ישוב בחירות"], valid_cache["סמל רכוז"]))
    results = valid_cache.to_dict("records")
else:
    done_keys = set()
    results = []

# שימוש ב-Session למחזור חיבורי רשת ויציבות
session = requests.Session()

def geocode_query(query, retries=3):
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {"address": query, "key": API_KEY, "language": "he", "region": "il"}

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, params=params, timeout=15).json()
            status = resp.get("status")

            if status == "OK":
                top = resp["results"][0]
                loc = top["geometry"]["location"]
                return status, loc["lat"], loc["lng"], top["geometry"].get("location_type"), top.get("formatted_address")

            if status == "OVER_QUERY_LIMIT" and attempt < retries:
                time.sleep(2.0 * attempt)
                continue

            return status, None, None, None, resp.get("error_message")

        except requests.RequestException as e:
            if attempt == retries:
                return "NETWORK_ERROR", None, None, None, str(e)
            time.sleep(2.0 * attempt)

to_process = centers[
    ~centers.apply(lambda r: (r["סמל ישוב בחירות"], r["סמל רכוז"]) in done_keys, axis=1)
]

if MAX_REQUESTS is not None:
    to_process = to_process.head(MAX_REQUESTS)

print(f"סה״כ ריכוזים בקובץ: {len(centers)} | כבר ב-Cache: {len(done_keys)} | נשלחים כעת: {len(to_process)}")

for i, (_, row) in enumerate(to_process.iterrows(), 1):
    status, lat, lon, loc_type, fmt_addr = geocode_query(row["clean_query"])
    results.append({
        "סמל ישוב בחירות": row["סמל ישוב בחירות"],
        "סמל רכוז": row["סמל רכוז"],
        "clean_query": row["clean_query"],
        "status": status,
        "lat": lat,
        "lon": lon,
        "location_type": loc_type,
        "formatted_address": fmt_addr,
    })

    if status in ("OVER_QUERY_LIMIT", "REQUEST_DENIED"):
        print(f"עצירה בעקבות סטטוס {status}: {fmt_addr}")
        break

    if i % 50 == 0:
        pd.DataFrame(results).to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")
        print(f"נשמרו {len(results)}/{len(centers)} ריכוזים...")

    time.sleep(0.08)

cache_df = pd.DataFrame(results)
cache_df.to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")

# 4. דוח בקרת איכות
print("\n--- סיכום סטטוס קריאות ---")
print(cache_df["status"].value_counts(dropna=False))

print("\n--- התפלגות רמת דיוק (location_type) ---")
print(cache_df["location_type"].value_counts(dropna=False))

# 5. מיזוג לקלפיות והצלבה לאזורים הסטטיסטיים
kalpiot_geo = df.merge(
    cache_df[cache_df["status"] == "OK"][
        ["סמל ישוב בחירות", "סמל רכוז", "lat", "lon", "location_type", "formatted_address"]
    ],
    on=["סמל ישוב בחירות", "סמל רכוז"],
    how="inner",
)

if len(kalpiot_geo) > 0:
    gdf_kalpiot = gpd.GeoDataFrame(
        kalpiot_geo,
        geometry=gpd.points_from_xy(kalpiot_geo["lon"], kalpiot_geo["lat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:2039")

    if os.path.exists(STAT_2022_FILE):
        gdf_stat = gpd.read_file(STAT_2022_FILE).to_crs("EPSG:2039")
        gdf_matched = gpd.sjoin(gdf_kalpiot, gdf_stat, how="left", predicate="within")
        gdf_matched.to_file("kalpiot_2026_matched.gpkg", driver="GPKG")
        print(f"\nנשמרו {len(gdf_matched)} קלפיות מצולבות לקובץ kalpiot_2026_matched.gpkg")
    else:
        gdf_kalpiot.to_file("kalpiot_2026_points_only.gpkg", driver="GPKG")
        print(f"\nנשמרו {len(gdf_kalpiot)} נקודות קלפיות לקובץ kalpiot_2026_points_only.gpkg")