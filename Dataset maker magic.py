import numpy as np
import pandas as pd
from datetime import datetime, timedelta

hospitals = {
    "AUBMC":        {"ER": 38, "ICU": 40, "GeneralWard": 230, "Pediatrics": 45},
    "Hotel-Dieu":   {"ER": 30, "ICU": 32, "GeneralWard": 180, "Pediatrics": 35},
    "CMC":          {"ER": 22, "ICU": 26, "GeneralWard": 140, "Pediatrics": 28},
    "LAU-Rizk":     {"ER": 24, "ICU": 24, "GeneralWard": 150, "Pediatrics": 30},
    "RHUH":         {"ER": 42, "ICU": 36, "GeneralWard": 260, "Pediatrics": 40},
    "Saint-George": {"ER": 26, "ICU": 22, "GeneralWard": 160, "Pediatrics": 32},
    "Geitaoui":     {"ER": 20, "ICU": 18, "GeneralWard": 120, "Pediatrics": 24},
    "Makassed":     {"ER": 18, "ICU": 16, "GeneralWard": 110, "Pediatrics": 22},
}

start = datetime(2025, 8, 1, 0, 0)
end = datetime(2025, 8, 30, 23, 30)
hours = pd.date_range(start, end, freq="30min")

def occupancy_curve(interval_index, dept):
    if dept == "ER":
        base = 0.65 + 0.25 * np.sin((interval_index - 4)/48 * 2*np.pi)
    elif dept == "ICU":
        base = 0.85 + 0.05 * np.sin(interval_index/48 * 2*np.pi)
    elif dept == "GeneralWard":
        base = 0.55 + 0.25 * np.sin((interval_index - 22)/48 * 2*np.pi)
    elif dept == "Pediatrics":
        base = 0.50 + 0.20 * np.sin((interval_index - 24)/48 * 2*np.pi)
    else:
        base = 0.7
    return np.clip(base + np.random.normal(0, 0.03), 0, 1)

rows = []

for hosp, depts in hospitals.items():
    for ts in hours:
        interval_index = ts.hour * 2 + (ts.minute // 30)
        for dept, total in depts.items():
            occ_rate = occupancy_curve(interval_index, dept)
            occupied = int(round(total * occ_rate))
            available = total - occupied
            rows.append([hosp, ts, dept, total, occupied, available, round(occ_rate, 2)])

df = pd.DataFrame(rows, columns=[
    "hospital_id", "timestamp", "department",
    "total_beds", "occupied_beds", "available_beds", "occupancy_rate"
])

print(df.head())
print("Total rows:", len(df))
df.to_csv("beirut_hospital_30days_30min.csv", index=False)
