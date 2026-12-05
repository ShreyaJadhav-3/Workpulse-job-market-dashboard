"""
Generates a sample employment dataset with the SAME structure as the project
dataset (Year, Country, Sector, Employment, Wages, Source).

Use this only if you do not have the original CSV. To use your own data, put
your file at data/employment_raw_data.csv - the dashboard reads that file.

Employment is in thousands of workers, Wages are average annual wages in USD.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

YEARS = range(2010, 2024)
COUNTRIES = ["India", "USA", "Germany", "Japan", "Brazil"]
SECTORS = ["Agriculture", "Manufacturing", "Services", "IT"]

# Employment in 2010 (thousands) per country and sector
BASE_EMP = {
    "India":   {"Agriculture": 8318, "Manufacturing": 5129, "Services": 8127, "IT": 1456},
    "USA":     {"Agriculture": 1823, "Manufacturing": 3010, "Services": 13400, "IT": 2390},
    "Germany": {"Agriculture": 1180, "Manufacturing": 2930, "Services": 10200, "IT": 980},
    "Japan":   {"Agriculture": 2010, "Manufacturing": 3150, "Services": 11000, "IT": 1240},
    "Brazil":  {"Agriculture": 2960, "Manufacturing": 2480, "Services": 9100, "IT": 840},
}
# Average yearly employment growth per sector
GROWTH = {"Agriculture": -0.022, "Manufacturing": 0.003, "Services": 0.021, "IT": 0.068}
# Year-to-year noise (how bumpy each sector is)
NOISE = {"Agriculture": 0.030, "Manufacturing": 0.012, "Services": 0.012, "IT": 0.035}
# Impact of the 2020 pandemic shock
COVID = {"Agriculture": -0.01, "Manufacturing": -0.05, "Services": -0.07, "IT": 0.01}

BASE_WAGE = {"Agriculture": 34000, "Manufacturing": 56000, "Services": 61000, "IT": 72000}
WAGE_GROWTH = {"Agriculture": 0.012, "Manufacturing": 0.018, "Services": 0.022, "IT": 0.034}
COUNTRY_WAGE = {"India": 0.80, "USA": 1.12, "Germany": 1.06, "Japan": 1.00, "Brazil": 0.85}
SOURCES = {
    "India": ["ILO", "World Bank", "National Stats"],
    "USA": ["BLS", "OECD", "ILO"],
    "Germany": ["Eurostat", "OECD", "ILO"],
    "Japan": ["National Stats", "OECD", "ILO"],
    "Brazil": ["ILO", "World Bank", "National Stats"],
}

rows = []
for c in COUNTRIES:
    for s in SECTORS:
        emp = BASE_EMP[c][s]
        for y in YEARS:
            if y > 2010:
                change = GROWTH[s] + rng.normal(0, NOISE[s])
                if y == 2020:
                    change += COVID[s]
                if y == 2021:
                    change -= COVID[s] * 0.7  # partial recovery
                emp = emp * (1 + change)
            wage = BASE_WAGE[s] * COUNTRY_WAGE[c] * (1 + WAGE_GROWTH[s]) ** (y - 2010)
            wage *= 1 + rng.normal(0, 0.015)
            rows.append([y, c, s, int(round(emp)), round(wage, 0), rng.choice(SOURCES[c])])

df = pd.DataFrame(rows, columns=["Year", "Country", "Sector", "Employment", "Wages", "Source"])

# Real-world style quality issues so the cleaning step has something to do
dupes = df.sample(4, random_state=7).copy()
dupes["Source"] = "ILO"
df = pd.concat([df, dupes], ignore_index=True)
df.loc[df.sample(1, random_state=3).index, "Wages"] = np.nan

if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "employment_raw_data.csv")
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
