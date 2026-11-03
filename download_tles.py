# downloads current TLEs for the 9 real constellations from celestrak and keeps only operational satellites
# output: 9_satellite.csv (one row per satellite) and constellations.csv (one row per constellation)
# note: celestrak only serves today's TLEs, so rerunning gives a newer snapshot than the thesis used

import math
import time
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from sgp4.api import Satrec

FILTER_OPERATIONAL = True   # False keeps every satellite

# celestrak blocks the default python user agent, so identify properly and go slow
REQUEST_HEADERS = {
    "User-Agent": "FAU-FAPS-Thesis-Surrogate/1.0 (academic research; https://github.com/JuliusPinsker/surrogate-pipeline-cubesats)"
}
REQUEST_DELAY_SECONDS = 3

# constellation metadata with sources; alt/inc bands filter out spares, decaying and other-shell satellites
CONSTELLATIONS = {

    # leo communications
    "Iridium NEXT": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-NEXT&FORMAT=tle",
        "operator": "Iridium Communications Inc.",
        "country": "USA",
        "orbit_regime": "LEO",
        "mission_purpose": "Communications (mobile satellite service)",
        "design_altitude_km": 780,          # eoPortal
        "design_inclination_deg": 86.4,     # eoPortal
        "planes": 6,                        # eoPortal
        "sats_per_plane": 11,               # eoPortal
        "walker_designation": "Walker-Star 86.4:66/6/2",
        "frequency_user": "L-band (1616-1626.5 MHz)",
        "alt_band_km": (740, 820),
        "inc_band_deg": (85.0, 88.0),
        "source": "eoPortal Iridium NEXT mission page",
    },

    "Starlink Shell 1": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle",
        "operator": "SpaceX",
        "country": "USA",
        "orbit_regime": "LEO",
        "mission_purpose": "Communications (broadband internet)",
        "design_altitude_km": 550,          # FCC Order 21-48
        "design_inclination_deg": 53.0,     # FCC Order 21-48
        "planes": 72,                       # FCC Order 21-48
        "sats_per_plane": 22,               # FCC Order 21-48
        "walker_designation": "Walker-Delta 53:1584/72 (Shell 1)",
        "frequency_user": "Ku-band",
        # 52-54 deg also catches other shells near 53 deg, so this is more than shell 1 alone
        "alt_band_km": (460, 580),
        "inc_band_deg": (52.0, 54.0),
        "source": "FCC Order 21-48 (April 2021)",
    },

    "OneWeb": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=oneweb&FORMAT=tle",
        "operator": "Eutelsat OneWeb (Eutelsat Group)",
        "country": "France (Eutelsat Group HQ)",
        "orbit_regime": "LEO",
        "mission_purpose": "Communications (broadband internet)",
        "design_altitude_km": 1200,         # eoPortal
        "design_inclination_deg": 87.9,     # APNIC 2025
        "planes": 12,                       # eoPortal
        "sats_per_plane": 54,               # 648 / 12
        "walker_designation": "Walker-Star 87.9:648/12",
        "frequency_user": "Ku-band (10.7-12.7 GHz)",
        "alt_band_km": (1150, 1250),
        "inc_band_deg": (86.0, 89.0),
        "source": "eoPortal OneWeb mission page + APNIC 2025",
    },

    "Globalstar": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=globalstar&FORMAT=tle",
        "operator": "Globalstar Inc.",
        "country": "USA",
        "orbit_regime": "LEO",
        "mission_purpose": "Communications (voice/data, emergency SOS)",
        "design_altitude_km": 1414,         # Microwave Journal / Gunter's Space Page
        "design_inclination_deg": 52.0,     # Microwave Journal
        "planes": 8,                        # Microwave Journal
        "sats_per_plane": 6,                # Microwave Journal
        "walker_designation": "Walker-Delta 52:48/8/1",
        "frequency_user": "L-band / S-band (CDMA)",
        "alt_band_km": (1350, 1480),
        "inc_band_deg": (51.0, 53.0),
        "source": "Microwave Journal 2022 + Gunter's Space Page",
    },

    # meo navigation
    "GPS": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=gps-ops&FORMAT=tle",
        "operator": "US Space Force",
        "country": "USA",
        "orbit_regime": "MEO",
        "mission_purpose": "Navigation (GNSS)",
        "design_altitude_km": 20200,        # GPS.gov / PSU GEOG862
        "design_inclination_deg": 55.0,     # PSU GEOG862
        "planes": 6,                        # PSU GEOG862
        "sats_per_plane": 5,                # ~31 active across 6 planes
        "walker_designation": "6 planes, 55 deg (non-uniform, ~31 active)",
        "frequency_user": "L-band (L1 1575.42, L2 1227.60, L5 1176.45 MHz)",
        "alt_band_km": (19500, 21000),
        "inc_band_deg": (53.0, 57.0),
        "source": "GPS.gov + PSU GEOG862",
    },

    "Galileo": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=galileo&FORMAT=tle",
        "operator": "EUSPA (European Union)",
        "country": "European Union",
        "orbit_regime": "MEO",
        "mission_purpose": "Navigation (GNSS)",
        "design_altitude_km": 23222,        # ESA
        "design_inclination_deg": 56.0,     # ESA / Navipedia
        "planes": 3,                        # ESA
        "sats_per_plane": 10,               # ESA (30 total, 24 active + 6 spare)
        "walker_designation": "Walker 56:24/3/1",
        "frequency_user": "E-band (E1 1575.42, E5 1191.795, E6 1278.75 MHz)",
        "alt_band_km": (22500, 24000),
        "inc_band_deg": (54.0, 58.0),
        "source": "ESA Galileo + Navipedia",
    },

    "GLONASS": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=glo-ops&FORMAT=tle",
        "operator": "Roscosmos",
        "country": "Russia",
        "orbit_regime": "MEO",
        "mission_purpose": "Navigation (GNSS)",
        "design_altitude_km": 19100,        # Navipedia / Wikipedia
        "design_inclination_deg": 64.8,     # Navipedia / Wikipedia
        "planes": 3,                        # Navipedia
        "sats_per_plane": 8,                # Navipedia (24 nominal)
        "walker_designation": "24/3, 64.8 deg",
        "frequency_user": "L-band (L1 ~1602, L2 ~1246 MHz)",
        "alt_band_km": (18500, 19700),
        "inc_band_deg": (63.0, 67.0),
        "source": "Navipedia GLONASS + Wikipedia",
    },

    # leo earth observation, not walker constellations so design values are approximate
    "Planet": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=planet&FORMAT=tle",
        "operator": "Planet Labs PBC",
        "country": "USA",
        "orbit_regime": "LEO",
        "mission_purpose": "Earth observation (optical imaging)",
        "design_altitude_km": 500,          # typical Dove SSO altitude (approx)
        "design_inclination_deg": 97.4,     # typical SSO inclination (approx)
        "planes": 0,
        "sats_per_plane": 0,
        "walker_designation": "Heterogeneous SSO (not Walker)",
        "frequency_user": "X-band downlink (imaging payload)",
        "alt_band_km": (380, 650),
        "inc_band_deg": (96.0, 99.5),
        "source": "Planet Labs (heterogeneous deployment; design values approximate)",
    },

    "Spire": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?GROUP=spire&FORMAT=tle",
        "operator": "Spire Global",
        "country": "USA",
        "orbit_regime": "LEO",
        "mission_purpose": "RF sensing (GNSS radio occultation, AIS, ADS-B)",
        "design_altitude_km": 500,          # typical LEMUR altitude (approx)
        "design_inclination_deg": 85.0,     # mixed inclinations
        "planes": 0,
        "sats_per_plane": 0,
        "walker_designation": "Heterogeneous (not Walker)",
        "frequency_user": "RF payload (GNSS-RO / AIS / ADS-B)",
        "alt_band_km": (380, 650),
        "inc_band_deg": (30.0, 100.0),
        "source": "Spire Global (highly heterogeneous; design values approximate)",
    },
}

EARTH_RADIUS_KM = 6378.137
MU_EARTH = 398600.4418  # km^3/s^2


def tle_to_row(name, line1, line2, constellation_name, metadata):
    # parse one tle into a row; altitude is the mean one from mean motion
    sat = Satrec.twoline2rv(line1, line2)

    year = sat.epochyr + 2000 if sat.epochyr < 57 else 1900 + sat.epochyr
    epoch_utc = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=sat.epochdays - 1)

    mean_motion_rev_day = sat.no_kozai * 1440 / (2 * math.pi)
    n_rad_s = sat.no_kozai / 60
    semi_major_axis_km = (MU_EARTH / (n_rad_s ** 2)) ** (1 / 3)
    estimated_altitude_km = semi_major_axis_km - EARTH_RADIUS_KM

    return {
        "norad_id": sat.satnum,
        "satellite_name": name.strip(),
        "tle_epoch_utc": epoch_utc.isoformat(),
        "inclination_deg": round(math.degrees(sat.inclo), 4),
        "raan_deg": round(math.degrees(sat.nodeo), 4),
        "eccentricity": round(sat.ecco, 7),
        "arg_perigee_deg": round(math.degrees(sat.argpo), 4),
        "mean_anomaly_deg": round(math.degrees(sat.mo), 4),
        "mean_motion_rev_per_day": round(mean_motion_rev_day, 8),
        "estimated_altitude_km": round(estimated_altitude_km, 2),
        "bstar": sat.bstar,
        "constellation": constellation_name,
        "orbit_regime": metadata["orbit_regime"],
        "operator": metadata["operator"],
        "country": metadata["country"],
        "mission_purpose": metadata["mission_purpose"],
        "frequency_user": metadata["frequency_user"],
        "design_altitude_km": metadata["design_altitude_km"],
        "design_inclination_deg": metadata["design_inclination_deg"],
        "walker_designation": metadata["walker_designation"],
        "tle_line1": line1,
        "tle_line2": line2,
    }


def parse_tle_text(text, constellation_name, metadata):
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    rows = []
    i = 0
    while i < len(lines):
        if i + 2 >= len(lines):
            break
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if not l1.startswith("1 ") or not l2.startswith("2 "):
            i += 1
            continue
        try:
            rows.append(tle_to_row(name, l1, l2, constellation_name, metadata))
        except Exception as e:
            print(f"  skip {name.strip()}: {e}")
        i += 3
    return rows


def filter_operational(rows, constellation_name, metadata):
    # keep only satellites inside the operational altitude and inclination band
    if not FILTER_OPERATIONAL:
        return rows
    alt_lo, alt_hi = metadata["alt_band_km"]
    inc_lo, inc_hi = metadata["inc_band_deg"]
    kept = [r for r in rows
            if alt_lo <= r["estimated_altitude_km"] <= alt_hi
            and inc_lo <= r["inclination_deg"] <= inc_hi]
    removed = len(rows) - len(kept)
    if removed:
        print(f"  {constellation_name}: kept {len(kept)}, removed {removed} "
              f"(outside {alt_lo}-{alt_hi} km / {inc_lo}-{inc_hi} deg)")
    return kept


def download_constellation(name, metadata):
    print(f"downloading {name} ...")
    last_error = None
    for attempt in range(3):
        try:
            r = requests.get(metadata["url"], headers=REQUEST_HEADERS, timeout=60)
            r.raise_for_status()
            break
        except requests.exceptions.HTTPError as e:
            last_error = e
            if r.status_code == 403:
                # rate limited, wait longer each time
                wait = 30 * (attempt + 1)
                print(f"  403, waiting {wait}s before retry {attempt + 2}/3")
                time.sleep(wait)
            else:
                raise
    else:
        raise last_error

    rows = parse_tle_text(r.text, name, metadata)
    print(f"  parsed {len(rows)} satellites")
    rows = filter_operational(rows, name, metadata)
    time.sleep(REQUEST_DELAY_SECONDS)
    return rows


def main():
    all_rows = []
    for name, metadata in CONSTELLATIONS.items():
        try:
            all_rows.extend(download_constellation(name, metadata))
        except Exception as e:
            print(f"  failed {name}: {e}")

    df = pd.DataFrame(all_rows)
    df.to_csv("9_satellite.csv", index=False)
    print(f"\nsaved {len(df)} satellites to 9_satellite.csv")

    meta_rows = []
    for name, info in CONSTELLATIONS.items():
        row = {"constellation": name}
        row.update({k: v for k, v in info.items() if k != "url"})
        meta_rows.append(row)
    pd.DataFrame(meta_rows).to_csv("constellations.csv", index=False)
    print(f"saved {len(meta_rows)} constellations to constellations.csv")

    print("\nsummary:")
    print(df.groupby(["orbit_regime", "constellation"]).agg(
        n_satellites=("norad_id", "count"),
        mean_altitude_km=("estimated_altitude_km", "mean"),
        mean_inclination_deg=("inclination_deg", "mean"),
    ).round(2))


if __name__ == "__main__":
    main()
