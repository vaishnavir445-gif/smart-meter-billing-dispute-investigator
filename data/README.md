# Data

`uci_household_daily_kwh.csv` - daily electricity use (kWh) of one household in Sceaux, France, 16 Dec 2006 - 26 Nov 2010.
Derived from the UCI *Individual Household Electric Power Consumption* dataset (Hebrail & Berard, CC BY 4.0,
https://archive.ics.uci.edu/dataset/235). Minute readings of `Global_active_power` were summed to daily kWh;
days with more than 30 % missing minutes were interpolated (max 7-day gaps).
