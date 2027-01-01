# Output contract

Both dictionaries carry realization_id (model, seed and start date), country [DE, FR, CH] and variable [demand_mw, onshore_wind_cf, solar_pv_cf]. Time coordinates are Gregorian numpy datetime64 at midnight, UTC day labels without a timezone. No DST correction. Default start 2030-01-01. Demand is daily mean MW, wind and PV are daily mean capacity factors in [0,1]. Multiply MW by 24 for daily MWh.

|Dictionary and key|Axes|Meaning|
|---|---|---|
|actuals.date|D|Requested days|
|actuals.values|D,C,V|One realized trajectory|
|forecasts.init_time|I|Issue dates, starting on the first day|
|forecasts.member|M|IDs 1 through 10, equally weighted|
|forecasts.lead_day|H|1 through 34 by default|
|forecasts.valid_time|I,H|Issue plus lead in calendar days|
|forecasts.values|I,M,H,C,V|Daily forecast members|
|forecasts.verification|I,H,C,V|Same realized path including future buffer, evaluation only|

All values are float64. Indices in Python start at zero. Match forecasts to truth by realization_id, valid date, country and variable. Include issue and member to identify each forecast. Never sum repeated verification rows. Member paths stay coherent within an issue. IDs do not imply physical continuity between issues. Each chunk contains issues starting in that chunk, including their full future windows. The last issues extend beyond the requested actual dates. Retain the verification buffer for scoring only. No hourly profiles, installed capacities or atmospheric regime labels are supplied.
