using CSV, DataFrames, Dates, Parquet2

# ! convert historical PECD planning actuals to planning time-series (run from repository root)
# source has hourly demand in MW and onshore wind and pv capacity factors per country, leap days are omitted

inFile_str = "preprocessing/data/timeSeries/planning_actuals_full_history.parquet"
outDir_str = "modelData/planning/timeSeries"
relCtr_arr = ["CH", "DE", "FR"]
relYear_arr = collect(1982:2016) # common period of all three variables

act_df = DataFrame(Parquet2.Dataset(inFile_str); copycols = true)
act_df[!,:year] = year.(act_df[!,:valid_time])
filter!(x -> x.country in relCtr_arr && x.year in relYear_arr, act_df)

for y in relYear_arr

	y_df = sort(filter(x -> x.year == y, act_df), [:country, :valid_time])

	# check for complete years without missing values
	if any(nrow.(collect(groupby(y_df, :country))) .!= 8760) error("year $(y) does not have 8760 hours for every country") end
	if any(ismissing, Matrix(y_df[!,[:demand_mw, :onshore_wind_cf, :solar_pv_cf]])) error("missing values in year $(y)") end

	# hour of year per country
	transform!(groupby(y_df, :country), :valid_time => (x -> string.("h", lpad.(1:length(x), 4, "0"))) => :timestep_4)

	# write demand in GW
	dem_df = DataFrame(region_1 = y_df[!,:country], carrier_1 = "electricity", timestep_4 = y_df[!,:timestep_4], scenario = "scr$(y)", parameter = "dem", value = y_df[!,:demand_mw] ./ 1000)
	CSV.write("$(outDir_str)/par_demand_3ctr_$(y).csv", dem_df)

	# write capacity factors of renewables
	for (col, te) in ((:onshore_wind_cf, "wind"), (:solar_pv_cf, "pv"))
		re_df = DataFrame(region_1 = y_df[!,:country], technology_1 = te, timestep_4 = y_df[!,:timestep_4], scenario = "scr$(y)", parameter = "avaConv", value = y_df[!,col])
		CSV.write("$(outDir_str)/par_$(te)_3ctr_$(y).csv", re_df)
	end
end
