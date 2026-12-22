
#region # * synthetic realized and forecasted residual demand
# daily generator output is downscaled with hourly profiles of a historic year and converted to residual demand with the installed capacities of the planning results
# node data is in GW and region-major, forecasts per node are indexed [hour since first valid day, region, member]

# ! perfect foresight nodes and ensemble forecasts per node from the synthetic generator
function readSynthData(start_date::Date)

	numNodes_int = (yRun * 365) ÷ daysPerNode_int + lvlMax_int
	frcNodes_int = numNodes_int - lvlMax_int
	day_arr = [shiftDate(start_date, n) for n in 0:(numNodes_int * daysPerNode_int - 1)]

	# generator counts leap days, model calendar skips them
	ctr_arr, actMean_dic, frcVal_dic = runSynthGenerator(Dates.value(day_arr[end] - start_date) + 1, start_date)

	capa_dic = readReCapa(plan_str)
	prf_dic = Dict{Int,Dict{Tuple{String,Symbol},Matrix{Float64}}}()

	#region # * realized nodes

	all(x -> haskey(actMean_dic, x), day_arr) || error("synthetic actuals do not cover all required days")
	actDay_dic = Dict(x => dayResDem(x, actMean_dic[x], prf_dic, capa_dic) for x in day_arr)

	# single chain of nodes, each node's ancestor is the previous one
	nodeVec(dt_arr::Vector{Date}) = Float32.(vcat([vcat([actDay_dic[x][:, k] for x in dt_arr]...) for k in 1:numReg_int]...))
	pfData_arr = map(i -> nodeData(i, i, i - 1, nodeVec(day_arr[(i - 1) * daysPerNode_int + 1 : i * daysPerNode_int]), 1.0), 1:numNodes_int)

	#endregion

	#region # * ensemble forecasts

	# each node uses the latest forecast issued on or before its first day
	init_arr = sort(collect(keys(frcVal_dic)))
	nodeDate_arr = [shiftDate(start_date, (i - 1) * daysPerNode_int) for i in 1:frcNodes_int]
	nodeInit_arr = map(x -> findlast(<=(x), init_arr) |> (y -> isnothing(y) ? error("no synthetic forecast issued on or before $(x)") : init_arr[y]), nodeDate_arr)

	# hourly data per issue indexed [hour since first valid day, region, member], first valid day is the day after issue and leap days are kept
	frc_dic = Dict{Date, NamedTuple{(:start, :data), Tuple{DateTime, Array{Float32, 3}}}}()
	for x in unique(nodeInit_arr)
		val_arr = frcVal_dic[x]
		data_arr = Array{Float32,3}(undef, 24 * size(val_arr, 2), numReg_int, size(val_arr, 1))
		for m in axes(val_arr, 1), h in axes(val_arr, 2)
			data_arr[(h - 1) * 24 + 1 : h * 24, :, m] = dayResDem(x + Day(h), meanDic(val_arr[m, h, :, :], ctr_arr), prf_dic, capa_dic)
		end
		frc_dic[x] = (start = DateTime(x + Day(1)), data = data_arr)
	end

	#endregion

	return pfData_arr, [frc_dic[x] for x in nodeInit_arr]
end

# ! run python generator via PythonCall, returns countries, daily means per day and daily forecasts per issue indexed [member, lead day, country, variable]
function runSynthGenerator(days_int::Int, start_date::Date; model::AbstractString = synthMod_str, seed::Int = synthSeed_int, pkgDir::AbstractString = synthPkgDir_str)

	# make package importable and load fitted model
	sys_obj = pyimport("sys")
	if !(pkgDir in pyconvert(Vector{String}, sys_obj.path)) sys_obj.path.insert(0, pkgDir) end
	gen_obj = pyimport("generator").JointEnergyGenerator.load(model_dir = joinpath(pkgDir, "models", model))

	ctr_arr = String[]
	actMean_dic = Dict{Date,Dict{String,NTuple{3,Float64}}}()
	frcVal_dic = Dict{Date,Array{Float64,4}}()

	# consume chunks of one continuous stream (a new call would reset the generator state)
	for x in gen_obj.stream(seed = seed, start_date = string(start_date), days = days_int, forecast_horizon = 34, issue_interval_days = daysPerNode_int, chunk_days = 90)
		act_obj, frc_obj = x[0], x[1]
		ctr_arr = pyconvert(Vector{String}, act_obj["country"].tolist())
		if pyconvert(Vector{String}, act_obj["variable"].tolist()) != ["demand_mw", "onshore_wind_cf", "solar_pv_cf"] error("unexpected variable order of synthetic generator") end

		# daily means per day and country, demand in MW and capacity factors
		actVal_arr = pyconvert(Array{Float64,3}, act_obj["values"])
		foreach(d -> actMean_dic[d[2]] = meanDic(actVal_arr[d[1], :, :], ctr_arr), enumerate(pyDate(act_obj["date"])))

		# daily forecast members per issue
		frcVal_arr = pyconvert(Array{Float64,5}, frc_obj["values"])
		foreach(i -> frcVal_dic[i[2]] = frcVal_arr[i[1], :, :, :, :], enumerate(pyDate(frc_obj["init_time"])))
	end

	return ctr_arr, actMean_dic, frcVal_dic
end

# convert numpy datetime64 array to dates
pyDate(x::Py) = Date(1970, 1, 1) .+ Day.(pyconvert(Vector{Int}, x.astype("datetime64[D]").astype("int64")))

#endregion

#region # * downscaling and conversion to residual demand

# ! hourly residual demand of one day in GW, rows are hours and columns regions of reg_arr
function dayResDem(dt::Date, mean_dic::Dict{String,NTuple{3,Float64}}, prf_dic::Dict{Int,Dict{Tuple{String,Symbol},Matrix{Float64}}}, capa_dic::Dict{Tuple{String,Symbol},Float64})

	yr_int, d_int = prfDay(dt)
	yrPrf_dic = get!(() -> readHourPrf(yr_int), prf_dic, yr_int)

	# demand profile is scaled to the daily mean (generator in MW, profile in GW), capacity factors are scaled within [0,1]
	resDem_arr = map(reg_arr) do r
		dem_fl, wind_fl, pv_fl = mean_dic[r]
		demPrf_arr = yrPrf_dic[(r, :dem)][:, d_int]
		return demPrf_arr .* (dem_fl / 1000 / mean(demPrf_arr)) .- get(capa_dic, (r, :wind), 0.0) .* scaleCf(yrPrf_dic[(r, :wind)][:, d_int], wind_fl) .- get(capa_dic, (r, :pv), 0.0) .* scaleCf(yrPrf_dic[(r, :pv)][:, d_int], pv_fl)
	end

	return hcat(resDem_arr...)
end

# ! scale hourly capacity factor profile to daily mean, excess above one is spread across the other hours
function scaleCf(prf_arr::Vector{Float64}, mean_fl::Float64)

	if sum(prf_arr) < 1e-6 return fill(mean_fl, 24) end
	cf_arr = prf_arr .* (24 * mean_fl / sum(prf_arr))

	for _ in 1:10
		cf_arr = min.(cf_arr, 1.0)
		free_arr = cf_arr .< 1.0
		gap_fl = 24 * mean_fl - sum(cf_arr)
		if gap_fl < 1e-9 || !any(free_arr) break end
		freeSum_fl = sum(cf_arr[free_arr])
		cf_arr[free_arr] .+= freeSum_fl < 1e-9 ? gap_fl / count(free_arr) : gap_fl .* cf_arr[free_arr] ./ freeSum_fl
	end

	return cf_arr
end

# historic profile year and day of the 365-day calendar used to shape a synthetic day, profile years are cycled over synthetic years (leap days use the profile of the following day)
prfDay(dt::Date) = (synthPrfYr_arr[mod1(year(dt) - year(start_date) + 1, length(synthPrfYr_arr))], dayofyear(dt) - (isleapyear(dt) && month(dt) > 2 ? 1 : 0))

# daily means per region (demand in MW, capacity factors) from a countries x variables matrix
meanDic(val_mat::AbstractMatrix{Float64}, ctr_arr::Vector{String}) = Dict{String,NTuple{3,Float64}}(ctr_arr[c] => Tuple(val_mat[c, :]) for c in eachindex(ctr_arr))

# ! read hourly profiles of planning time-series (demand in GW, capacity factors of wind and pv) as hours x days matrices per region
function readHourPrf(yr_int::Int)

	prf_dic = Dict{Tuple{String,Symbol},Matrix{Float64}}()
	for (var, file_str) in ((:dem, "demand"), (:wind, "wind"), (:pv, "pv"))
		prf_df = CSV.read("modelData/planning/timeSeries/par_$(file_str)_3ctr_$(yr_int).csv", DataFrame)
		foreach(r -> prf_dic[(r, var)] = reshape(Float64.(sort(filter(x -> x.region_1 == r, prf_df), :timestep_4)[!,:value]), 24, 365), reg_arr)
	end

	return prf_dic
end

# ! installed wind and pv capacities of the planning results in GW
function readReCapa(plan_str::AbstractString)

	capa_df = filter(x -> x.technology_1 in ("wind", "pv"), CSV.read("intermediate/capacity_$(plan_str)/par_capaConv.csv", DataFrame))
	return Dict{Tuple{String,Symbol},Float64}((String(x.region_1), Symbol(x.technology_1)) => Float64(x.value) for x in eachrow(capa_df))
end

#endregion
