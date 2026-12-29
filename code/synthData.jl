
#region # * synthetic realized and forecasted residual demand
# daily generator output is converted to daily residual demand with the installed capacities of the planning results and broken down into hours with the diffusion model
# node data is in GW and region-major, forecasts per node are indexed [hour since first valid day, region, member]

# ! perfect foresight nodes and ensemble forecasts per node from the synthetic generator
function readSynthData(start_date::Date)

	numNodes_int = (yRun * 365) ÷ daysPerNode_int + lvlMax_int
	frcNodes_int = numNodes_int - lvlMax_int
	day_arr = [shiftDate(start_date, n) for n in 0:(numNodes_int * daysPerNode_int - 1)]

	# generator counts leap days, model calendar skips them
	real_arr = collect(start_date:Day(1):day_arr[end])
	ctr_arr, actMean_dic, frcVal_dic = runSynthGenerator(length(real_arr), start_date)
	all(x -> haskey(actMean_dic, x), real_arr) || error("synthetic actuals do not cover all required days")

	capa_dic = readReCapa(plan_str)
	dif_obj = getDiffusion(capa_dic)
	Random.seed!(synthSeed_int)

	# normalized daily residual demand per region
	dayLvl(mean_dic::Dict{String,NTuple{3,Float64}}) = Float32.(vec(normRes(reshape([resDay(mean_dic[r], r, capa_dic) for r in reg_arr], 1, :), dif_obj.ext)))
	toGw(x_arr::AbstractVector{Float32}) = denormRes(Float64.(reshape(x_arr, dayDim_int, numReg_int)), dif_obj.ext)

	#region # * realized nodes

	# hourly profiles of all calendar days as one auto-regressive path, levels of first and last day are repeated as previous and next day
	actLvl_mat = hcat([dayLvl(actMean_dic[x]) for x in real_arr]...)
	actHour_arr = genPaths(dif_obj, reshape(dif_obj.ini, :, 1), [start_date], reshape(hcat(actLvl_mat[:, 1], actLvl_mat, actLvl_mat[:, end]), numReg_int, :, 1))
	actHour_dic = Dict(real_arr[d] => actHour_arr[d][:, 1] for d in eachindex(real_arr))
	actGw_dic = Dict(x => toGw(actHour_dic[x]) for x in real_arr)

	# check daily conservation
	cons_fl = maximum(maximum(abs.(vec(mean(actGw_dic[x], dims = 1)) .- [resDay(actMean_dic[x][r], r, capa_dic) for r in reg_arr])) for x in real_arr)
	println("synthetic realized data: maximum deviation of daily mean from target $(round(cons_fl, sigdigits = 3)) GW")

	# single chain of nodes, each node's ancestor is the previous one
	nodeVec(dt_arr::Vector{Date}) = Float32.(vcat([vcat([actGw_dic[x][:, k] for x in dt_arr]...) for k in 1:numReg_int]...))
	pfData_arr = map(i -> nodeData(i, i, i - 1, nodeVec(day_arr[(i - 1) * daysPerNode_int + 1 : i * daysPerNode_int]), 1.0), 1:numNodes_int)

	#endregion

	#region # * ensemble forecasts

	# each node uses the latest forecast issued on or before its first day
	init_arr = sort(collect(keys(frcVal_dic)))
	nodeDate_arr = [shiftDate(start_date, (i - 1) * daysPerNode_int) for i in 1:frcNodes_int]
	nodeInit_arr = map(x -> findlast(<=(x), init_arr) |> (y -> isnothing(y) ? error("no synthetic forecast issued on or before $(x)") : init_arr[y]), nodeDate_arr)
	iss_arr = unique(nodeInit_arr)

	# only generate leads required by the deepest tree level
	numMem_int = size(frcVal_dic[iss_arr[1]], 1)
	lead_int = maximum(Dates.value(shiftDate(nodeDate_arr[i], lvlMax_int * daysPerNode_int - 1) - nodeInit_arr[i]) for i in 1:frcNodes_int)
	if lead_int > size(frcVal_dic[iss_arr[1]], 2) error("forecast horizon of synthetic generator too short for $(lvlMax_int) tree levels") end

	# context of each path is the realized profile of the day before and on issue, before the first day the mean historic context is used
	dayMat(dt::Date) = haskey(actHour_dic, dt) ? reshape(actHour_dic[dt], dayDim_int, numReg_int) : reshape(dif_obj.ini, contDim_int, numReg_int)[dayDim_int + 1 : end, :]
	hisCtx(dt::Date) = vcat([vcat(dayMat(dt - Day(1))[:, k], dayMat(dt)[:, k]) for k in 1:numReg_int]...)

	# for the daily mean option, the deterministic forecast is an additional path per issue whose daily levels are the mean of the members' levels
	if !(detFrc_sym in (:random, :dailyMean)) error("unknown option $(detFrc_sym) for deterministic forecast") end
	numDet_int = detFrc_sym == :dailyMean ? 1 : 0
	numPath_int = numMem_int + numDet_int

	# all paths of all issues as one batch, issue-major with deterministic path last, level on issue is realized and level of last lead is repeated as next day
	path_arr = [(x, m) for x in iss_arr for m in 1:numPath_int]
	lvl_arr = Array{Float32,3}(undef, numReg_int, lead_int + 2, length(path_arr))
	for (p, (x, m)) in enumerate(path_arr)
		lvl_arr[:, 1, p] = dayLvl(actMean_dic[x])
		if m > numMem_int
			lvl_arr[:, 2:lead_int + 1, p] = mean(lvl_arr[:, 2:lead_int + 1, p - numMem_int : p - 1], dims = 3)
		else
			foreach(h -> lvl_arr[:, h + 1, p] = dayLvl(meanDic(frcVal_dic[x][m, h, :, :], ctr_arr)), 1:lead_int)
		end
		lvl_arr[:, lead_int + 2, p] = lvl_arr[:, lead_int + 1, p]
	end
	frcHour_arr = genPaths(dif_obj, hcat(hisCtx.(first.(path_arr))...), first.(path_arr) .+ Day(1), lvl_arr)

	# hourly data per issue indexed [hour since first valid day, region, path], first valid day is the day after issue and leap days are kept
	# members are in data, deterministic path in det (empty for random option)
	frc_dic = Dict{Date, NamedTuple{(:start, :data, :det), Tuple{DateTime, Array{Float32, 3}, Array{Float32, 3}}}}()
	for (i, x) in enumerate(iss_arr)
		all_arr = Array{Float32,3}(undef, dayDim_int * lead_int, numReg_int, numPath_int)
		for m in 1:numPath_int, h in 1:lead_int
			all_arr[(h - 1) * dayDim_int + 1 : h * dayDim_int, :, m] = toGw(frcHour_arr[h][:, (i - 1) * numPath_int + m])
		end
		frc_dic[x] = (start = DateTime(x + Day(1)), data = all_arr[:, :, 1:numMem_int], det = all_arr[:, :, numMem_int + 1 : end])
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

# daily means per region (demand in MW, capacity factors) from a countries x variables matrix
meanDic(val_mat::AbstractMatrix{Float64}, ctr_arr::Vector{String}) = Dict{String,NTuple{3,Float64}}(ctr_arr[c] => Tuple(val_mat[c, :]) for c in eachindex(ctr_arr))

# daily residual demand of a region in GW from daily means of demand in MW and capacity factors
resDay(mean_tup::NTuple{3,Float64}, r::String, capa_dic::Dict{Tuple{String,Symbol},Float64}) = mean_tup[1] / 1000 - get(capa_dic, (r, :wind), 0.0) * mean_tup[2] - get(capa_dic, (r, :pv), 0.0) * mean_tup[3]

# ! installed wind and pv capacities of the planning results in GW
function readReCapa(plan_str::AbstractString)

	capa_df = filter(x -> x.technology_1 in ("wind", "pv"), CSV.read("intermediate/capacity_$(plan_str)/par_capaConv.csv", DataFrame))
	return Dict{Tuple{String,Symbol},Float64}((String(x.region_1), Symbol(x.technology_1)) => Float64(x.value) for x in eachrow(capa_df))
end

#endregion

#region # * validation

# ! compare synthetic realized residual demand with historic data per region and in total: duration curve, daily and yearly profile and deficit events
function analyseSynthData(pfData_arr::Vector{nodeData}, name_str::AbstractString = run_str)

	# hourly residual demand in GW of historic years and synthetic nodes, total of all regions as last column
	his_mat, ~ = readHisResDem(readReCapa(plan_str))
	syn_mat = Float64.(vcat([reshape(x.data, dataDim_int, numReg_int) for x in pfData_arr]...))
	his_mat, syn_mat = hcat(his_mat, sum(his_mat, dims = 2)), hcat(syn_mat, sum(syn_mat, dims = 2))
	col_arr = vcat(reg_arr, "total")

	thrs_arr = collect(0.1:0.1:0.7)
	maxDur_int = 21
	qnt_rng = range(0, 1, length = 1000)

	err_df = DataFrame(region = String[], durationCurve = Float64[], dailyProfile = Float64[], yearlyProfile = Float64[])
	plt_dic = Dict(x => [] for x in (:dur, :day, :year))
	drght_pl = plot(layout = (length(thrs_arr), length(col_arr)), size = (400 * length(col_arr), 300 * length(thrs_arr)))

	for (k, c) in enumerate(col_arr)
		his_arr, syn_arr = his_mat[:, k], syn_mat[:, k]

		# duration curve, daily profile and yearly profile of weekly means, errors are mean absolute differences in GW
		durHis_arr, durSyn_arr = quantile(his_arr, qnt_rng), quantile(syn_arr, qnt_rng)
		dayHis_arr, daySyn_arr = vec(mean(reshape(his_arr, 24, :), dims = 2)), vec(mean(reshape(syn_arr, 24, :), dims = 2))
		yearHis_arr, yearSyn_arr = weekProfile(his_arr), weekProfile(syn_arr)
		push!(err_df, (c, mean(abs.(durHis_arr .- durSyn_arr)), mean(abs.(dayHis_arr .- daySyn_arr)), mean(abs.(yearHis_arr .- yearSyn_arr))))

		for (sym, his, syn, xlab) in ((:dur, durHis_arr, durSyn_arr, "quantile"), (:day, dayHis_arr, daySyn_arr, "hour"), (:year, yearHis_arr, yearSyn_arr, "week"))
			push!(plt_dic[sym], plot(sym == :dur ? qnt_rng : eachindex(his), his, label = "historic", title = c, xlabel = xlab, ylabel = "GW"))
			plot!(plt_dic[sym][end], sym == :dur ? qnt_rng : eachindex(syn), syn, label = "synthetic")
		end

		# deficit events per year with mean daily residual demand above historic quantiles by minimum duration
		dayMeanHis_arr, dayMeanSyn_arr = vec(mean(reshape(his_arr, 24, :), dims = 1)), vec(mean(reshape(syn_arr, 24, :), dims = 1))
		for (t, i) in enumerate(thrs_arr)
			sp_int = (t - 1) * length(col_arr) + k
			thrs_fl = quantile(dayMeanHis_arr, 1.0 - i)
			plot!(drght_pl, 2:maxDur_int, vmbt(dayMeanHis_arr, thrs_fl, maxDur_int)[2:end], sp = sp_int, title = "$(c)  i = $(i)", label = "historic", xlabel = "duration (days)", ylabel = "events per year")
			plot!(drght_pl, 2:maxDur_int, vmbt(dayMeanSyn_arr, thrs_fl, maxDur_int)[2:end], sp = sp_int, label = "synthetic")
		end
	end

	# write plots and errors
	for (sym, file_str) in ((:dur, "durationCurve"), (:day, "dailyProfile"), (:year, "yearlyProfile"))
		plt = plot(plt_dic[sym]..., layout = (1, length(col_arr)), size = (400 * length(col_arr), 400))
		foreach(x -> savefig(plt, "results/$(file_str)_$(name_str).$(x)"), ("png", "svg"))
	end
	foreach(x -> savefig(drght_pl, "results/droughts_$(name_str).$(x)"), ("png", "svg"))
	CSV.write("results/synthErr_$(name_str).csv", err_df)

	return err_df
end

# mean per week of an hourly time-series starting on first of january, hours are cycled over the year and the last day joins week 52
weekProfile(h_arr::Vector{Float64}) = [mean(h_arr[min.(52, mod.(0:length(h_arr) - 1, 8760) .÷ 168 .+ 1) .== w]) for w in 1:52]

# ! frequency per year of periods with mean daily value above threshold by minimum duration, longer periods are searched first and their days excluded from shorter ones (Kittel and Schill)
function vmbt(day_arr::Vector{Float64}, thrs_fl::Float64, maxDur_int::Int)

	avail_arr = trues(length(day_arr))
	cnt_arr = zeros(Int, maxDur_int)

	for dur in maxDur_int:-1:1
		t = dur
		while t <= length(day_arr)
			if all(avail_arr[t - dur + 1 : t]) && mean(day_arr[t - dur + 1 : t]) > thrs_fl
				cnt_arr[dur] += 1
				avail_arr[t - dur + 1 : t] .= false
				t += dur
			else
				t += 1
			end
		end
	end

	return [sum(cnt_arr[d:end]) for d in 1:maxDur_int] ./ (length(day_arr) / 365)
end

#endregion
