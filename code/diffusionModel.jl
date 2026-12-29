
#region # * settings and objects
# diffusion model that breaks down daily residual demand into hourly profiles, auto-regressive on the two previous days
# all data inside the model is normalized per region to [-1,1], hourly data is region-major

const dayDim_int = 24 # hours generated per call, always one day
const contDim_int = 2 * dayDim_int # hours of historic context
const calDim_int = 9 # day of year as sine and cosine plus weekday
const embDim1_int = 256
const embDim2_int = 512
const difSteps_int = 1000
const beta_rng = range(1e-4, 0.02, length = difSteps_int)
const alphaBar_arr = cumprod(1.0 .- beta_rng)

# learnable scalar gain per context stream, initialized as no-op
struct streamGain
	scale::Vector{Float32}
end
Flux.@layer streamGain
streamGain() = streamGain(Float32[1.0])
(g::streamGain)(x) = g.scale[1] .* x

# denoising network
struct condDenoiser
	time_nn # diffusion step
	his_nn # hourly profiles of the previous two days
	cal_nn # calendar
	lvl_nn # daily levels of previous, current and next day
	last_nn # last hour of context
	main_nn
end
Flux.@layer condDenoiser

# trained model with normalization data
struct difSetup
	mod::condDenoiser
	ext::Matrix{Float64} # minimum and maximum of normalization interval in GW, 2 x regions
	normMean::Matrix{Float32} # smoothed daily mean per day of year in normalized space, 365 x regions
	ini::Vector{Float32} # mean historic context for the start of generation
end

#endregion

#region # * network definition

# ! create denoising network
function condDenoiser()

	time_nn = Chain(Dense(1, embDim1_int, relu), Dense(embDim1_int, embDim1_int), streamGain())
	his_nn = Chain(Conv((5,), numReg_int => 32, relu, pad = SamePad()), Conv((3,), 32 => 64, relu, pad = SamePad()), Flux.flatten, Dense(contDim_int * 64, embDim1_int, relu), Dense(embDim1_int, embDim1_int), streamGain())
	cal_nn = Chain(Dense(calDim_int, embDim1_int, relu), Dense(embDim1_int, embDim1_int, relu), Dense(embDim1_int, embDim1_int), streamGain())
	lvl_nn = Chain(Dense(3 * numReg_int, embDim1_int, relu), Dense(embDim1_int, embDim1_int), streamGain())
	last_nn = Chain(Dense(numReg_int, embDim1_int, relu), Dense(embDim1_int, embDim1_int), streamGain())
	main_nn = Chain(Dense(dayDim_int * numReg_int + embDim1_int * 5, embDim2_int, relu), Dense(embDim2_int, embDim2_int, relu), Dense(embDim2_int, embDim2_int, relu), Dense(embDim2_int, dayDim_int * numReg_int))

	return condDenoiser(time_nn, his_nn, cal_nn, lvl_nn, last_nn, main_nn)
end

# predict noise
(nn::condDenoiser)(x_mat, t_mat, his_mat, cal_mat, lvl_mat, last_mat) = nn.main_nn(vcat(x_mat, nn.time_nn(t_mat), nn.his_nn(reshape(his_mat, contDim_int, numReg_int, :)), nn.cal_nn(cal_mat), nn.lvl_nn(lvl_mat), nn.last_nn(last_mat)))

# last hour of context per region
lastHour(his_mat::AbstractMatrix{Float32}) = his_mat[contDim_int:contDim_int:contDim_int * numReg_int, :]

# day of year on the 365-day calendar (leap days use the following day)
noLeapDoy(dt::Date) = dayofyear(dt) - (isleapyear(dt) && month(dt) > 2 ? 1 : 0)

# calendar context with day of year as sine and cosine and weekday as binary vector
calVec(dt::Date) = vcat(Float32[sin(2π * noLeapDoy(dt) / 365), cos(2π * noLeapDoy(dt) / 365)], Float32.(1:7 .== dayofweek(dt)))

# level context with daily anomaly of current day and its change to previous and next day, input is regions x 3 (previous, current, next)
lvlVec(anom_mat::AbstractMatrix{Float32}) = vcat(anom_mat[:, 2] .- anom_mat[:, 1], anom_mat[:, 2], anom_mat[:, 3] .- anom_mat[:, 2])

#endregion

#region # * training

# ! get trained diffusion model for planning results, train and save if not available
function getDiffusion(capa_dic::Dict{Tuple{String,Symbol},Float64}; file_str::String = "intermediate/diffusion/diffusion_$(plan_str).jls", iter::Int = difIter_int)

	if isfile(file_str) return deserialize(file_str) end

	# historic residual demand from planning time-series and normalization with margin for synthetic extremes
	res_mat, yr_arr = readHisResDem(capa_dic)
	ext_mat = vcat(minimum(res_mat, dims = 1), maximum(res_mat, dims = 1)) |> (w -> w .+ [-1.0; 1.0] .* difMargin_fl .* (w[2:2, :] .- w[1:1, :]))
	data_mat = Float32.(normRes(res_mat, ext_mat))

	# smoothed daily mean per day of year from harmonic regression with one sine and cosine pair
	numDay_int = size(data_mat, 1) ÷ 24
	dayMean_mat = vcat([mean(data_mat[(d - 1) * 24 + 1 : d * 24, :], dims = 1) for d in 1:numDay_int]...)
	rawMean_mat = vcat([mean(dayMean_mat[d:365:end, :], dims = 1) for d in 1:365]...)
	har_mat = hcat(ones(365), cos.(2π .* (1:365) ./ 365), sin.(2π .* (1:365) ./ 365))
	normMean_mat = Float32.(har_mat * (har_mat \ Float64.(rawMean_mat)))

	# dates of training days and mean context for start on first of january
	date_arr = [shiftDate(Date(y, 1, 1), d - 1) for y in yr_arr for d in 1:365]
	ini_arr = vec(mean(hcat([vec(data_mat[n * 8760 - contDim_int + 1 : n * 8760, :]) for n in eachindex(yr_arr)]...), dims = 2))

	dif_obj = difSetup(trainDiffusion(data_mat, dayMean_mat .- normMean_mat[mod1.(1:numDay_int, 365), :], date_arr, iter), ext_mat, normMean_mat, ini_arr)
	mkpath(dirname(file_str))
	serialize(file_str, dif_obj)

	return dif_obj
end

# ! train denoising network on hourly profiles with daily anomalies as level context
function trainDiffusion(data_mat::Matrix{Float32}, anom_mat::Matrix{Float32}, date_arr::Vector{Date}, iter_int::Int; batch_int::Int = 128)

	Random.seed!(1)
	mod_obj = condDenoiser()
	opt_obj = Flux.setup(Flux.Adam(1e-3), mod_obj)
	numDay_int = length(date_arr)

	# context hours before a day, wrapping to the end of the data for the first days
	hisRows(srt_int::Int) = mod1.((srt_int - contDim_int):(srt_int - 1), size(data_mat, 1))

	smoLss_fl = Inf
	for itr in 1:iter_int

		# random days as batch
		day_arr = rand(1:numDay_int, batch_int)
		x0_mat = hcat([vec(data_mat[(d - 1) * 24 + 1 : d * 24, :]) for d in day_arr]...)
		his_mat = hcat([vec(data_mat[hisRows((d - 1) * 24 + 1), :]) for d in day_arr]...)
		cal_mat = hcat(calVec.(date_arr[day_arr])...)
		lvl_mat = hcat([lvlVec(anom_mat[[max(1, d - 1), d, min(numDay_int, d + 1)], :]') for d in day_arr]...)

		# forward pass with random diffusion step, noise on context to prevent overfitting
		t_arr = rand(1:difSteps_int, batch_int)
		eps_mat = randn(Float32, size(x0_mat))
		aBar_mat = reshape(Float32.(alphaBar_arr[t_arr]), 1, :)
		xt_mat = sqrt.(aBar_mat) .* x0_mat .+ sqrt.(1.0f0 .- aBar_mat) .* eps_mat
		hisNoise_mat = his_mat .+ randn(Float32, size(his_mat)) .* 0.05f0

		lss_fl, grad_arr = Flux.withgradient(m -> Flux.mse(m(xt_mat, reshape(Float32.(t_arr) ./ difSteps_int, 1, :), hisNoise_mat, cal_mat, lvl_mat, lastHour(hisNoise_mat)), eps_mat), mod_obj)
		Flux.update!(opt_obj, mod_obj, grad_arr[1])

		smoLss_fl = smoLss_fl == Inf ? lss_fl : 0.01 * lss_fl + 0.99 * smoLss_fl
		if itr % 500 == 0 println("diffusion training iteration $(itr) of $(iter_int), smoothed loss $(round(smoLss_fl, digits = 5))") end
	end

	return mod_obj
end

# ! hourly residual demand of historic years in GW from planning time-series and installed capacities, hours x regions of reg_arr
function readHisResDem(capa_dic::Dict{Tuple{String,Symbol},Float64})

	yr_arr = sort(unique(map(x -> parse(Int, split(split(x, "_")[end], ".")[1]), readdir("modelData/planning/timeSeries"))))
	res_mat = Matrix{Float64}(undef, 8760 * length(yr_arr), numReg_int)

	for (n, y) in enumerate(yr_arr)
		ts_dic = Dict(f => CSV.read("modelData/planning/timeSeries/par_$(f)_3ctr_$(y).csv", DataFrame) for f in ("demand", "wind", "pv"))
		regVal(f::String, r::String) = sort(filter(x -> x.region_1 == r, ts_dic[f]), :timestep_4)[!,:value]
		foreach(k -> res_mat[(n - 1) * 8760 + 1 : n * 8760, k] = regVal("demand", reg_arr[k]) .- get(capa_dic, (reg_arr[k], :wind), 0.0) .* regVal("wind", reg_arr[k]) .- get(capa_dic, (reg_arr[k], :pv), 0.0) .* regVal("pv", reg_arr[k]), 1:numReg_int)
	end

	return res_mat, yr_arr
end

# normalize residual demand in GW to [-1,1] per region (columns) and back
normRes(x::AbstractArray, ext_mat::Matrix{Float64}) = 2 .* (x .- ext_mat[1:1, :]) ./ (ext_mat[2:2, :] .- ext_mat[1:1, :]) .- 1
denormRes(x::AbstractArray, ext_mat::Matrix{Float64}) = (x .+ 1) ./ 2 .* (ext_mat[2:2, :] .- ext_mat[1:1, :]) .+ ext_mat[1:1, :]

#endregion

#region # * generation

# ! hourly profiles of consecutive days for a batch of paths, each path is auto-regressive on its own output
# his_mat is the initial context per path (contDim_int * regions x paths), lvl_arr the normalized daily means (regions x days x paths) including the day before the first and after the last generated day
function genPaths(dif_obj::difSetup, his_mat::Matrix{Float32}, start_arr::Vector{Date}, lvl_arr::Array{Float32,3}; steps::Float64 = difSampling_fl)

	numDay_int = size(lvl_arr, 2) - 2
	out_arr = Vector{Matrix{Float32}}(undef, numDay_int)

	# daily anomalies relative to the smoothed mean
	anom_arr = similar(lvl_arr)
	for d in 0:(numDay_int + 1), p in eachindex(start_arr)
		anom_arr[:, d + 1, p] = lvl_arr[:, d + 1, p] .- dif_obj.normMean[noLeapDoy(start_arr[p] + Day(d - 1)), :]
	end

	for d in 1:numDay_int
		cal_mat = hcat(calVec.(start_arr .+ Day(d - 1))...)
		lvlCtx_mat = hcat([lvlVec(anom_arr[:, d:d + 2, p]) for p in eachindex(start_arr)]...)
		x_mat = createDiff(dif_obj.mod, his_mat, cal_mat, lvlCtx_mat, steps)

		# shift to targeted daily mean and slide context forward
		out_arr[d] = shiftLvl(x_mat, lvl_arr[:, d + 1, :])
		his_mat = vcat([vcat(his_mat[(k - 1) * contDim_int + dayDim_int + 1 : k * contDim_int, :], out_arr[d][(k - 1) * dayDim_int + 1 : k * dayDim_int, :]) for k in 1:numReg_int]...)
	end

	return out_arr
end

# ! sample hourly profile with strided stochastic ddim steps
function createDiff(mod_obj::condDenoiser, his_mat::Matrix{Float32}, cal_mat::Matrix{Float32}, lvl_mat::Matrix{Float32}, steps_fl::Float64; eta_fl::Float32 = 1.0f0)

	# embeddings of context only computed once
	ctx_mat = vcat(mod_obj.his_nn(reshape(his_mat, contDim_int, numReg_int, :)), mod_obj.cal_nn(cal_mat), mod_obj.lvl_nn(lvl_mat), mod_obj.last_nn(lastHour(his_mat)))
	x_mat = randn(Float32, dayDim_int * numReg_int, size(his_mat, 2))
	tau_arr = round.(Int, range(1, difSteps_int, length = Int(floor(steps_fl * difSteps_int))))

	for idx in length(tau_arr):-1:1
		t_int, tNext_int = tau_arr[idx], idx > 1 ? tau_arr[idx - 1] : 0
		aBar_fl, aBarNext_fl = Float32(alphaBar_arr[t_int]), tNext_int > 0 ? Float32(alphaBar_arr[tNext_int]) : 1.0f0

		# predict noise and the denoised profile, then step towards it with stochastic component
		eps_mat = mod_obj.main_nn(vcat(x_mat, mod_obj.time_nn(fill(Float32(t_int) / difSteps_int, 1, size(x_mat, 2))), ctx_mat))
		sig_fl = tNext_int > 0 ? eta_fl * sqrt((1.0f0 - aBarNext_fl) / (1.0f0 - aBar_fl) * (1.0f0 - aBar_fl / aBarNext_fl)) : 0.0f0
		x0_mat = (x_mat .- sqrt(1.0f0 - aBar_fl) .* eps_mat) ./ sqrt(aBar_fl)
		x_mat = sqrt(aBarNext_fl) .* x0_mat .+ sqrt(max(0.0f0, 1.0f0 - aBarNext_fl - sig_fl^2)) .* eps_mat .+ sig_fl .* randn(Float32, size(x_mat))
	end

	return x_mat
end

# ! shift profiles in artanh space until their daily mean matches the target (regions x paths), stays within normalization interval
function shiftLvl(x_mat::Matrix{Float32}, lvl_mat::AbstractMatrix{Float32}; tol_fl::Float64 = 1e-6)

	out_mat = clamp.(x_mat, -0.9999f0, 0.9999f0)
	for p in axes(out_mat, 2), k in 1:numReg_int
		rng = (k - 1) * dayDim_int + 1 : k * dayDim_int
		tar_fl = clamp(Float64(lvl_mat[k, p]), -0.9999, 0.9999)
		day_arr = atanh.(Float64.(out_mat[rng, p]))
		# shift is monotonic in the mean, so a few newton steps suffice
		shift_fl = 0.0
		for _ in 1:50
			cur_arr = tanh.(day_arr .+ shift_fl)
			gap_fl = tar_fl - mean(cur_arr)
			if abs(gap_fl) < tol_fl break end
			shift_fl += gap_fl / max(mean(1 .- cur_arr .^ 2), 1e-6)
		end
		out_mat[rng, p] = Float32.(tanh.(day_arr .+ shift_fl))
	end

	return out_mat
end

#endregion
