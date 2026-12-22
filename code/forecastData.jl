# ! scenario trees from realized and forecasted residual demand (data is created in synthData.jl)
# node data is in GW and region-major: all hours of the node for the first region of reg_arr, then the next region, ...

# advance a date by n days on the 365-day model calendar, skipping leap days
function shiftDate(date::Date, n_int::Int)
    dt = date
    for _ in 1:n_int
        dt += Day(1)
        (month(dt) == 2 && day(dt) == 29) && (dt += Day(1))
    end
    return dt
end

# node data of forecast path p for tree level l of the node starting at nodeDate
function ensLevelData(frc_nt, nodeDate::Date, l::Int, p::Int)
    regDay_arr = [Float32[] for _ in 1:numReg_int]
    for j in 0:(daysPerNode_int - 1)
        dt      = shiftDate(nodeDate, (l - 1) * daysPerNode_int + j)
        row_int = Dates.value(DateTime(dt) - frc_nt.start) ÷ 3_600_000 + 1
        (row_int >= 1 && row_int + 23 <= size(frc_nt.data, 1)) || error("forecast starting $(frc_nt.start) does not cover $(dt)")
        foreach(k -> append!(regDay_arr[k], frc_nt.data[row_int:row_int + 23, k, p]), 1:numReg_int)
    end
    data_arr = vcat(regDay_arr...)
    any(isnan, data_arr) && error("missing forecast values for $(nodeDate), level $(l), path $(p)")
    return data_arr
end

# daily means of a node's data, days x regions
nodeDayMeans(data_arr::Vector{Float32}) = [mean(data_arr[(k - 1) * dataDim_int + dd * 24 + 1 : (k - 1) * dataDim_int + (dd + 1) * 24]) for dd in 0:(daysPerNode_int - 1), k in 1:numReg_int]

# build the deterministic tree and every stochastic setup's tree from the ensemble forecasts, rooted at the already-realized node i
# levels >= 2 start at the node's third day, so the forecast for the node's second day (already part of the realized root) is not used
function compileEnsForecasts(d::Int, i::Int, real_nd::nodeData, nodeDate::Date, frc_nt)

    detLvl_int  = maximum(setups_dic[:det])
    maxLvl_int  = max(detLvl_int, maximum(s[2] for s in setups_dic[:stoch]))
    numPath_int = size(frc_nt.data, 3)

    lvlData_dic = Dict((l, p) => (l == 1 ? real_nd.data : ensLevelData(frc_nt, nodeDate, l, p)) for l in 1:maxLvl_int, p in 1:numPath_int)

    # deterministic: one randomly drawn forecast path
    pDet_int = rand(1:numPath_int)
    det_dic  = Dict{Int, nodeData}(l => nodeData(l, l, l - 1, lvlData_dic[(l, pDet_int)], 1.0) for l in 1:detLvl_int)

    # spread-skill on daily means per region, total of all regions as last entry: squared error of the ensemble mean and ensemble variance, both averaged over the node's days
    withTotal(m) = hcat(m, sum(m, dims = 2))
    sprSkl_arr = Vector{Tuple{Int,Int, Vector{Float32}, Vector{Float32}}}()
    for l in 2:maxLvl_int
        real_mat    = withTotal(nodeDayMeans(pfData_arr[i + l - 1].data))
        path_arr    = [withTotal(nodeDayMeans(lvlData_dic[(l, p)])) for p in 1:numPath_int]
        ensMean_mat = mean(path_arr)
        ensVar_mat  = sum((x .- ensMean_mat) .^ 2 for x in path_arr) ./ (numPath_int - 1)
        push!(sprSkl_arr, (d, l, Float32.(vec(mean((ensMean_mat .- real_mat) .^ 2, dims = 1))), Float32.(vec(mean(ensVar_mat, dims = 1)))))
    end

    # stochastic: cluster the forecast paths' daily means into a tree, each node takes the data of its medoid path
    stochRes_dic = Dict{Tuple{Int,Int}, Tuple{Dict{Int, nodeData}, Vector{Tuple{Int,Int}}}}()
    for s in setups_dic[:stoch]
        allPaths_dic = Dict(p => Float64.(vcat([nodeDayMeans(lvlData_dic[(l, p)]) for l in 1:s[2]]...)) for p in 1:numPath_int)
        nodeDic, nodePath_dic = buildStochTree(s[2], s[1], allPaths_dic, s)
        for (id, nd) in nodeDic
            nd.data = nd.lvl == 1 ? real_nd.data : lvlData_dic[(nd.lvl, nodePath_dic[id])]
        end
        stochRes_dic[s] = (nodeDic, [(nodeDic[id].lvl, nodeDic[id].ancestor) for id in 1:length(nodeDic)])
    end

    return det_dic, sprSkl_arr, stochRes_dic
end

# spread-skill check of the ensemble per lead time, on daily means in GW: RMSE of the ensemble mean vs ensemble spread
# for a calibrated ensemble with N members the RMSE matches sqrt((N+1)/N) * spread, so the spread is plotted with this factor; spread below RMSE means the ensemble is too narrow
function plotSpreadSkill(trackSprSkl_arr::Vector{Tuple{Int,Int,Vector{Float32},Vector{Float32}}}, numPath_int::Int, run_str::AbstractString = run_str)

    lvl_arr      = sort(unique(getindex.(trackSprSkl_arr, 2)))
    leadDays_arr = (lvl_arr .- 1) .* daysPerNode_int
    col_arr      = vcat(String.(reg_arr), "total")
    fac_fl       = sqrt((numPath_int + 1) / numPath_int)

    rmse_mat = [sqrt(mean(x[3][k] for x in trackSprSkl_arr if x[2] == l)) for l in lvl_arr, k in eachindex(col_arr)]
    spr_mat  = [fac_fl * sqrt(mean(x[4][k] for x in trackSprSkl_arr if x[2] == l)) for l in lvl_arr, k in eachindex(col_arr)]

    plt_arr = map(enumerate(col_arr)) do (k, c)
        p = plot(leadDays_arr, rmse_mat[:, k], label = "RMSE ensemble mean", marker = :circle, title = c, xlabel = "lead days", ylabel = "GW", xticks = leadDays_arr, ylims = (0, Inf))
        plot!(p, leadDays_arr, spr_mat[:, k], label = "ensemble spread", marker = :circle)
    end

    plt = plot(plt_arr..., layout = (1, length(col_arr)), size = (400 * length(col_arr), 400))
    savefig(plt, "results/spreadSkill_$(run_str).png")
    savefig(plt, "results/spreadSkill_$(run_str).svg")

    sprSkl_df = DataFrame(run = String[], lead_days = Int[], region = String[], rmse = Float64[], spread = Float64[], ratio = Float64[])
    for (n, ld) in enumerate(leadDays_arr), (k, c) in enumerate(col_arr)
        push!(sprSkl_df, (run_str, ld, c, rmse_mat[n, k], spr_mat[n, k], spr_mat[n, k] / rmse_mat[n, k]))
    end
    CSV.write("results/spreadSkill_$(run_str).csv", sprSkl_df)

    return plt
end

