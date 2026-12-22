
# use forecasts to set residual demand in energy balance constraints of dispatch model
function setResidualDemand!(dis_mod::anyModel, node_dic::Dict{Int, nodeData}, nameId_arr::Vector{Tuple{String,Int}})

    cns_df = dis_mod.parts.bal.cns[:enBalElectricity]

    # time-step mapping
    tsLvl_int = dis_mod.sets[:Ts].height
    nodeToHour_dic = Dict{Int, Int}()
    for (id, node) in dis_mod.sets[:Ts].nodes
        node.lvl != tsLvl_int && continue
        nodeToHour_dic[id] = parse(Int, node.val[2:end]) |> (h -> mod1(h, dataDim_int))
    end
    regIdx_dic = Dict(String(r) => k for (k, r) in enumerate(reg_arr))

    # scenario id in model to node id in data mapping
    allScr_arr  = filter(x -> x.val != "none", collect(values(dis_mod.sets[:scr].nodes)))
    nodeNameId_dic = Dict(x.val => x.idx for x in allScr_arr)
    scrEntr_dic = Dict(nodeNameId_dic[x[1]] => x[2] for x in nameId_arr)

    # node data is region-major in GW
    for s in groupby(cns_df, :scr)
        data_vec = node_dic[scrEntr_dic[s.scr[1]]].data
        foreach(r -> set_normalized_rhs(r.cns, r.scaFac * data_vec[(regIdx_dic[dis_mod.sets[:R].nodes[r.R_dis].val] - 1) * dataDim_int + nodeToHour_dic[r.Ts_dis]]), eachrow(s))
    end

    return scrEntr_dic

end

# update scenario probability weights in cost constraints based on marginal probabilities from the data tree
function updateScrProb!(dis_mod::anyModel, node_dic::Dict{Int, nodeData}, varToScr_dic::Dict{Symbol, Dict{VariableRef, Int64}}, scrEntr_dic::Dict{Int, Int})

    curProb_dic = Dict(x.scr => x.val for x in eachrow(unique(select(dis_mod.parts.obj.par[:scrProb].data, [:scr,:val]))))
    root_int    = filter(x -> x.lvl == 1, collect(values(node_dic)))[1].id
    marProb_dic = Dict(root_int => 1.0)
    for x in filter(x -> x != root_int, sort(collect(keys(node_dic))))
        marProb_dic[x] = marProb_dic[node_dic[x].ancestor] * node_dic[x].prob
    end

    corFacProb_dic = Dict(x => marProb_dic[scrEntr_dic[x]] / curProb_dic[x] for x in keys(curProb_dic))
    dis_mod.parts.obj.par[:scrProb].data[!,:val] = map(x -> marProb_dic[scrEntr_dic[x]], dis_mod.parts.obj.par[:scrProb].data[!,:scr])

    for c in keys(varToScr_dic)
        for cns in dis_mod.parts.cost.cns[c][!,:cns]
            cns_dic = constraint_object(cns).func.terms
            for v in keys(cns_dic)
                haskey(varToScr_dic[c], v) && set_normalized_coefficient(cns, v, cns_dic[v] * corFacProb_dic[varToScr_dic[c][v]])
            end
        end
    end

end

# update initial storage levels for the next iteration based on the previous iteration's realized end-of-day levels
# WARNING: levels are positive, requires newest AnyMOD version (see warning in mainScript.jl)
# rescaling the rhs by the ratio of new and old level is only exact without storage inflow (stInflow) in the first time-step
function updateStLvlStart!(dis_mod::anyModel, firstScr_df::DataFrame)

    newLvl_dic = Dict((x.R_dis, x.Te) => x.value for x in eachrow(firstScr_df))

    for tSym in keys(dis_mod.parts.tech)

        if !(:stBal in keys(dis_mod.parts.tech[tSym].cns)) || !(:stLvlStart in keys(dis_mod.parts.tech[tSym].par))
            continue
        end

        cns_df    = dis_mod.parts.tech[tSym].cns[:stBal]
        minTs_int = minimum(cns_df[!,:Ts_dis])
        start_df  = filter(x -> x.Ts_dis == minTs_int, cns_df)

        par_df      = dis_mod.parts.tech[tSym].par[:stLvlStart].data
        corFac_dic  = Dict((x.R_dis, x.Te) => newLvl_dic[(x.R_dis, x.Te)] / x.val for x in eachrow(par_df))
        foreach(r -> set_normalized_rhs(r.cns, normalized_rhs(r.cns) * corFac_dic[(r.R_dis, r.Te)]), eachrow(start_df))

        par_df[!,:val] = map(x -> newLvl_dic[(x.R_dis, x.Te)], eachrow(par_df))
    end

end

# update terminal value of storage levels at the end of the horizon based on the dual values from the original planning run
function updateCostVarStLvl!(dis_mod::anyModel, l_int::Int, d::Int)

    endDay_int = d + l_int * daysPerNode_int - 1
    hour_int   = mod1(endDay_int, 365) * 24

    dual_df      = filter(x -> x.timestep == hour_int, CSV.read("intermediate/storage_" * plan_str * "/dualLevels.csv", DataFrame))
    newCost_dic  = Dict((lookupString(x.region, dis_mod.sets[:R]), lookupString(x.technology, dis_mod.sets[:Te])) => x.dual for x in eachrow(dual_df))

    par_df     = dis_mod.parts.cost.par[:costVarStLvl].data
    corFac_dic = Dict((x.R_dis, x.Te) => newCost_dic[(x.R_dis, x.Te)] / x.val for x in eachrow(par_df))

    varToReg_dic = Dict{VariableRef, Tuple{Int,Int}}()
    for tSym in keys(dis_mod.parts.tech)
        if !(:stLvl in keys(dis_mod.parts.tech[tSym].var))
            continue
        end
        var_df    = dis_mod.parts.tech[tSym].var[:stLvl]
        maxTs_int = maximum(var_df[!,:Ts_dis])
        foreach(x -> varToReg_dic[collect(x.var.terms)[1][1]] = (x.R_dis, x.Te), eachrow(filter(x -> x.Ts_dis == maxTs_int, var_df)))
    end

    for cns in dis_mod.parts.cost.cns[:costVarStLvl][!,:cns]
        cns_dic = constraint_object(cns).func.terms
        for v in keys(cns_dic)
            if haskey(varToReg_dic, v)
                set_normalized_coefficient(cns, v, cns_dic[v] * corFac_dic[varToReg_dic[v]])
            end
        end
    end

    par_df[!,:val] = map(x -> newCost_dic[(x.R_dis, x.Te)], eachrow(par_df))

end

function analyseDispatch(dis_mod::anyModel)
    enBal_df   = filter(x -> x.scr == 1, dis_mod.parts.bal.cns[:enBalElectricity])
    resDem_fl  = sum(normalized_rhs.(enBal_df[!,:cns]))
    crt_fl     = sum(value.(enBal_df[!,:cns]) .- normalized_rhs.(enBal_df[!,:cns]))
    thermal_fl = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.tech[:ccgt].var[:gen])[!,:var]))
    allExc_df = filter(x -> x.scr == 1, dis_mod.parts.exc[:powerGrid].var[:exc])
    lossExc_df =addLossesExc(allExc_df, dis_mod.parts.exc[:powerGrid], dis_mod.sets)
    excLoss_fl =sum(value.(allExc_df[!,:var])) - sum(value.(lossExc_df[!,:var]))
    lss_fl     = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.bal.var[:lss])[!,:var]))
    phsIn_fl   = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.tech[:phs].var[:stExtIn])[!,:var]))
    phsOut_fl  = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.tech[:phs].var[:stExtOut])[!,:var]))
    liIn_fl    = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.tech[:lithiumBattery].var[:stExtIn])[!,:var]))
    liOut_fl   = sum(value.(filter(x -> x.scr == 1, dis_mod.parts.tech[:lithiumBattery].var[:stExtOut])[!,:var]))
    return (crt = crt_fl, thermal = thermal_fl, lss = lss_fl, phsIn = phsIn_fl, phsOut = phsOut_fl, liIn = liIn_fl, liOut = liOut_fl, excLoss = excLoss_fl, resDem = resDem_fl)
end

# track results of iteration
function trackIteration!(track_obj::trackItr, dis_mod::anyModel)

    res_tup = analyseDispatch(dis_mod)
    track_obj.aggRes = (
        crt     = track_obj.aggRes.crt     + res_tup.crt     / 1000,
        thermal = track_obj.aggRes.thermal + res_tup.thermal / 1000,
        lss     = track_obj.aggRes.lss     + res_tup.lss     / 1000,
        phsIn   = track_obj.aggRes.phsIn   + res_tup.phsIn   / 1000,
        phsOut  = track_obj.aggRes.phsOut  + res_tup.phsOut  / 1000,
        liIn    = track_obj.aggRes.liIn    + res_tup.liIn    / 1000,
        liOut   = track_obj.aggRes.liOut   + res_tup.liOut   / 1000,
        excLoss = track_obj.aggRes.excLoss  + res_tup.excLoss  / 1000,
        resDem  = track_obj.aggRes.resDem  + res_tup.resDem  / 1000,
    )
    scaFac_fl = 365 / (track_obj.d + daysPerNode_int - 1 + 365 * (track_obj.y - 1))
    push!(track_obj.overallRes, (
        day     = track_obj.d,
        year    = track_obj.y,
        crt     = track_obj.aggRes.crt     * scaFac_fl,
        thermal = track_obj.aggRes.thermal * scaFac_fl,
        lss     = track_obj.aggRes.lss     * scaFac_fl,
        phsIn   = track_obj.aggRes.phsIn   * scaFac_fl,
        phsOut  = track_obj.aggRes.phsOut  * scaFac_fl,
        liIn    = track_obj.aggRes.liIn    * scaFac_fl,
        liOut   = track_obj.aggRes.liOut   * scaFac_fl,
        resDem  = track_obj.aggRes.resDem  * scaFac_fl,
        excLoss = track_obj.aggRes.excLoss * scaFac_fl,
        case    = track_obj.name,
    ))

    stLvl_arr = DataFrame[]
    for tSym in keys(dis_mod.parts.tech)
        if !(:stLvl in keys(dis_mod.parts.tech[tSym].var))
            continue
        end
        var_df = filter(x -> x.scr == 1, dis_mod.parts.tech[tSym].var[:stLvl])
        var_df[!,:value] = map(x -> value(x), var_df[!,:var])
        push!(stLvl_arr, select(var_df, [:Ts_dis, :R_dis, :Te, :value]))
    end
    stLvl_df = vcat(stLvl_arr...)
    stLvl_df[!,:d]    .= track_obj.d
    stLvl_df[!,:y]    .= track_obj.y
    stLvl_df[!,:Ts_dis] .= stLvl_df[!,:Ts_dis] .- 4
    stLvl_df[!,:R_dis]  .= map(x -> dis_mod.sets[:R].nodes[x].val,  stLvl_df[!,:R_dis])
    stLvl_df[!,:Te]     .= map(x -> dis_mod.sets[:Te].nodes[x].val, stLvl_df[!,:Te])
    stLvl_df[!,:case]  .= track_obj.name
    append!(track_obj.stLvl, rename(select(stLvl_df, [:d,:y,:Ts_dis,:R_dis,:Te,:value,:case]), :d => :day, :y => :year, :Ts_dis => :hour, :R_dis => :region, :Te => :technology, :value => :level))

    updateCounter!(track_obj)


    return track_obj
end

function updateDisp(dis_mod::anyModel, lvl_df::DataFrame, l_int::Int, d_int::Int)
    updateStLvlStart!(dis_mod, lvl_df)
    updateCostVarStLvl!(dis_mod, l_int, d_int)
end

function updateCounter!(track_obj::trackItr)
    newDay_int = track_obj.d + daysPerNode_int
    if newDay_int > 365
        track_obj.d = newDay_int - 365
        track_obj.y = track_obj.y + 1
    else
        track_obj.d = newDay_int
    end
end
