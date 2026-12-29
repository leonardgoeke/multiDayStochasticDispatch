# python environment of the synthetic generator (must be set before loading PythonCall)
global synthPkgDir_str = abspath("pyDatsaGenerator")
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"]   = synthPkgDir_str * "/.venv/Scripts/python.exe"

using AnyMOD, Gurobi, PythonCall
using DataFrames, CSV, Flux, Random, Plots, Statistics, Dates, LinearAlgebra
using Clustering, Distances, MultivariateStats, Serialization
import AnyMOD.getAncestors, AnyMOD.lookupTupleTree, AnyMOD.lookupString, AnyMOD.addLossesExc

include("code/objects.jl")
include("code/forecastData.jl")
include("code/diffusionModel.jl")
include("code/synthData.jl")
include("code/energyModel.jl")
include("code/rollingHorizon.jl")
include("code/scenarioTree.jl")

if isempty(ARGS)
    id_int = 1
else
    id_int = parse(Int,ARGS[1])
end

# ! settings
par_df = CSV.read("settings_mainScript.csv", DataFrame)

# planning
global plan_str = string(par_df[id_int,:planStr])
global eeShare = string(par_df[id_int,:eeShare])
global reRun = false
global grid = "ntc"

# dispatch
global run_str = string(par_df[id_int,:name])
global yRun = par_df[id_int,:yRun]

global dCnt = 2
global setups_dic = Dict(:stoch => ((60,8),(60,7),(60,6),(60,5),(60,4),(60,3),), :det => (8,7,6,5,4,3))

global lvlMax_int = max(maximum(setups_dic[:det]), maximum(s[2] for s in setups_dic[:stoch]))
global pfStDir_str = "intermediate/storage_pf_" * plan_str

# regions and node dimensions, node data is region-major in this region order
global reg_arr         = ["DE", "CH", "FR"]
global numReg_int      = length(reg_arr)
global daysPerNode_int = dCnt # number of calendar days spanned by one forecast/dispatch node
global dataDim_int     = daysPerNode_int * 24 # number of hours per node

# cap on distinct scenario-tree structures (bounds dispatch model count), cache is shared by the threaded forecast loop
global maxStochStruct_int   = 150
global stochStructCache_dic = Dict{Tuple{Int,Int}, Vector{Vector{Tuple{Int,Int}}}}()
global stochStructLock      = ReentrantLock()

# synthetic daily generator
global synthMod_str   = "M1b" # M1b for sensitivity runs, W2 for scarcity stress
global synthSeed_int  = 42
global detFrc_sym     = :dailyMean # deterministic forecast, :random draws one member, :dailyMean downscales the mean of the members' daily levels

# diffusion model for hourly profiles, trained once per planning result and saved in intermediate/diffusion
global difIter_int    = 17500 # training iterations
global difMargin_fl   = 0.1 # margin of normalization interval beyond historic extremes, relative to their range
global difSampling_fl = 0.025 # share of the 1000 diffusion steps used for sampling

mkpath("results")

# ! prepare dispatch
if reRun
    runPlanning()
end

# ! create realized and forecast data with the synthetic generator

# perfect foresight data and ensemble forecasts per node, latest forecast issued on or before the node's first day
global start_date = Date(2010, 1, 1)
global pfData_arr, nodeFrc_arr = readSynthData(start_date)
analyseSynthData(pfData_arr)

# build deterministic and stochastic forecasts for rolling horizon
frcNodes_int = length(pfData_arr) - lvlMax_int
nodeDate_arr = [shiftDate(start_date, (i - 1) * daysPerNode_int) for i in 1:frcNodes_int]

global detData_arr   = Vector{Dict{Int, nodeData}}(undef, frcNodes_int)
global stochData_dic = Dict(s => Vector{Dict{Int, nodeData}}(undef, frcNodes_int) for s in setups_dic[:stoch])
global stochTree_dic = Dict(s => Vector{Vector{Tuple}}(undef, frcNodes_int) for s in setups_dic[:stoch])

blasThreads_int = BLAS.get_num_threads()
Threads.nthreads() > 1 && BLAS.set_num_threads(1)

Threads.@threads for i in 1:frcNodes_int
    cumDay_int = (i - 1) * daysPerNode_int + 1
    d = mod1(cumDay_int, 365)
    y = (cumDay_int - 1) ÷ 365 + 1
    println("node $(i) of $(frcNodes_int) $((d,y)) on thread $(Threads.threadid())")

    # deterministic and all stochastic forecasts for this node from the ensemble forecasts, rooted at the realized node
    det_nd, stochRes_dic = compileEnsForecasts(pfData_arr[i], nodeDate_arr[i], nodeFrc_arr[i])
    detData_arr[i] = det_nd
    for s in setups_dic[:stoch]
        stochData_dic[s][i], stochTree_dic[s][i] = stochRes_dic[s]
    end
end

BLAS.set_num_threads(blasThreads_int)

# ! deterministic simulation on pre-generated forecast data
for l in setups_dic[:det]
    println("det $(l)")
    name_str  = "det_" * string(l) * "_" * run_str
    det_mod, ~ = createDispatch(string("modelData/dispatch_", l, "lvl_", dCnt, "d"), string("det_",l, "lvl"), l, name_str)
    track_det  = trackItr(name_str)

    nameId_det_arr = [("l$(k)s1", k) for k in 1:l]
    for i in eachindex(detData_arr)
        d = track_det.d
        setResidualDemand!(det_mod, detData_arr[i], nameId_det_arr)
        lvlDet_df = runDispatch!(det_mod, track_det)
        updateDisp(det_mod, lvlDet_df, l, d)
    end

    CSV.write("results/trackStLvl_$(track_det.name).csv", track_det.stLvl)
    CSV.write("results/overallRes_$(track_det.name).csv", track_det.overallRes)
end

# ! stochastic simulation on pre-generated forecast data, create folders for unique scenario setups
foreach(y -> rm("modelData/scenarios/" * y, recursive = true), filter(x -> occursin("stoch_" * run_str, x), readdir("modelData/scenarios")))

for (n, l) in setups_dic[:stoch]

    println("stoch ($(n), $(l))")

    name_str = "stoch_" * string(n) * "_" * string(l) * "_" * run_str
    track_stoch = trackItr(name_str)

    # loop over scenario setups to create model and assignment dic
    scrCases_arr = unique(stochTree_dic[(n,l)])
    stochMod_dic = Dict{Int,anyModel}()
    nameId_dic = Dict{Int,Vector{Tuple{String,Int}}}()
    varToScrDic_dic = Dict{Int,Dict{Symbol, Dict{VariableRef, Int64}}}()

    for s in 1:length(scrCases_arr)

        scr_str = string(n) * "node" * string(l) * "lvl_" * string(s)
        # create folder with file
        stoch_str = "stoch_" * run_str * "_" * scr_str
        mkdir("modelData/scenarios/" * stoch_str)
        nameId_dic[s] = writeScenarioSet(scrCases_arr[s], l, "modelData/scenarios/" * stoch_str)

        # create model and assignment dic
        stoch_mod, ass_dic = createDispatch(string("modelData/dispatch_", l, "lvl_", dCnt, "d"), stoch_str, l, stoch_str)
        
        stochMod_dic[s] = stoch_mod
        varToScrDic_dic[s] = ass_dic
    end

    for i in eachindex(stochData_dic[(n,l)])
        println("stoch ($(n), $(l)) node $(i)")
        d = track_stoch.d
        # run on current stochastic model
        s_int = findfirst(==(stochTree_dic[(n,l)][i]), scrCases_arr)
        scrEntr_dic = setResidualDemand!(stochMod_dic[s_int], stochData_dic[n,l][i], nameId_dic[s_int])
        updateScrProb!(stochMod_dic[s_int], stochData_dic[n,l][i], varToScrDic_dic[s_int], scrEntr_dic)
        lvlStoch_df = runDispatch!(stochMod_dic[s_int], track_stoch)
        # update next stochastic model for next iteration
        if i < length(stochData_dic[(n,l)])
            sNext_int = findfirst(==(stochTree_dic[(n,l)][i+1]), scrCases_arr)
            updateDisp(stochMod_dic[sNext_int], lvlStoch_df, l, d)            
        end
    end

    CSV.write("results/trackStLvl_$(track_stoch.name).csv", track_stoch.stLvl)
    CSV.write("results/overallRes_$(track_stoch.name).csv", track_stoch.overallRes)
end

# ! perfect foresight simulation on pre-generated forecast data
pfHorizon_int = min((yRun * 365) ÷ daysPerNode_int, length(pfData_arr) - lvlMax_int)
runPf(yRun, pfData_arr[1:pfHorizon_int], String(run_str))
