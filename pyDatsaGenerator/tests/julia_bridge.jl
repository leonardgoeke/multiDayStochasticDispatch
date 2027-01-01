# Exercise the repository's own daily reader without loading the optimization stack.
using Dates, PythonCall, Test
const daysPerNode_int = 2
const pkg = normpath(joinpath(@__DIR__, ".."))
const src = joinpath(pkg, "..", "code", "synthData.jl")
const reader = read(src, String)
start = findfirst("function runSynthGenerator(", reader)
stop = findfirst("function readReCapa(", reader)
@assert !isnothing(start) && !isnothing(stop) && first(start) < first(stop)
include_string(Main, reader[first(start):prevind(reader, first(stop))], src)
np = pyimport("numpy")
firstdate = Date(2032, 2, 25)
for name in ("M1b", "W2")
    @testset "Julia daily reader $name" begin
        ctr, act, frc = runSynthGenerator(125, firstdate; model=name, seed=171, pkgDir=pkg)
        @test realpath(pyconvert(String, pyimport("generator").__file__)) == realpath(joinpath(pkg, "generator", "__init__.py"))
        @test ctr == ["DE", "FR", "CH"]
        @test sort(collect(keys(act))) == collect(firstdate:Day(1):firstdate+Day(124))
        @test sort(collect(keys(frc))) == collect(firstdate:Day(2):firstdate+Day(124))
        @test haskey(act, Date(2032, 2, 29))
        @test all(x -> size(x) == (10,34,3,3) && all(isfinite,x) &&
                      minimum(x) >= 0 && maximum(x[:,:,:,2:3]) <= 1, values(frc))
        ref = np.load(joinpath(@__DIR__, name*".npz"), allow_pickle=false)
        a = pyconvert(Array{Float64,3}, ref["actual"])
        f = pyconvert(Array{Float64,5}, ref["forecast"])
        v = pyconvert(Array{Float64,4}, ref["truth"])
        ref.close()
        for (c,r) in enumerate(ctr), d in 1:45
            @test collect(act[firstdate+Day(d-1)][r]) ≈ a[d,c,:] rtol=1e-9
        end
        for i in 1:2
            issue = firstdate+Day(2i-2)
            @test frc[issue] ≈ f[i,:,:,:,:] rtol=1e-9
            for h in 1:34, (c,r) in enumerate(ctr)
                @test collect(act[issue+Day(h)][r]) ≈ v[i,h,c,:] rtol=1e-9
            end
        end
        @test resDay((40000.,.25,.5),"DE", Dict(("DE",:wind)=>40.,("DE",:pv)=>10.)) ≈ 25.
        # Compare every array across the production 90-day chunk boundary.
        g = pyimport("generator").JointEnergyGenerator.load(model_dir=joinpath(pkg,"models",name))
        other = g.generate(seed=171, start_date=string(firstdate), days=125, chunk_days=17)
        fore = pyconvert(Array{Float64,5}, other[1]["values"])
        actual = pyconvert(Array{Float64,3}, other[0]["values"])
        for (i,dt) in enumerate(sort(collect(keys(frc))))
            @test frc[dt] == fore[i,:,:,:,:]
        end
        for (i,dt) in enumerate(sort(collect(keys(act)))), (c,r) in enumerate(ctr)
            @test collect(act[dt][r]) == actual[i,c,:]
        end
    end
end
