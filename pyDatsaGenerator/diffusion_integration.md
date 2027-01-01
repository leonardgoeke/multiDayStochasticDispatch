# Testing the daily interface on rFrc

The Python package runs without the optimization or diffusion stack. The repository's
`code/synthData.jl` calls `JointEnergyGenerator.load` and consumes a single stream.
The daily reader stores ten members in the order member, lead, country, variable.
The Julia model uses the latest available issue and its own realized root node.
Forecast lead 1 is the day after issue. Keep real Gregorian labels including leap days
when indexing the daily arrays. Julia deals with the separate 365-day node calendar.
`resDay` takes demand in MW and installed capacities in GW, and returns GW.

From the repository root after the README's Python setup, run the reader test in
an isolated Julia project. The test uses only PythonCall and Julia standard libraries.
It extracts the original daily adapter functions directly from the adjacent checkout.
It checks both fitted models over 125 days, including leap day, the 90-day
chunk boundary, the two frozen fixtures and residual-load units. It never calls
the optimization or hourly model.

```sh
export JULIA_CONDAPKG_BACKEND=Null
export JULIA_PYTHONCALL_EXE="$PWD/pyDatsaGenerator/.venv/bin/python"
export JULIA_TEST_PROJECT="$(mktemp -d)"
julia --project="$JULIA_TEST_PROJECT" -e 'using Pkg; Pkg.add(PackageSpec(name="PythonCall", version="0.9.36"))'
julia --project="$JULIA_TEST_PROJECT" pyDatsaGenerator/tests/julia_bridge.jl
```

For Windows use the interpreter at `.venv/Scripts/python.exe` and the equivalent
environment variables before loading PythonCall. On systems with multiple Python
installations, set `JULIA_PYTHONCALL_LIB` to the shared library of that same
interpreter if automatic discovery selects another version. The original
`mainScript.jl` sets the Windows interpreter path unconditionally. A POSIX launcher
needs the POSIX path in that assignment. The test avoids the main script entirely.

The generator is an offline joint simulator. Future truth is part of how it samples
forecasts. Keep the verification buffer and future realized levels away from the
decision inputs. The reader check does not validate diffusion, rolling decisions,
information timing in the scenario tree or dispatch outcomes.
