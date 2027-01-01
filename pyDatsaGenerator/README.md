# Daily European energy scenarios · research handoff v1

Use M1b for restricted sensitivity work and W2 for a scarcity stress comparison. Both generate simulated daily pairs. Start in the extracted directory with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.generate
```

The example creates actuals.npz and forecasts.npz in the current directory and refuses to overwrite files. Load with numpy.load(path, allow_pickle=False). No historical data, credentials, network access after installation or GPU required.

```python
from generator import JointEnergyGenerator
generator = JointEnergyGenerator.load(model_dir="models/M1b")
actuals, forecasts = generator.generate(years=1, seed=42, forecast_horizon=34, issue_interval_days=2)
print(actuals["values"].shape, forecasts["values"].shape)
```

For W2 change the directory to models/W2. Use a distinct seed per independent realization. For bounded memory iterate over generator.stream(years=1, seed=42, chunk_days=90) as (actuals, forecasts) pairs. Consume one iterator continuously. Starting a new call resets state. generate collects all chunks into memory. Optional days overrides years. Keep the same start date, seed and model for replay. Run tests before changing dependency versions. Tests use 45 days starting 2032-02-25 with seed 171 and compare all actuals and the first two issues to frozen fixtures.

Read data_dictionary.md and diffusion_integration.md before any use with Julia. The Python example stops at daily arrays. See validation_summary.md, figures/ and limitations.md for the evidence and restrictions. SHA256SUMS lists the distributed files except itself. No redistribution license is asserted.

### Repository reader test

For a clean install, create the virtual environment **inside** `pyDatsaGenerator`.
See [the Julia bridge instructions](diffusion_integration.md) to run the upstream
daily reader against both models. The local Python example also works in the
standalone package. The Julia reader test needs the adjacent repository source.
Use a clean output directory for each example run.
