from generator import JointEnergyGenerator
import numpy as np
from pathlib import Path

if __name__ == "__main__":
    model = JointEnergyGenerator.load("models/M1b")
    actuals, forecasts = model.generate(years=1, seed=42, forecast_horizon=34,
                                        issue_interval_days=2)
    for name, data in [('actuals', actuals), ('forecasts', forecasts)]:
        print(name, data['realization_id'], data['values'].shape)
        with Path(name+'.npz').open('xb') as f:
            np.savez_compressed(f, **data)
