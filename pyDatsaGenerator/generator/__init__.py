"""Daily synthetic pairs. Use stream for bounded memory."""
from pathlib import Path
import numpy as np
from ._core import JointEC46Generator

class JointEnergyGenerator:
    def __init__(self, core):
        self._core = core

    @classmethod
    def load(cls, model_dir="models/M1b"):
        path = Path(model_dir)
        if not path.is_absolute() and not path.exists():
            path = Path(__file__).resolve().parent.parent / path
        return cls(JointEC46Generator.load(path))

    def stream(self, years=1, seed=42, forecast_horizon=34,
               issue_interval_days=2, chunk_days=90, *, start_date="2030-01-01", days=None):
        if days is None and (not isinstance(years,int) or years < 1):
            raise ValueError("years must be a positive integer")
        for q in self._core.generate(years, seed, forecast_horizon, issue_interval_days,
                                     chunk_days, start_date=start_date, days=days):
            rid = f"{q['model']}-{seed}-{str(np.datetime64(start_date,'D'))}"
            meta = dict(realization_id=rid, country=q['country'], variable=q['variable'])
            yield (dict(**meta, date=q['time'], values=q['actual']),
                   dict(**meta, init_time=q['init_time'], valid_time=q['valid_time'],
                        lead_day=np.arange(1,forecast_horizon+1), member=q['member'],
                        values=q['forecast'], verification=q['forecast_actual']))

    def generate(self, *args, **kwargs):
        chunks = list(self.stream(*args, **kwargs))
        def merge(i, keys):
            result = chunks[0][i].copy()
            for key in keys:
                result[key] = np.concatenate([pair[i][key] for pair in chunks])
            return result
        return merge(0, ['date','values']), merge(1, ['init_time','valid_time','values','verification'])
