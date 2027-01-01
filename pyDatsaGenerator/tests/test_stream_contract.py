"""Additional tests for the dispatch reader's use of a single continuous iterator."""
import unittest
import numpy as np
from generator import JointEnergyGenerator

class Contract(unittest.TestCase):
    def test_stream(self):
        for name in ("M1b","W2"):
            g=JointEnergyGenerator.load("models/"+name)
            args=dict(days=125,start_date="2032-02-25",seed=171,issue_interval_days=2)
            a,f=g.generate(**args,chunk_days=90)
            self.assertEqual(f["values"].shape,(63,10,34,3,3))
            assert_eq=np.testing.assert_array_equal
            assert_eq(f["lead_day"],np.arange(1,35))
            assert_eq(a["date"][4],np.datetime64("2032-02-29"))
            b,h=g.generate(**args,chunk_days=17,forecast_horizon=16)
            assert_eq(f["values"][:,:,:16],h["values"])
            assert_eq(f["verification"][:,:16],h["verification"])
            assert_eq(a["values"],b["values"])
            c,d=g.generate(**dict(args,seed=172))
            self.assertFalse(np.array_equal(a["values"],c["values"]))
            self.assertFalse(np.array_equal(f["values"],d["values"]))
            # Natural joins include dates past the requested end. Never expose this buffer to decisions.
            more,_=g.generate(**dict(args,days=159))
            idx=(f["valid_time"]-a["date"][0]).astype("timedelta64[D]").astype(int)
            assert_eq(f["verification"],more["values"][idx])
            for kw in ({"days":0},{"forecast_horizon":35},{"chunk_days":0},{"issue_interval_days":0}):
                with self.assertRaises(ValueError):
                    g.generate(**kw)
