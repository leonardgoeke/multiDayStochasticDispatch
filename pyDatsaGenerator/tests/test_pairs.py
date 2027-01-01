import unittest
from pathlib import Path
import numpy as np
from generator import JointEnergyGenerator

class Pairs(unittest.TestCase):
    def test_pairs(self):
        for model in ['M1b','W2']:
            g=JointEnergyGenerator.load('models/'+model)
            kw=dict(seed=171,days=45,start_date='2032-02-25')
            a,f=g.generate(**kw,chunk_days=7)
            b,h=g.generate(**kw,chunk_days=1)
            for x,y in [(a,b),(f,h)]:
                for k in x: np.testing.assert_array_equal(x[k],y[k])
                v=x['values']
                self.assertTrue(np.isfinite(v).all() and (v>=0).all() and (v[...,1:]<=1).all())
            self.assertEqual(f['values'].shape,(23,10,34,3,3))
            self.assertEqual(a['realization_id'],f['realization_id'])
            np.testing.assert_array_equal(f['member'],np.arange(1,11))
            np.testing.assert_array_equal(a['country'],['DE','FR','CH'])
            np.testing.assert_array_equal(f['variable'],['demand_mw','onshore_wind_cf','solar_pv_cf'])
            np.testing.assert_array_equal(f['init_time'],a['date'][::2])
            np.testing.assert_array_equal(f['valid_time'],f['init_time'][:,None]+np.arange(1,35)*np.timedelta64(1,'D'))
            np.testing.assert_array_equal(f['verification'][:-1,2:],f['verification'][1:,:-2])
            longer,_=g.generate(**dict(kw,days=79))
            np.testing.assert_array_equal(longer['values'][np.arange(0,45,2)[:,None]+np.arange(1,35)],f['verification'])
            self.assertTrue(np.any(f['values'][1:,:,:32]!=f['values'][:-1,:,2:]))
            with np.load(Path(__file__).with_name(model+'.npz')) as ref:
                for key,v in [('actual',a['values']),('forecast',f['values'][:2]),('truth',f['verification'][:2])]:
                    np.testing.assert_allclose(v,ref[key],rtol=1e-9,atol=1e-10)
