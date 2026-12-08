import unittest
import numpy as np
from spectral_llm.data.spectrum_quality import mask_negligible_extremes
from spectral_llm.data.rendering import prepare_spectrum


class PixelQualityTest(unittest.TestCase):
    def test_negligible_weight_spike_and_gap(self):
        f = np.ones(7781); v = np.ones(7781) * 10
        f[7305] = -1172; v[7305] = 3e-10
        new, changes = mask_negligible_extremes(f, v)
        self.assertEqual([c['pixel'] for c in changes], [7305])
        arr = prepare_spectrum(f, new)
        self.assertTrue(np.isnan(arr['smooth'][7305]))
        self.assertLess(np.nanmax(np.abs(arr['smooth'])), 1)
        self.assertEqual(v[7305], 3e-10)  # raw input preserved

    def test_real_features_and_low_weight_alone_preserved(self):
        x = np.arange(7781); f = np.ones(7781)
        f += 100 * np.exp(-.5*((x - 2000)/3)**2)
        f -= 10 * np.exp(-.5*((x - 4000)/50)**2)
        v = np.ones(7781) * 10; v[6000] = 1e-10
        new, changes = mask_negligible_extremes(f, v)
        self.assertEqual(changes, [])
        np.testing.assert_array_equal(new, v)


if __name__ == '__main__':
    unittest.main()
