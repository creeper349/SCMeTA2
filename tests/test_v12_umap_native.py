"""Native UMAP must be an isolated, exact opt-in on its supported platform."""
import unittest
from unittest.mock import patch

import numpy as np

from scMM.analysis import umap_native as native


class NativeUMAPTests(unittest.TestCase):
    def test_ineligible_parameters_rejected_before_loading_dll(self):
        x = np.ones((10, 3))
        with patch.object(native, "_kernel", side_effect=AssertionError("unexpected DLL load")):
            for params in (dict(n_components=3), dict(metric="cosine"), dict(random_state=None),
                           dict(random_state=False), dict(n_jobs=4), dict(densmap=True)):
                with self.subTest(params=params), self.assertRaises(native.NativeUMAPUnavailable):
                    native.run_native_umap(x, **params)

    def test_invalid_edge_is_rejected(self):
        arrays = (np.zeros((2, 2), np.float32), np.array([0, 1], np.int32),
                  np.array([2, 0], np.int32), *[np.ones(2) for _ in range(4)],
                  np.zeros((2, 3), np.int64))
        with self.assertRaises(native.NativeUMAPUnavailable):
            native._validate(arrays, 2)

    def require_kernel(self):
        try:
            return native._kernel()
        except native.NativeUMAPUnavailable as exc:
            self.skipTest(str(exc))

    def test_epoch_state_and_coordinates_match_reference(self):
        epoch_fn = native._Epoch(self.require_kernel())
        from umap import layouts as ly
        random = np.random.RandomState(193)
        vertices, edges = 247, 3401
        x = random.uniform(-5., 5., (vertices, 2)).astype(np.float32)
        x[:3] = 1.
        head = random.randint(0, vertices, edges).astype(np.int32)
        tail = random.randint(0, vertices, edges).astype(np.int32)
        period = random.uniform(1., 15., edges)
        period[:100] = 1.
        neg = period / 5.
        next_pos, next_neg = period.copy(), neg.copy()
        seed = np.array([27140, -138469, 13204], dtype=np.int64)
        state = ly._initialize_euclidean_compatibility(x, seed, False, {}, vertices, False)
        ref_x, ref_pos, ref_neg = x.copy(), next_pos.copy(), next_neg.copy()
        ref_state = ly._initialize_euclidean_compatibility(ref_x, seed, False, {}, vertices, False)
        for n in range(45):
            middle = (head, tail, vertices, period, .9921756196055869, 1.1122533842844498,
                      1., 2, True, 1. - n / 45., neg)
            end = (n, False, 0., 0., 0.)
            ly._run_euclidean_compatibility_epoch(ref_state, ref_x, ref_x, *middle, ref_neg, ref_pos, *end)
            epoch_fn(state, x, x, *middle, next_neg, next_pos, *end)
            for actual, expected in [(x, ref_x), (next_pos, ref_pos), (next_neg, ref_neg),
                                     (state["rng_state_per_sample"], ref_state["rng_state_per_sample"])]:
                np.testing.assert_array_equal(actual, expected)

    def test_no_global_rebinding_and_bitwise_reproduction(self):
        self.require_kernel()
        from umap import layouts as ly, umap_ as um
        names = [(um.UMAP, "_fit_embed_data"), (um, "simplicial_set_embedding"),
                 (um, "optimize_layout_euclidean"), (ly, "_run_euclidean_compatibility_epoch")]
        originals = [getattr(obj, name) for obj, name in names]
        raw = np.random.default_rng(321).normal(size=(176, 9))
        x = raw.copy()
        for seed, neighbors, dist in ((42, 15, .3), (1314520, 7, .15), (4, 24, .5)):
            params = dict(n_components=2, n_neighbors=neighbors, min_dist=dist, metric="euclidean", random_state=seed)
            with self.subTest(seed=seed):
                out = native.run_native_umap(x, **params)
                for (obj, name), ref in zip(names, originals):
                    self.assertIs(getattr(obj, name), ref)
                reference = um.UMAP(**params, n_jobs=1, compatibility_layout=True).fit_transform(x)
                self.assertEqual(out.shape, (len(x), 2))
                self.assertEqual(out.dtype, reference.dtype)
                self.assertTrue(out.tobytes() == reference.tobytes())
                np.testing.assert_array_equal(x, raw)


if __name__ == "__main__":
    unittest.main()

