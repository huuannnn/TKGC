import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from spherical_figure import facet_coordinates, paired_coordinates, plot_alignment, plot_spherical_maps


class TestSphericalMaps(unittest.TestCase):
    def test_measured_coordinates_and_matching(self):
        pole = torch.tensor([[0., 2., 0., 0.]]).repeat(4, 1)
        ref = torch.tensor([[3., 2., 0., 0.]]).repeat(4, 1)
        before = torch.tensor([[1., 2., 3., -4.]]).repeat(4, 1)
        after = before.index_fill(1, torch.tensor([1]), 0)
        before = before.index_fill(0, torch.tensor([1]), 0)
        ref = ref.index_copy(0, torch.tensor([2]), pole[2:3])
        after = after * after.new_tensor([1., 1., 1., 1.e-10])[:, None]
        xyz = paired_coordinates(pole, ref, before, after, 1.e-6)
        np.testing.assert_allclose(xyz[0, 0], np.array([1, 2, 5])/np.sqrt(30))
        np.testing.assert_allclose(xyz[0, 1], np.array([1, 0, 5])/np.sqrt(26))
        self.assertTrue(np.isnan(xyz[1:]).all())

    def test_boundaries_empty_groups_and_partial_label(self):
        queries = np.array([[[0., 1., 0.], [-1., 0., 0.]],
                            [[1., 0., 0.], [0., -1., 0.]]])
        data = dict(queries=queries, messages=np.empty((0, 2, 3)), total_messages=1,
                    regimes=np.array(["new_tail", "unseen_pair"]), full_test=False)
        fig = plot_spherical_maps(data, theme="dark")
        try:
            fig.canvas.draw()
            self.assertIn("Partial Test Evaluation", [t.get_text() for t in fig.texts])
            maps = [ax for ax in fig.axes if not ax.axison]
            self.assertEqual([len(ax.collections) for ax in maps], [0, 0, 0, 0, 1, 1])
            for ax in maps[4:6]:
                self.assertEqual(len(ax.collections[0].get_offsets()), 2)
        finally:
            plt.close(fig)

    def test_prior_does_not_use_target_and_oracle_masks_padding(self):
        target, ref, _ = torch.eye(3)
        eta = torch.stack((ref, -ref, target)).unsqueeze(0)
        alpha = torch.tensor([[-1., -2., 0.]])
        valid = torch.tensor([[True, True, False]])
        for sign in (-1, 1):
            t = (sign * ref + target)[None]
            xyz = facet_coordinates(t, ref[None], target[None], eta, alpha, valid, 1.e-6)
            self.assertAlmostEqual(xyz[0, 1, 1], sign / np.sqrt(2))
            self.assertAlmostEqual(xyz[0, 2, 1], 1 / np.sqrt(2))
        eta = eta.index_fill(1, torch.tensor([0]), 0.)
        xyz = facet_coordinates(t, ref[None], target[None], eta, alpha, valid, 1.e-6)
        self.assertTrue(np.isnan(xyz).all())

    def test_shared_population_and_candidate_recall(self):
        data = dict(queries=np.ones((3, 2, 3))/np.sqrt(3),
                    oracle=np.array([[0., 1., 0.], [np.nan]*3, [0., 1., 0.]]),
                    regimes=np.array(["new_tail", "new_tail", "cross_relation"]),
                    facet_hit=np.array([True, False, True]), full_test=False)
        fig = plot_alignment(data)
        try:
            fig.canvas.draw()
            labels = [t.get_text() for t in fig.texts]
            self.assertIn("1 excluded", labels)
            self.assertIn("100.0%", labels)
            self.assertEqual(labels.count("N/A"), 8)
            self.assertEqual(sum(len(ax.collections) for ax in fig.axes if not ax.axison), 3)
        finally:
            plt.close(fig)
