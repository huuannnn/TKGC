import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.spherical_figure import facet_coordinates, paired_coordinates, plot_alignment, plot_spherical_maps


class TestSphericalMaps(unittest.TestCase):
    def test_log_span_uses_unique_roles_and_complete_sources(self):
        from analysis.relation_geometry import _measure, plot_relation_geometry
        trace = dict(src=torch.tensor([2, 1, 2, 2, 1]), edge_type=torch.tensor([0, 0, 0, 1, 1]),
                     source_log=torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 2.], [0., 0.]]),
                     log_cut=torch.tensor([False, False, False, False, True]), u_pole=torch.eye(2))
        stats = _measure(trace)
        self.assertEqual((stats['messages'], stats['pairs'], stats['excluded']), (5, 4, 1))
        self.assertEqual(stats['multi'], 2)
        np.testing.assert_allclose(stats['span'], [np.degrees(1/np.sqrt(2))])
        empty = dict(radius=np.empty(0), span=np.empty(0))
        fig = plot_relation_geometry(dict(coverage=dict(full=False), layers=[empty, empty]))
        try:
            fig.canvas.draw()
            self.assertIn("Partial Test Evaluation", [t.get_text() for t in fig.texts])
            self.assertFalse(fig.axes[-1].lines)
        finally:
            plt.close(fig)

    def test_log_case_uses_global_ids_and_preserves_pair_geometry(self):
        from types import SimpleNamespace
        from analysis.relation_geometry import _paired_logs, _case, _coordinates, plot_relation_geometry
        graph = SimpleNamespace(edge_index=torch.tensor([[80, 80, 80, 5], [1, 2, 3, 1]]),
                                edge_attr=torch.tensor([0, 0, 1, 2]))
        trace = dict(src=torch.tensor([4, 4, 4, 0]), edge_type=graph.edge_attr, u_pole=torch.eye(3),
                     log_cut=torch.zeros(4, dtype=torch.bool))
        window = {}
        for i, z in enumerate(([1., 2., 0.], [-2., 0., 3.]), -2):
            trace['source_log'] = torch.tensor([z, z, [2., 1., 0.], [0., 0., 0.]])
            record = _paired_logs(graph, trace)
            self.assertEqual(record[2], 1)
            window[i] = {0: record, 1: record}
        case, count, total = _case(window, [11, 15], 19)
        self.assertEqual((case['entity'], case['roles'], count, total), (80, [0, 1], 1, 2))
        pair = case['logs'][0, :, 0]
        xy, angle = _coordinates(pair)
        self.assertGreater(angle, 90)
        np.testing.assert_allclose(xy @ xy.T, (pair @ pair.T) * (180/np.pi)**2 / 3)
        fig = plot_relation_geometry(dict(coverage=dict(full=True), case=case, dataset='toy',
                                          raw_num_rels=2, matched=count, population=total))
        try:
            fig.canvas.draw()
            self.assertEqual(len(fig.axes), 4)
            self.assertEqual(fig.get_facecolor(), (1., 1., 1., 1.))
            for ax in fig.axes:
                self.assertEqual(ax.get_aspect(), 1.)
                np.testing.assert_allclose(ax.get_xlim(), fig.axes[0].get_xlim())
                np.testing.assert_allclose(ax.get_ylim(), fig.axes[0].get_ylim())
        finally:
            plt.close(fig)
        self.assertEqual(_case({-1: window[-1]}, [11, 15], 19), (None, 0, 2))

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
