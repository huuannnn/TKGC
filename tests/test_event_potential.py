"""Verify event-level potentials against the full unfactored 7d network."""
import unittest

import torch

from history_ops import marginalize_facet_events
from test_range_retrieval import notebook_model


class EventPotentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def test_all_channels_against_unfactored_events_and_gradients(self):
        with torch.random.fork_rng():
            torch.manual_seed(13)
            comp = self.ns["InductiveRepresentationComposer"](
                num_rels=2, dim=4, max_history_len=3
            ).double().train()
            query = torch.randn(2, 16, dtype=torch.double, requires_grad=True)
            ent = torch.randn(2, 4, dtype=torch.double, requires_grad=True)
            proto = torch.randn_like(ent, requires_grad=True)
            w = query.new_tensor([.6, .2, .4, 0., .8, .3, .2, .4, .1, .75, .25], requires_grad=True)
            lag_raw = torch.randn(3, 3, dtype=torch.double, requires_grad=True)
        # Both IDs overlap all channels. Peer has two source relations for ID 0.
        # The second query has no evidence. One Same edge has zero weight.
        group = dict(n_s=4, n_c=2, n_b=3, n_r=2, u_row=torch.tensor([0, 0]),
                     rd_inv=torch.tensor([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0]),
                     local_lags=torch.tensor([2, 1, 0, 2, 1, 0]))
        sources = torch.tensor([0, 1, 2, 1, 0])
        lag_prob = lag_raw.softmax(1)
        actual, context, active = comp._event_potential(query, ent, proto, group, w, sources, lag_prob)
        self.assertEqual(active.tolist(), [[True]*4, [False]*4])
        self.assertEqual(context[1].count_nonzero(), 0)
        expected, contexts = [], []
        for c, streams in enumerate(([0, 1, 2], [4, 5], [6, 7, 8], [9, 10])):
            terms, hiddens, destinations = [], [], []
            for i in streams:
                u = group["rd_inv"][i].item()
                for lag in ([group["local_lags"][i]] if c < 2 else range(3)):
                    weight = w[i] if c < 2 else w[i] * lag_prob[sources[i - 6], lag]
                    a = comp.lag_emb.weight[lag] + comp.scale_emb.weight[c]
                    x = torch.cat((query[0], ent[u], a, proto[u]))
                    terms.append(weight.log() + comp.kernel_potential(x)[c])
                    hiddens.append(comp.kernel_potential[:2](x))
                    destinations.append(u)
            logits = torch.stack(terms)
            expected.append(torch.stack([
                logits[torch.tensor(destinations) == u].logsumexp(0) for u in range(2)
            ]).log_softmax(0))
            contexts.append(logits.softmax(0) @ torch.stack(hiddens))
        ref_p, ref_ctx = torch.stack(expected, 1), torch.stack(contexts)
        torch.testing.assert_close(actual, ref_p)
        torch.testing.assert_close(context[0], ref_ctx)
        params = (w, query, ent, proto, lag_raw, comp.lag_emb.weight, comp.scale_emb.weight,
                  *comp.kernel_potential.parameters())
        ga = torch.autograd.grad(actual[0].sum() + context.square().sum(), params, retain_graph=True)
        gb = torch.autograd.grad(ref_p[0].sum() + ref_ctx.square().sum(), params)
        for a, b in zip(ga, gb):
            self.assertTrue(a.isfinite().all())
            torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)

    def test_different_event_sequences_with_identical_mean(self):
        comp = self.ns["InductiveRepresentationComposer"](num_rels=2, dim=2, max_history_len=3)
        with torch.no_grad():
            for p in comp.parameters():
                p.zero_()
            comp.lag_emb.weight[:, 0] = torch.tensor([-1., 0., 1.])
            comp.kernel_potential[0].weight[0, 10] = 1.
            comp.kernel_potential[-1].weight[0, 0] = 1.
            group = dict(n_s=3, n_c=0, n_b=0, n_r=0, u_row=torch.tensor([0, 0]),
                         rd_inv=torch.tensor([0, 0, 1]), local_lags=torch.tensor([0, 2, 1]))
            args = (torch.zeros(1, 8), torch.zeros(2, 2), torch.zeros(2, 2), group,
                    torch.tensor([.5, .5, 1.]), torch.empty(0, dtype=torch.long), None)
            scores, ctx, mask = comp._event_potential(*args)
            self.assertGreater(scores[0, 0], scores[1, 0])
            self.assertTrue(torch.isneginf(scores[:, 1:]).all())
            self.assertEqual(mask.tolist(), [[True, False, False, False]])
            group["local_lags"] = torch.tensor([2, 0, 1])
            for x, y in zip((scores, ctx, mask), comp._event_potential(*args)):
                torch.testing.assert_close(x, y)

    def test_extreme_logits_and_empty_channels(self):
        ids = torch.tensor([0, 0, 1, 2])
        rows = torch.tensor([0, 0, 0, 1])
        logits = torch.tensor([1e6, 1e6, 1e6, -1e6], requires_grad=True)
        h = torch.eye(4)
        p, ctx, active = marginalize_facet_events(logits, h, ids, rows, 2)
        self.assertEqual(active.tolist(), [True, False])
        torch.testing.assert_close(p[:2].exp(), torch.tensor([2/3, 1/3]))
        self.assertTrue(p[2].isfinite())
        self.assertTrue(p[3].isneginf())
        torch.testing.assert_close(ctx[0], torch.tensor([1/3, 1/3, 1/3, 0.]))
        self.assertEqual(ctx[1].count_nonzero(), 0)
        (p[2] + ctx.sum()).backward()
        self.assertTrue(logits.grad.isfinite().all())
