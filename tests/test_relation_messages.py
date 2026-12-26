"""Numerical contracts for the semantic and temporal query channels and prediction-only decoder."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from datasets import history_ops
from training.losses import PredictionNLL
from profiling.notebook import notebook_model


def snapshot(rows):
    edges = torch.tensor(rows, dtype=torch.long).reshape(-1, 3)
    return SimpleNamespace(edge_index=edges[:, [0, 2]].T, edge_attr=edges[:, 1])


class EmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(29)
        self.comp = self.ns["InductiveRepresentationComposer"](4, 8).double().eval()
        self.ent = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        self.rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        self.snap = snapshot([(0, 0, 1), (0, 0, 1), (2, 0, 1), (2, 0, 3), (1, 2, 5)])
        self.pairs = torch.tensor([[0, 0], [0, 2], [0, 3], [6, 0], [7, 0], [7, 3]])
        self.kernel = self.ent.new_ones(4, 1)

    def contexts(self, graphs=None, kernel=None):
        events = history_ops.collect_window_events(graphs or [self.snap], self.ent.device)
        return self.comp._contexts(self.ent, self.rel, self.kernel if kernel is None else kernel,
                                   events, self.pairs)

    def test_cache_tracks_mutated_edges(self):
        old = self.contexts()[0]["same"]
        self.snap.edge_index[1, 0] = 8
        self.assertFalse(torch.allclose(old, self.contexts()[0]["same"]))
        self.snap.edge_index[1, 0] = 1
        torch.testing.assert_close(old, self.contexts()[0]["same"])
        with torch.inference_mode():
            torch.testing.assert_close(old, self.contexts()[0]["same"])

    def test_pair_activity_once_per_slot_and_semantics_once_per_triple(self):
        m = self.comp
        later = snapshot([(0, 0, 1), (0, 0, 4)])
        k = self.ent.new_tensor([[.3, .7]]).expand(4, 2)
        c, activity = self.contexts([self.snap, later], k)
        expected = .3 * m.lag_emb.weight[1] + .7 * m.lag_emb.weight[0]
        torch.testing.assert_close(activity[0], expected)
        self.assertFalse(activity[1:].any())
        dst = self.ent[[1, 4]]
        timing = torch.stack((expected, .7 * m.lag_emb.weight[0]))
        mass = self.ent.new_tensor([[1.0], [0.7]])
        # (0, 0, 1): active at [0, 1], onset at slot 0, surv=[1, 1]; (2, 0, 1) active at [0], onset at slot 0 -> switch[0]=onset_lag[1], load[0]=slot_lag[1]
        # (0, 0, 4): active at [1], onset at slot 1, surv=[0, 1]; no other subject shares (0, 4) -> switch[1]=0, load[1]=0
        traj = torch.stack((
            m.slot_lag_emb.weight[1] + m.slot_lag_emb.weight[0] + m.onset_lag_emb.weight[1],
            m.slot_lag_emb.weight[0] + m.onset_lag_emb.weight[0],
        ))
        surv = torch.stack((
            m.surv_lag_emb.weight[1] + m.surv_lag_emb.weight[0],
            m.surv_lag_emb.weight[0],
        ))
        switch = torch.stack((m.onset_lag_emb.weight[1], torch.zeros_like(m.onset_lag_emb.weight[0])))
        load = torch.stack((m.slot_lag_emb.weight[1], torch.zeros_like(m.slot_lag_emb.weight[0])))
        ro_persist = torch.stack((-m.drop_lag_emb.weight[0], torch.zeros_like(m.drop_lag_emb.weight[0])))
        x = F.gelu(
            m.event_object(dst) + m.event_relation(self.rel[0]) + m.event_time(timing)
            + m.event_traj(traj) + m.event_switch(switch) + m.event_surv(surv)
            + m.event_load(load) + m.event_ro_persist(ro_persist)
        )
        pair_vec_0 = m.triple_sub_proj(self.ent[0]) * torch.tanh(m.triple_rel_proj(self.rel[0]))
        struct_c = (pair_vec_0 * m.triple_obj_proj(dst)).sum(dim=-1, keepdim=True) / (8.0 ** 0.5)
        amp = torch.sigmoid(
            m.same_amp_content(x) + m.same_amp_time(timing) + m.same_amp_traj(traj)
            + m.same_amp_surv(surv) + m.same_amp_switch(switch) + m.same_amp_load(load)
            + m.same_amp_ro_persist(ro_persist) + struct_c
        )
        # Isotropic scalar binding preserves 0-degree spherical alignment with each candidate dst!
        self.assertEqual(amp.shape, (2, 1))
        rec_logits = (
            m.same_content_recency(x) + m.same_recency(timing) + m.same_traj_recency(traj)
            + m.same_switch_recency(switch) + m.same_surv_recency(surv) + m.same_load_recency(load)
            + m.same_ro_persist_recency(ro_persist) + struct_c + mass.log()
        )
        recency = F.softmax(rec_logits, dim=0)
        torch.testing.assert_close(c["same"][0], (dst * amp * recency).sum(0))
        self.assertFalse(c["same"][1:].any())
        self.assertFalse(c["same_modes"][1:].any())
        self.assertFalse(c["cross"][0].any())
        self.assertFalse(c["cross_aligned"][0].any())

    def test_out_of_phase_cross_and_same_separate_time_from_content(self):
        m = self.comp
        past = snapshot([(0, 2, 4)])
        now = snapshot([(1, 0, 3)])
        k = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        c, activity = self.contexts([past, now], k)
        t_lag = m.lag_emb.weight[1]
        # (0, 2, 4) appears at slot 0 and drops at slot 1: present=[1, 0], onset=[1, 0], drop=[0, 1], surv=[0, 0]
        traj = m.slot_lag_emb.weight[1] + m.onset_lag_emb.weight[1] - m.drop_lag_emb.weight[0]
        x = F.gelu(
            m.event_object(self.ent[4]) + m.event_relation(self.rel[2])
            + m.event_time(t_lag) + m.event_traj(traj)
        )
        msg = m.relation_message(m.relation_sender(self.rel[2])
                                 * m.relation_receiver(self.rel[0]).sigmoid())
        torch.testing.assert_close(c["cross"][0], msg * x)
        gate_cross = torch.sigmoid(m.content(x) + m.same_time(t_lag))
        align_msg = torch.tanh(m.cross_align_msg(m.cross_align_sender(self.rel[2])
                                                 * m.cross_align_receiver(self.rel[0]).sigmoid()))
        torch.testing.assert_close(c["cross_aligned"][0], align_msg * (self.ent[4] * gate_cross))
        pair_vec_1 = m.triple_sub_proj(self.ent[1]) * torch.tanh(m.triple_rel_proj(self.rel[0]))
        # Wait: in `past`, (0, 2, 4) had subject 0, relation 2, object 4; in `now`, (1, 0, 3) had subject 1, relation 0, object 3!
        # `self.pairs[1]` is `[0, 2]`, so `c["same"][1]` is for subject 0, relation 2, object 4!
        pair_vec_02 = m.triple_sub_proj(self.ent[0]) * torch.tanh(m.triple_rel_proj(self.rel[2]))
        struct_024 = ((pair_vec_02 * m.triple_obj_proj(self.ent[4])).sum() / (8.0 ** 0.5)).unsqueeze(0)
        amp = torch.sigmoid(m.same_amp_content(x) + m.same_amp_time(t_lag) + m.same_amp_traj(traj) + struct_024)
        # Competitive group softmax equals 1.0 on a unique historical target in (0, 2)!
        torch.testing.assert_close(c["same"][1], self.ent[4] * amp)
        # With a single historical target in (0, 2), exact unblurred pole 0 captures 0-degree isotropic ent[4] * (0.5 + 0.5 * amp) and excess poles h >= 1 are exactly zero!
        torch.testing.assert_close(c["same_modes"][1, 0], self.ent[4] * (0.5 + 0.5 * amp))
        torch.testing.assert_close(
            c["same_modes"][1, 1:], torch.zeros_like(c["same_modes"][1, 1:]), atol=0, rtol=0
        )
        torch.testing.assert_close(activity[1], t_lag)
        self.assertFalse(
            activity[0].any() or c["same"][0].any() or c["same_modes"][0].any()
            or c["cross"][1].any() or c["cross_aligned"][1].any() or c["peer"].any()
        )

    def test_timing_tracks_slots_not_multiplicity_or_object_identity(self):
        single = snapshot([(0, 0, 1)])
        twice = snapshot([(0, 0, 1), (0, 0, 1)])
        k = self.kernel.expand(-1, 2) / 2
        previous = self.contexts([single, snapshot([])], k)
        current = self.contexts([snapshot([]), single], k)
        repeated = self.contexts([single, single], k)
        duplicate = self.contexts([twice, snapshot([])], k)
        torch.testing.assert_close(previous, duplicate)
        for other in (current, repeated):
            self.assertFalse(torch.allclose(previous[0]["same"], other[0]["same"]))
            self.assertFalse(torch.allclose(previous[0]["cross"], other[0]["cross"]))
            self.assertFalse(torch.allclose(previous[0]["cross_aligned"], other[0]["cross_aligned"]))
            self.assertFalse(torch.allclose(previous[1], other[1]))
        other_objects = self.contexts([snapshot([(0, 0, 3), (0, 0, 4)]), snapshot([])], k)
        torch.testing.assert_close(previous[1], other_objects[1])
        self.assertFalse(torch.allclose(previous[0]["same"], other_objects[0]["same"]))

    def test_zero_temporal_projection_recovers_original_same(self):
        m = self.comp
        with torch.no_grad():
            m.event_time.weight.zero_()
            m.event_traj.weight.zero_()
            m.event_switch.weight.zero_()
            m.event_surv.weight.zero_()
            m.event_load.weight.zero_()
            m.event_ro_persist.weight.zero_()
            m.same_content_recency.weight.zero_()
            m.same_recency.weight.zero_()
            m.same_traj_recency.weight.zero_()
            m.same_switch_recency.weight.zero_()
            m.same_surv_recency.weight.zero_()
            m.same_load_recency.weight.zero_()
            m.same_ro_persist_recency.weight.zero_()
            m.same_amp_time.weight.zero_()
            m.same_amp_traj.weight.zero_()
            m.same_amp_surv.weight.zero_()
            m.same_amp_switch.weight.zero_()
            m.same_amp_load.weight.zero_()
            m.same_amp_ro_persist.weight.zero_()
            m.triple_obj_proj.weight.zero_()
        graphs = [self.snap, snapshot([(0, 0, 1), (0, 0, 4)])]
        dst = self.ent[[1, 4]]
        content = F.gelu(m.event_object(dst) + m.event_relation(self.rel[0]))
        # Under uniform kernel 0.5 per slot and zero temporal projections, competitive group softmax with log_mass
        # recovers exact normalized RATK kernel mass `masses / sum(masses)` (`[2/3, 1/3]`), invariant to slot order!
        k = self.ent.new_tensor([[.5, .5]]).expand(4, 2)
        masses = self.ent.new_tensor([[1.0], [0.5]])
        norm_masses = masses / masses.sum()
        original = (dst * m.same_amp_content(content).sigmoid() * norm_masses).sum(0)
        for order in (graphs, graphs[::-1]):
            contexts, _ = self.contexts(order, k)
            torch.testing.assert_close(contexts["same"][0], original)

    def test_same_binds_objects_to_slots_without_changing_pair_activity(self):
        m = self.comp
        graphs = [self.snap, snapshot([(0, 0, 4)])]
        k = self.ent.new_full((4, 2), .5, requires_grad=True)
        c, activity = self.contexts(graphs, k)
        swapped, other_activity = self.contexts(list(reversed(graphs)), k)
        torch.testing.assert_close(activity, other_activity)
        for name in ("same", "same_modes", "cross", "cross_aligned", "peer", "peer_aligned", "range_aligned"):
            self.assertFalse(torch.allclose(c[name], swapped[name]))
        params = (
            k, m.lag_emb.weight, m.slot_lag_emb.weight, m.onset_lag_emb.weight, m.drop_lag_emb.weight,
            m.surv_lag_emb.weight, m.event_time.weight, m.event_traj.weight, m.event_switch.weight,
            m.event_surv.weight, m.event_load.weight,
            m.same_recency.weight, m.same_traj_recency.weight, m.same_switch_recency.weight,
            m.same_surv_recency.weight, m.same_load_recency.weight,
            m.same_amp_content.weight, m.same_amp_content.bias, m.same_amp_time.weight,
            m.same_amp_traj.weight, m.same_amp_surv.weight,
        )
        for grad in torch.autograd.grad(c["same"][0].square().sum(), params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
        cross_params = (m.content.weight, m.content.bias, m.same_time.weight, m.same_time.bias)
        for grad in torch.autograd.grad(c["cross_aligned"][1].square().sum(), cross_params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_temporal_channel_uses_motion_for_unseen_and_exact_pair_activity(self):
        m = self.comp
        pairs = torch.tensor([[0,0], [2,0], [7,0], [7,3]])
        graphs = [snapshot([(0,0,1)]), snapshot([(2,0,1)])]
        kernel = self.ent.new_tensor([[.3, .7]]).repeat(4,1).requires_grad_()
        delta = torch.zeros_like(self.rel)
        delta[0] = torch.randn_like(delta[0])
        delta.requires_grad_()
        args = self.ent, self.rel, kernel.log(), graphs, pairs
        _, _, hist, time = m(*args, relation_delta=delta)
        pair = m.query_subject(self.ent[pairs[:,0]]) * m.query_relation(self.rel[pairs[:,1]]).tanh()
        local = torch.zeros_like(time)
        local[0] = .3 * m.lag_emb.weight[1]
        local[1] = .7 * m.lag_emb.weight[0]
        expected = m.motion_gate(pair).sigmoid()*delta[pairs[:,1]] + m.activity_gate(pair).sigmoid()*local
        torch.testing.assert_close(time, expected)
        self.assertTrue(time[2].norm()>0)
        self.assertFalse(time[3].any() or hist[2:].any())
        _, _, _, conditioned_time = m(*args, relation_delta=delta, object_step=torch.randn_like(time))
        torch.testing.assert_close(time, conditioned_time)
        grads = torch.autograd.grad(time.square().sum(), (delta, kernel, m.lag_emb.weight,
                                    *m.motion_gate.parameters(), *m.activity_gate.parameters()))
        for grad in grads:
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_peer_matches_explicit_paths_and_gradients(self):
        # Each tuple is a unique (s, j, a) with distinct RATK lag mass. Include another relation sharing an anchor.
        triples = [(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 0, 3), (2, 0, 1),
                   (2, 0, 3), (2, 0, 4), (2, 1, 1), (3, 1, 4)]
        x = torch.randn(len(triples), 8, dtype=torch.double, requires_grad=True)
        mass = torch.linspace(0.2, 1.0, len(triples), dtype=torch.double).unsqueeze(1).requires_grad_()
        pairs, sr = torch.unique(torch.tensor(triples)[:, :2], dim=0, return_inverse=True)
        ro, inv = torch.unique(torch.tensor(triples)[:, 1:], dim=0, return_inverse=True)
        result = self.comp._peer_history(x, mass, sr, inv, len(pairs), len(ro))
        ref = []
        for s, j in pairs.tolist():
            total = torch.zeros_like(x[0])
            for i, (u, r, a) in enumerate(triples):
                if (u, r) != (s, j):
                    continue
                peer_indices = [k for k, (p, t, b) in enumerate(triples) if p != s and (t, b) == (j, a)]
                if not peer_indices:
                    continue
                anchor_mass = sum(mass[k] for k in peer_indices)
                anchor_acc = torch.zeros_like(x[0])
                for k in peer_indices:
                    p = triples[k][0]
                    target_indices = [l for l, (q, h, c) in enumerate(triples) if (q, h) == (p, j) and c != a]
                    if not target_indices:
                        continue
                    target_mass = sum(mass[l] for l in target_indices)
                    mean_targets = sum((mass[l] * x[l] for l in target_indices), torch.zeros_like(x[0])) / target_mass
                    anchor_acc = anchor_acc + (mass[k] * self.comp.peer_sender(x[k]).sigmoid()) * mean_targets
                total = total + (mass[i] * self.comp.peer_receiver(x[i]).sigmoid()) * (anchor_acc / anchor_mass)
            ref.append(total)
        expected = torch.stack(ref)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.square().sum(), (x, mass)),
                                   torch.autograd.grad(expected.square().sum(), (x, mass)))

    def test_cold_subjects_and_absent_history(self):
        self.snap.seen_entities_through = torch.zeros(10, dtype=torch.bool)
        qs, qr, history, time = self.comp(self.ent, self.rel, self.kernel.log(), [self.snap],
                                          self.pairs, relation_delta=torch.zeros_like(self.rel))
        self.assertFalse(time[3:].any())
        base = self.ent[self.pairs[:, 0]]
        torch.testing.assert_close(qr, self.rel[self.pairs[:, 1]], atol=0, rtol=0)
        torch.testing.assert_close(qs, base, atol=0, rtol=0)
        self.assertFalse(history[3:].any())
        self.assertTrue(history[:3].norm(dim=1).gt(0).all())
        _, _, empty, timing = self.comp(self.ent, self.rel, self.kernel[:, :0], [], self.pairs,
                                         relation_delta=torch.zeros_like(self.rel))
        self.assertFalse(timing.any())
        self.assertFalse(empty.any())

    def test_fusion_uses_directed_memberships_and_base_poles(self):
        fusion = self.ns["EntityRelationFusion"](8, True, False, True).double()
        first = snapshot([(0, 0, 1), (1, 2, 0), (0, 0, 1), (0, 1, 2)])
        last = snapshot([(0, 0, 3)])
        delta = self.ns["tangent_project"](self.rel, torch.randn_like(self.rel)).requires_grad_()
        kernel = torch.randn(4, 2, dtype=torch.double).log_softmax(1).requires_grad_()
        actual = fusion(self.ent, self.rel, delta, kernel, [first, last])
        step = torch.zeros_like(self.ent)
        for i, j, t in [(0, 0, 0), (1, 2, 0), (0, 1, 0), (2, 3, 0), (0, 0, 1), (3, 2, 1)]:
            x, pole, v = self.ent[i], self.rel[j], delta[j]
            moved = v - (v @ x) * (pole + x) / (8 + pole @ x)
            gate = (fusion.entity_gate(x) * fusion.motion_gate(moved)).sigmoid()
            step[i] += kernel[j, t].exp() * gate * moved
        torch.testing.assert_close(actual, self.ns["spherical_retract"](self.ent, step))
        torch.testing.assert_close(actual.norm(dim=1), self.ent.norm(dim=1))
        torch.testing.assert_close(actual[4:], self.ent[4:], rtol=0, atol=0)
        for grad in torch.autograd.grad(actual.sum(), (kernel, delta, *fusion.parameters())):
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        for graphs in ([], [snapshot([])], [first, last]):
            result = fusion(self.ent, self.rel, torch.zeros_like(delta), kernel[:, :len(graphs)], graphs)
            torch.testing.assert_close(result, self.ent, rtol=0, atol=0)

    def test_global_only_entity_receives_ratk_motion_through_candidate_table(self):
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        past = snapshot([(6, 0, 4), (4, 2, 6)])
        recent = snapshot([(0, 0, 1), (1, 2, 0)])
        q = torch.tensor([[0, 0, 6, 3]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            model([recent], q, [2], 3, [past, recent], [1, 2], _capture_qualitative=True)
        aux = model.last_auxiliary
        table = decode.call_args.args[3]
        before = aux["_qual_evolved_ent_state"]
        self.assertFalse(torch.allclose(before[6], table[6]))
        torch.testing.assert_close(before[7], table[7], atol=0, rtol=0)
        # Isolate the candidate path from the query's dynamic relation and history.
        grads = torch.autograd.grad(table[6].sum(), (aux["relation_delta"], aux["evidence_log_kernel"],
                                                     model.ratk.temporal_proj[0].weight))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_all_three_contexts_receive_prediction_gradients(self):
        ent, rel = self.ent.requires_grad_(), self.rel.requires_grad_()
        kernel = self.ent.new_tensor([[.3, .7]]).expand(4, 2).log().requires_grad_()
        # Include cross-relation peer bridge (0, 2, 4) <- (2, 2, 4) -> (2, 0, 3) and persistent edge (0, 0, 1) so all channels and persistence lags are active!
        early = snapshot([(0, 0, 1), (0, 2, 4), (2, 2, 4), (2, 0, 1)])
        late = snapshot([(0, 0, 1), (0, 0, 3), (2, 0, 3), (1, 2, 5)])
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        dyn, aux = ratk(rel, [early, late], entity_state=ent)
        step = ratk.read_object_memory(aux["object_memory"], self.pairs, rel, dyn, True)
        (
            h, r, history, temporal,
            same, same_modes, cross, peer_aligned, peer_ent_aligned,
            range_aligned, activity, role_signatures, same_log_priors,
            rel_persist, peer_ent_modes, peer_ent_mass, range_ent_burst,
        ) = self.comp(
            ent, dyn, kernel, [early, late], self.pairs,
            relation_delta=aux["relation_delta"], object_step=step, return_aligned=True,
        )
        sub_role_sig = role_signatures[self.pairs[:, 0]]
        decoder = self.ns["SphericalQueryDecoder"](8).double().eval()
        loss = -decoder(
            h, r, history, ent, temporal=temporal, same=same, same_modes=same_modes,
            same_log_priors=same_log_priors,
            cross=cross,
            cross_modes=self.comp.last_cross_modes, cross_log_priors=self.comp.last_cross_log_priors,
            peer=peer_aligned, peer_ent=peer_ent_aligned,
            peer_ent_modes=peer_ent_modes, peer_ent_mass=peer_ent_mass,
            range_aligned=range_aligned, range_ent_burst=range_ent_burst,
            range_log_prior=self.comp.last_range_log_prior,
            activity=activity, rel_persist=rel_persist,
            role_signatures=role_signatures, sub_role_sig=sub_role_sig,
        )[:, 4].mean()
        gradients = torch.autograd.grad(loss, (ent, rel, kernel, *self.comp.parameters(), *decoder.parameters()))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_peer_aligned_and_range_aligned_exclude_query_subject_and_preserve_direction(self):
        m = self.comp
        # Subject 0 shares anchor (rel 1, obj 5) with peers 2 and 3; peer 2 has target 7 and peer 3 has target 8 on rel 0.
        # First verify single-peer exact 0-degree alignment in Role-Signature space Phi and exact leave-subject-out exclusion:
        snap_hist = snapshot([(0, 1, 5), (2, 1, 5), (2, 0, 7), (0, 0, 1)])
        k = self.ent.new_ones(4, 1)
        events = history_ops.collect_window_events([snap_hist], self.ent.device)
        c, _ = m._contexts(self.ent, self.rel, k, events, torch.tensor([[0, 0], [2, 0]]))
        phi = c["role_signatures"]
        # Every entity role signature lives on S_d (`||Phi_v||_2 = sqrt(d)`), and cold entities match `_base_role_signatures`!
        torch.testing.assert_close(phi.norm(dim=1), self.ent.norm(dim=1))
        base_phi = m._base_role_signatures(self.ent, True)
        torch.testing.assert_close(phi[9], base_phi[9], atol=0, rtol=0)
        # For query (0, 0): peer 2 is the unique peer on (1, 5) and has unique target 7 on rel 0 -> 0-deg cosine with Phi[7]!
        cos_peer = F.cosine_similarity(c["peer_aligned"][0].unsqueeze(0), phi[7].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_peer, 1.0, places=12)
        # Leave-subject-out range_aligned for (0, 0) excludes (0, 0, 1) and sees only (2, 0, 7) -> 0-deg cosine with Phi[7]!
        cos_range_0 = F.cosine_similarity(c["range_aligned"][0].unsqueeze(0), phi[7].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_range_0, 1.0, places=12)
        # Leave-subject-out range_aligned for (2, 0) excludes (2, 0, 7) and sees only (0, 0, 1) -> 0-deg cosine with Phi[1]!
        cos_range_2 = F.cosine_similarity(c["range_aligned"][1].unsqueeze(0), phi[1].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_range_2, 1.0, places=12)

        # Second, verify factorized dual-space spherical kernel peer regression matches explicit `<psi(s), psi(p)>` Nadaraya-Watson formula!
        snap_multi = snapshot([(0, 1, 5), (2, 1, 5), (3, 1, 5), (2, 0, 7), (3, 0, 8), (0, 0, 1)])
        ev_multi = history_ops.collect_window_events([snap_multi], self.ent.device)
        cm, _ = m._contexts(self.ent, self.rel, k, ev_multi, torch.tensor([[0, 0]]))
        phi_m = cm["role_signatures"]
        psi_raw = F.elu(m.peer_kernel_sig(phi_m) + m.peer_kernel_ent(self.ent)) + 1.0
        psi_sharp = psi_raw.square()
        psi = psi_sharp / psi_sharp.norm(dim=-1, keepdim=True)
        # Explicit kernel weights between query subject 0 and peers p in {2, 3} on shared anchor (1, 5) with degree 3 -> idf = 1/sqrt(3):
        lags = m.lag_emb.weight[:1]
        slot_l = m.slot_lag_emb.weight[:1]
        on_l = m.onset_lag_emb.weight[:1]
        sv_l = m.surv_lag_emb.weight[:1]
        traj_1 = slot_l[0] + on_l[0]
        def triple_c(u_id, j_id, o_id, shared_partners):
            sw = on_l[0] if shared_partners else torch.zeros_like(on_l[0])
            ld = slot_l[0] if shared_partners else torch.zeros_like(slot_l[0])
            return F.gelu(
                m.event_object(self.ent[o_id]) + m.event_relation(self.rel[j_id]) + m.event_time(lags[0])
                + m.event_traj(traj_1) + m.event_switch(sw) + m.event_surv(sv_l[0]) + m.event_load(ld)
            )
        c_015 = triple_c(0, 1, 5, True)
        c_215 = triple_c(2, 1, 5, True)
        c_315 = triple_c(3, 1, 5, True)
        w_015 = (0.5 + torch.sigmoid(m.peer_align_anchor(c_015))) / 3.0
        w_215 = (0.5 + torch.sigmoid(m.peer_align_anchor(c_215))) / 3.0
        w_315 = (0.5 + torch.sigmoid(m.peer_align_anchor(c_315))) / 3.0
        k_02 = (psi[0] * psi[2]).sum()
        k_03 = (psi[0] * psi[3]).sum()
        compat_01 = torch.sigmoid(m.peer_align_msg(m.peer_align_receiver(self.rel[0]).sigmoid() * m.peer_align_sender(self.rel[1])))
        # Notice `compat_01 * w_015` cancels out cleanly between numerator and denominator of `_peer_aligned_targets`!
        read_expected_sig = (w_215 * k_02 * phi_m[7] + w_315 * k_03 * phi_m[8]) / (w_215 * k_02 + w_315 * k_03)
        expected_peer_sig = m._radial_squash(read_expected_sig.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(cm["peer_aligned"][0], expected_peer_sig)

        p_probes = F.normalize(m.peer_sector_probe, dim=-1)
        p_sharp = F.softplus(m.peer_sector_sharpness)
        inv_sd = 8.0 ** -0.5
        g_7 = F.softmax(p_sharp * ((self.ent[7:8] * inv_sd) @ p_probes.T), dim=-1).squeeze(0)
        g_8 = F.softmax(p_sharp * ((self.ent[8:9] * inv_sd) @ p_probes.T), dim=-1).squeeze(0)
        sec_num = compat_01 * w_015 * (
            w_215 * k_02 * g_7.unsqueeze(-1) * self.ent[7].unsqueeze(0)
            + w_315 * k_03 * g_8.unsqueeze(-1) * self.ent[8].unsqueeze(0)
        )
        sec_den = compat_01 * w_015 * (w_215 * k_02 * g_7 + w_315 * k_03 * g_8)
        expected_modes = m._radial_squash(sec_num / sec_den.unsqueeze(-1))
        expected_peer_ent = (sec_den.unsqueeze(-1) * expected_modes).sum(0) / sec_den.sum()
        torch.testing.assert_close(cm["peer_ent_mass"][0], sec_den)
        torch.testing.assert_close(cm["peer_ent_modes"][0], expected_modes)
        torch.testing.assert_close(cm["peer_ent_aligned"][0], expected_peer_ent)

    def test_isotropic_same_and_partner_switch_preserve_direction_and_unseen_identity(self):
        # 1. Isotropic Same mode preserves 0-degree alignment with candidate on S_d
        m = self.comp
        past = snapshot([(0, 0, 2), (0, 0, 3)])
        now = snapshot([(0, 0, 3), (4, 0, 2)])  # candidate 2 dropped from (0,0) AND switched to partner 4!
        k = self.ent.new_tensor([[.4, .6]]).expand(4, 2)
        events = history_ops.collect_window_events([past, now], self.ent.device)
        c, _ = m._contexts(self.ent, self.rel, k, events, torch.tensor([[0, 0], [4, 0]]))
        # For pair (4, 0), entity 2 is the unique historical target: its mode direction has cosine 1.0 with ent[2]!
        mode_4 = c["same_modes"][1, 0]
        cos_4 = F.cosine_similarity(mode_4.unsqueeze(0), self.ent[2].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_4, 1.0, places=12)
        # Partner switch alters (0, 0)'s context compared to when (4, 0, 2) is absent
        events_no_sw = history_ops.collect_window_events([past, snapshot([(0, 0, 3)])], self.ent.device)
        c_no_sw, _ = m._contexts(self.ent, self.rel, k, events_no_sw, torch.tensor([[0, 0]]))
        self.assertFalse(torch.allclose(c["same"][0], c_no_sw["same"][0]))
        self.assertFalse(torch.allclose(c["same_modes"][0], c_no_sw["same_modes"][0]))
        # 2. Identity anchor gate preserves exact initial spherical state for unseen entities
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        q = torch.tensor([[0, 0, 3, 3]])
        model([now], q, [2], 3, [past, now], [1, 2], _capture_qualitative=True)
        ent_star = model.last_auxiliary["_qual_ent_state"]
        base_init = self.ns["spherical_project"](model.ent_embedding)
        # Entity 8 never appeared in past or now -> delta^0 == 0 -> exact base_init[8]
        torch.testing.assert_close(ent_star[8], base_init[8], atol=0, rtol=0)

    def test_object_memory_matches_direct_other_subject_writes(self):
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        # Duplicates count, explicit mirrors do not. Role 1 has just one sender.
        rows = [[(0, 0, 1), (0, 0, 1), (2, 0, 3), (1, 2, 0)], [(2, 0, 1), (4, 1, 5)]]
        pairs = torch.tensor([[0, 0], [2, 0], [9, 0], [1, 2], [9, 2], [4, 1]])
        dyn, aux = ratk(self.rel, list(map(snapshot, rows)), entity_state=self.ent)
        actual = ratk.read_object_memory(aux["object_memory"], pairs, self.rel, dyn, True)
        kernel = aux["evidence_log_kernel"].exp()
        expected = []
        for s, r in pairs.tolist():
            pole = self.rel[r]
            total = torch.zeros_like(pole)
            mass = 0.0
            count = 0
            for t, edges in enumerate(rows):
                for a, j, b in edges:
                    if j >= 2 or j != r % 2:
                        continue
                    head, tail = (a, b) if r < 2 else (b, a)
                    if head == s:
                        continue
                    x, _ = self.ns["relation_log_map"](pole, self.ent[head])
                    y, _ = self.ns["relation_log_map"](pole, self.ent[tail])
                    event = F.softplus(ratk.subject_proj(x) * ratk.object_proj(y))
                    w = kernel[r, t]
                    total = total + w * ratk.object_memory_gate(event).sigmoid() * y
                    mass = mass + float(w.item())
                    count = count + 1
            mean_other = total / mass if count > 0 else torch.zeros_like(pole)
            v = self.ns["tangent_project"](pole, mean_other)
            expected.append(self.ns["spherical_parallel_transport"](pole, dyn[r], v))
        torch.testing.assert_close(actual, torch.stack(expected))
        torch.testing.assert_close((actual * dyn[pairs[:, 1]]).sum(1), actual.new_zeros(len(pairs)))
        self.assertFalse(actual[-1].any())
        self.assertTrue(actual[2].norm() > 0)

    def test_cold_subject_prediction_uses_memory_with_one_decoder(self):
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        past = snapshot([(0, 0, 1), (2, 0, 3)])
        recent = snapshot([(4, 0, 1)])
        q = torch.tensor([[9, 0, 3, 3], [9, 1, 4, 3]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            model([recent], q, [2], 3, [past, recent], [1, 2],
                  _capture_qualitative=True, _return_pair_only=True)
        decode.assert_called_once()
        aux = model.last_auxiliary
        _, relation, history, _ = decode.call_args.args
        self.assertFalse(history.any())
        base = aux["_qual_rel_state"][:2]
        torch.testing.assert_close(relation.norm(dim=1), base.norm(dim=1))
        self.assertFalse(torch.allclose(relation[0], base[0]))
        torch.testing.assert_close(relation[1], base[1], atol=0, rtol=0)
        loss, _ = PredictionNLL({})(None, None, q, aux)
        params = (*model.ratk.object_memory_gate.parameters(),
                  *model.inductive_composer.object_query_gate.parameters(), aux["evidence_log_kernel"])
        for grad in torch.autograd.grad(loss, params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_single_decoder_and_filtered_loss_match_dense_reference(self):
        cfg = dict(self.ns["model_config"], embedding_dim=8)
        model = self.ns["Model"].from_config(cfg, dict(history_len=1, max_global_len=2), 10, 4).eval()
        self.assertIsInstance(model.ent_decoder, self.ns["SphericalQueryDecoder"])
        q = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [5, 2, 4, 2]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            full, _ = model([self.snap], q, [1], 2)
            decode.assert_called_once()
            subject, relation, history, entities = decode.call_args.args
            torch.testing.assert_close(subject, entities[[0, 5]])
        self.assertEqual(len(subject), 2)
        temporal = decode.call_args.kwargs["temporal"]
        same = decode.call_args.kwargs["same"]
        same_modes = decode.call_args.kwargs["same_modes"]
        same_log_priors = decode.call_args.kwargs["same_log_priors"]
        cross = decode.call_args.kwargs["cross"]
        cross_modes = decode.call_args.kwargs.get("cross_modes")
        cross_log_priors = decode.call_args.kwargs.get("cross_log_priors")
        peer = decode.call_args.kwargs["peer"]
        peer_ent = decode.call_args.kwargs["peer_ent"]
        peer_ent_modes = decode.call_args.kwargs["peer_ent_modes"]
        peer_ent_mass = decode.call_args.kwargs["peer_ent_mass"]
        range_aligned = decode.call_args.kwargs["range_aligned"]
        range_ent_burst = decode.call_args.kwargs["range_ent_burst"]
        range_log_prior = decode.call_args.kwargs.get("range_log_prior")
        activity = decode.call_args.kwargs["activity"]
        rel_persist = decode.call_args.kwargs["rel_persist"]
        role_signatures = decode.call_args.kwargs["role_signatures"]
        sub_role_sig = decode.call_args.kwargs["sub_role_sig"]
        torch.testing.assert_close(sub_role_sig, role_signatures[[0, 5]])
        self.assertTrue(same[0].norm() > 0)
        self.assertFalse(same[1].any())
        self.assertTrue(same_modes[0].norm() > 0)
        self.assertFalse(same_modes[1].any())
        modes, log_w, _, q_ind_sig = model.ent_decoder.compose_modes(
            subject, relation, history, temporal=temporal, same=same, same_modes=same_modes,
            same_log_priors=same_log_priors,
            cross=cross, cross_modes=cross_modes, cross_log_priors=cross_log_priors,
            peer=peer, peer_ent=peer_ent,
            peer_ent_modes=peer_ent_modes, peer_ent_mass=peer_ent_mass,
            range_aligned=range_aligned, range_ent_burst=range_ent_burst,
            range_log_prior=range_log_prior,
            activity=activity, rel_persist=rel_persist,
            role_signatures=role_signatures, sub_role_sig=sub_role_sig, return_sig_query=True,
        )
        ent_lifted = model.ent_decoder.lift_point(entities)
        phi_lifted = model.ent_decoder.lift_role(role_signatures)
        rank_d = model.ent_decoder.rank_dim
        n_same_m = model.ent_decoder.num_same_modes
        n_cross_m = model.ent_decoder.num_cross_modes if (model.ent_decoder.use_cross_modes and cross_modes is not None) else 0
        n_peer_m = modes.size(1) - n_same_m - n_cross_m
        is_multi_ref = model.ent_decoder._multi_mode_mask(same_modes, 1.0 / (8**.5))
        same_lifted_logits = torch.einsum("qhd,vd->qhv", modes[:, :n_same_m], ent_lifted) / rank_d**.5
        same_compact_logits = torch.einsum("qhd,vd->qhv", modes[:, :n_same_m, :8], entities) / 8**.5
        same_logits = torch.where(is_multi_ref[:, None, None], same_compact_logits, same_lifted_logits)
        ind_base_logits = torch.einsum("qhd,vd->qhv", modes[:, n_same_m : n_same_m + 1], ent_lifted) / rank_d**.5
        peer_sec_logits = (
            torch.einsum("qhd,vd->qhv", modes[:, n_same_m + 1 : n_same_m + n_peer_m, :8], entities) / 8**.5
            if n_peer_m > 1
            else ind_base_logits.new_zeros(len(subject), 0, len(entities))
        )
        peer_logits = torch.cat((ind_base_logits, peer_sec_logits), dim=1)
        cross_logits = (
            torch.einsum("qhd,vd->qhv", modes[:, n_same_m + n_peer_m :, :8], entities) / 8**.5
            if n_cross_m > 0
            else same_logits.new_zeros(len(subject), 0, len(entities))
        )
        point_logits = torch.cat((same_logits, peer_logits, cross_logits), dim=1)
        ind_bias_2d = (q_ind_sig @ phi_lifted.T) / rank_d**.5
        if range_log_prior is not None and range_log_prior[0].numel() > 0:
            _, ctx_ref = model.ent_decoder._non_same_base(
                subject, relation, history, temporal=temporal, same=same,
                cross=cross, activity=activity, rel_persist=rel_persist,
            )
            rng_sc_ref = model.ent_decoder._range_prior_scale(ctx_ref)
            ind_bias_2d = ind_bias_2d + rng_sc_ref * range_log_prior[0][range_log_prior[1]]
        sig_pad = torch.cat((
            point_logits.new_zeros(len(subject), n_same_m, len(entities)),
            ind_bias_2d.unsqueeze(1).expand(len(subject), n_peer_m, len(entities)),
            point_logits.new_zeros(len(subject), n_cross_m, len(entities)),
        ), dim=1)
        mode_log_probs = F.log_softmax(point_logits + sig_pad, dim=-1)
        reference = torch.logsumexp(mode_log_probs + log_w.unsqueeze(-1), dim=1)[[0, 0, 0, 1]]
        torch.testing.assert_close(full, reference)
        altered = q.clone()
        altered[:, 2] = 9
        other, _ = model([self.snap], altered, [1], 2)
        torch.testing.assert_close(other, full, atol=0, rtol=0)
        model([self.snap], q, [1], 2, _return_pair_only=True)
        aux = model.last_auxiliary
        self.assertFalse({"comp_pair_ent_score", "range_scores", "facet_mixture_weights"} & aux.keys())
        loss, parts = PredictionNLL(self.ns["train_config"])(None, None, q, aux)
        filtered = reference.clone()
        filtered[0, 2] = filtered[1:3, 1] = -torch.inf
        expected = F.cross_entropy(filtered, q[:, 2])
        torch.testing.assert_close(loss, expected)
        self.assertNotIn("range_objective", parts)
        dense, _ = PredictionNLL(self.ns["train_config"])(full, None, q)
        torch.testing.assert_close(dense, expected)
        unfiltered, _ = PredictionNLL({"mask_true_answers": False})(None, None, q, aux)
        torch.testing.assert_close(unfiltered, F.nll_loss(full, q[:, 2]))
        weights = (model.ent_decoder.bilinear_out.weight, model.ent_decoder.same_query_scale.weight,
                   model.inductive_composer.same.value.weight,
                   model.fusion.motion_gate.weight, model.ratk.temporal_proj[0].weight)
        torch.testing.assert_close(torch.autograd.grad(loss, weights), torch.autograd.grad(expected, weights))

    def test_spherical_query_decoder_preserves_batch_independence_and_coordinate_alignment(self):
        dec = self.ns["SphericalQueryDecoder"](8, rank_factor=4, dropout=0.0).double().train()
        ent = self.ns["spherical_project"](torch.randn(12, 8, dtype=torch.double))
        sub = ent[[0, 3, 7]]
        rel = self.ns["spherical_project"](torch.randn(3, 8, dtype=torch.double))
        hist = torch.randn(3, 8, dtype=torch.double)
        temp = torch.randn(3, 8, dtype=torch.double)
        same = torch.stack((ent[5], torch.zeros_like(ent[0]), ent[9]))
        scores_batch, q_batch = dec(sub, rel, hist, ent, temporal=temp, same=same, return_embedding=True)
        scores_single, q_single = dec(sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=same[:1],
                                      return_embedding=True)
        # Zero BatchNorm1d cross-query coupling even in training mode!
        torch.testing.assert_close(q_batch[:1], q_single)
        torch.testing.assert_close(scores_batch[:1], scores_single)
        # Coordinate-aligned Same strictly boosts target 5's logit over same=0 baseline.
        _, q_no_same = dec(sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=torch.zeros_like(same[:1]),
                           return_embedding=True)
        delta_q = (q_single - q_no_same).squeeze(0)
        self.assertGreater((delta_q @ ent[5]).item(), 0.0)
        # Empty query batch returns empty scores cleanly.
        empty_scores = dec(sub[:0], rel[:0], hist[:0], ent, temporal=temp[:0], same=same[:0])
        self.assertEqual(empty_scores.shape, (0, 12))
        # Orthogonal Cross projection eliminates collinearity with Same while preserving inactive Same.
        ortho_fn = self.ns["orthogonal_to_same"]
        cross = torch.stack((2.5 * ent[5] + 0.5 * ent[2], ent[4], ent[9]))
        ortho = ortho_fn(cross, same)
        torch.testing.assert_close((ortho[0] * same[0]).sum(), ent.new_tensor(0.0), atol=1e-12, rtol=0)
        torch.testing.assert_close(ortho[1], cross[1], atol=0, rtol=0)
        torch.testing.assert_close(ortho[2], torch.zeros_like(ortho[2]), atol=1e-12, rtol=0)
        act = torch.randn(3, 8, dtype=torch.double)
        _, q_no_cross_act = dec(sub, rel, hist, ent, temporal=temp, same=same, activity=act,
                                return_embedding=True)
        _, q_cross = dec(sub, rel, hist, ent, temporal=temp, same=same, cross=cross, activity=act,
                         return_embedding=True)
        _, q_zero_cross = dec(sub, rel, hist, ent, temporal=temp, same=same, cross=torch.zeros_like(cross),
                              activity=act, return_embedding=True)
        torch.testing.assert_close(q_zero_cross, q_no_cross_act)
        self.assertFalse(torch.allclose(q_cross[:2], q_no_cross_act[:2]))
        torch.testing.assert_close(q_cross[2], q_no_cross_act[2], atol=1e-12, rtol=0)
        # Dedicated Dual-Space Inductive vMF mode boosts peer/range candidates in Phi space without shifting Same mode vectors!
        phi = self.ns["spherical_project"](torch.randn(12, 8, dtype=torch.double))
        sub_phi = phi[[0, 3, 7]]
        peer_vec = torch.stack((phi[2], phi[4], phi[9]))
        range_vec = torch.stack((phi[6], phi[8], phi[9]))
        same_modes = torch.zeros(3, dec.num_same_modes, 8, dtype=torch.double)
        same_modes[0, 0] = ent[5]
        same_modes[0, 1] = ent[6]
        modes_ind, lw_ind, q_same_ind, q_sig_ind = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, cross=cross,
            peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi, return_sig_query=True,
        )
        # `q_same_single` (`q_same_ind`) stays completely unpolluted by `peer_vec`, `range_vec`, and `phi`!
        torch.testing.assert_close(q_same_ind, q_cross)
        self.assertEqual(modes_ind.size(1), dec.num_same_modes + 1)
        self.assertEqual(lw_ind.size(1), dec.num_same_modes + 1)
        self.assertEqual(q_sig_ind.shape, (3, dec.rank_dim))
        # Verify lifted kernel features live on S_D (`||Psi(x)||_2 == sqrt(D)`), map `0 -> 0`, and preserve exact 0-deg vMF alignment!
        ent_lift = dec.lift_point(ent)
        torch.testing.assert_close(ent_lift.norm(dim=-1), ent.new_full((len(ent),), dec.rank_dim ** 0.5))
        torch.testing.assert_close(dec.lift_point(torch.zeros_like(ent[:1])), ent.new_zeros(1, dec.rank_dim), atol=0, rtol=0)
        cos_lift_pole0 = F.cosine_similarity(modes_ind[0, 0, :8].unsqueeze(0), ent[5].unsqueeze(0)).item()
        cos_lift_pole1 = F.cosine_similarity(modes_ind[0, 1, :8].unsqueeze(0), ent[6].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_lift_pole0, 1.0, places=12)
        self.assertAlmostEqual(cos_lift_pole1, 1.0, places=12)
        # Verify hierarchical mixture weights normalize to 1 and every output row is an exact log-probability distribution!
        torch.testing.assert_close(lw_ind.logsumexp(dim=-1), lw_ind.new_zeros(3), atol=1e-12, rtol=0)
        # Dual-space batch independence and exact single-mode collapse when Same has <= 1 distinct target!
        scores_vmf = dec(
            sub, rel, hist, ent, temporal=temp, same=same, same_modes=same_modes,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        torch.testing.assert_close(scores_vmf.logsumexp(dim=-1), scores_vmf.new_zeros(3), atol=1e-12, rtol=0)
        scores_vmf_row0 = dec(
            sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=same[:1], same_modes=same_modes[:1],
            cross=cross[:1], peer=peer_vec[:1], range_aligned=range_vec[:1], activity=act[:1],
            role_signatures=phi, sub_role_sig=sub_phi[:1],
        )
        torch.testing.assert_close(scores_vmf[:1], scores_vmf_row0)
        scores_single_mode = dec(
            sub, rel, hist, ent, temporal=temp, same=same, same_modes=None,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        torch.testing.assert_close(scores_vmf[1], scores_single_mode[1])
        self.assertFalse(torch.allclose(scores_vmf[0], scores_single_mode[0]))
        # Verify hierarchical survival prior redistributes within-Same sub-mode weights without changing Same-vs-Inductive family mass!
        priors_a = ent.new_zeros(3, dec.num_same_modes + 1)
        priors_b = priors_a.clone()
        priors_b[0, 1] = 2.0
        priors_b[0, 2] = -2.0
        _, lw_a, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, same_log_priors=priors_a,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        _, lw_b, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, same_log_priors=priors_b,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        # Inductive family weight `lw[:, -1]` and total Same family weight `logsumexp(lw[:, :-1])` are 100% invariant to `same_log_priors`!
        torch.testing.assert_close(lw_a[:, -1], lw_b[:, -1], atol=1e-12, rtol=0)
        torch.testing.assert_close(lw_a[:, :-1].logsumexp(dim=-1), lw_b[:, :-1].logsumexp(dim=-1), atol=1e-12, rtol=0)
        self.assertGreater((lw_b[0, 0] - lw_b[0, 1]).item(), (lw_a[0, 0] - lw_a[0, 1]).item())
        # Verify exact unblurred poles keep full radius on active targets `0..k-1`, zero norm on excess poles `h >= k`, and relation persistence differentiates persistent vs one-shot turnover histories!
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=4, num_same_modes=12).double().eval()
        ent_s = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        rel_s = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        # Relation 0 repeats (0, 0, 1) and (0, 0, 2) across t=1,2,3 (persistent, k=2); Relation 1 turns over (3, 1, 4) -> (3, 1, 5) -> (3, 1, 6) (one-shot)!
        g1 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 4)])
        g2 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 5)])
        g3 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 6)])
        log_k = rel_s.new_full((4, 3), float(-torch.tensor(3.0, dtype=torch.double).log()))
        pq = torch.tensor([[0, 0], [3, 1]], dtype=torch.long)
        out_c = comp(
            ent_s, rel_s, log_k, [g1, g2, g3], pq,
            relation_delta=torch.zeros_like(rel_s), return_aligned=True,
        )
        sm_out, rel_pers_out = out_c[5], out_c[13]
        # Query 0 has k=2 targets -> poles 0..1 are exact unblurred candidate directions and excess poles h >= 2 are strictly 0!
        self.assertGreater(sm_out[0, 0].norm().item(), 1.4)
        self.assertGreater(sm_out[0, 1].norm().item(), 1.4)
        torch.testing.assert_close(sm_out[0, 2:], torch.zeros_like(sm_out[0, 2:]), atol=0, rtol=0)
        # Persistent relation 0 vs one-shot turnover relation 1 produce distinct non-zero persistence signatures!
        self.assertGreater(rel_pers_out[0].norm().item(), 0.0)
        self.assertGreater(rel_pers_out[1].norm().item(), 0.0)
        self.assertFalse(torch.allclose(rel_pers_out[0], rel_pers_out[1]))

        # Verify unblurred cross-relation poles preserve 0-degree alignment with cross-only objects and strictly exclude Same(s, r)!
        g_cross = snapshot([(0, 0, 1), (0, 2, 1), (0, 2, 4), (0, 3, 7)])
        log_k1 = rel_s.new_zeros((4, 1))
        _ = comp(
            ent_s, rel_s, log_k1, [g_cross], torch.tensor([[0, 0]], dtype=torch.long),
            relation_delta=torch.zeros_like(rel_s), return_aligned=True,
        )
        cm_out = comp.last_cross_modes
        clp_out = comp.last_cross_log_priors
        # Target 1 is in Same(0, 0), so only non-repeat cross targets {4, 7} may appear as active cross poles (exact 2 poles)!
        act_cm = cm_out[0].norm(dim=-1) > 1e-6
        self.assertEqual(int(act_cm.sum().item()), 2)
        self.assertTrue(torch.isinf(clp_out[0, 2:]).all())
        for h_idx in range(2):
            cos_1 = F.cosine_similarity(cm_out[0, h_idx].unsqueeze(0), ent_s[1].unsqueeze(0)).item()
            cos_4 = F.cosine_similarity(cm_out[0, h_idx].unsqueeze(0), ent_s[4].unsqueeze(0)).item()
            cos_7 = F.cosine_similarity(cm_out[0, h_idx].unsqueeze(0), ent_s[7].unsqueeze(0)).item()
            self.assertLess(cos_1, 0.999999)
            self.assertAlmostEqual(max(cos_4, cos_7), 1.0, places=12)
