"""Unit tests for HTR v0.2.1 upgrades: softp_sq_blend, MaCa, EBSS, token_wts, intra_block_curv, GPTAQ, k_screen."""
import unittest
import torch
import torch.nn.functional as F

from htr import encode, k_screen, moe_encode as me, wire


class TestV021Upgrades(unittest.TestCase):
    def test_soft_hessians_token_wts_none_matches_v020_bitwise(self):
        g = torch.Generator().manual_seed(7)
        X = torch.randn(48, 32, generator=g, dtype=torch.bfloat16)
        P = F.softmax(torch.randn(48, 4, generator=g), dim=-1)
        G = torch.randn(16, 32, generator=g, dtype=torch.bfloat16)
        U = torch.randn(16, 32, generator=g, dtype=torch.bfloat16)

        h1_in, h1_dn = me.soft_hessians(X, P[:, 1], G, U, batch=16)
        h2_in, h2_dn = me.soft_hessians(X, P[:, 1], G, U, batch=16, token_wts=None)
        self.assertTrue(torch.equal(h1_in, h2_in))
        self.assertTrue(torch.equal(h1_dn, h2_dn))

        # Assistant mask upweighting changes Hessian toward masked tokens
        tw = torch.ones(48)
        tw[24:] = 2.0
        h3_in, h3_dn = me.soft_hessians(X, P[:, 1], G, U, batch=16, token_wts=tw)
        self.assertTrue(torch.equal(h3_in, h3_in.T))
        self.assertFalse(torch.allclose(h1_in, h3_in))

    def test_softp_sq_blend_suppresses_background_noise_on_rare_expert(self):
        g = torch.Generator().manual_seed(11)
        N, D, H = 2000, 32, 16
        # Background tokens lie along subspace 0..15; rare specialist tokens lie along 16..31
        X = torch.zeros(N, D, dtype=torch.float32)
        X[:1960, :16] = torch.randn(1960, 16, generator=g)
        X[1960:, 16:] = torch.randn(40, 16, generator=g)
        X = X.bfloat16()
        # Rare specialist expert: 1e-4 background probability vs 0.25 routed probability
        p_e = torch.full((N,), 1e-2)
        p_e[1960:] = 0.25
        G = torch.randn(H, D, generator=g, dtype=torch.bfloat16) * 0.1
        U = torch.randn(H, D, generator=g, dtype=torch.bfloat16) * 0.1

        Hin_lin, _ = me.soft_hessians(X, p_e, G, U, batch=256)
        Hin_sq, Hdn_sq, neff = me.softp_sq_blend_hessians(
            X, p_e, G, U, batch=256, floor_alpha=0.05, n0=0.0, return_neff=True
        )
        self.assertTrue(40.0 <= neff <= 50.0, neff)
        self.assertTrue(torch.equal(Hin_sq, Hin_sq.T))
        self.assertTrue(torch.equal(Hdn_sq, Hdn_sq.T))
        # Specialist subspace [16:] must carry a MUCH larger share of diagonal energy under softp_sq_blend
        spec_ratio_lin = torch.diag(Hin_lin)[16:].sum() / torch.diag(Hin_lin).sum()
        spec_ratio_sq = torch.diag(Hin_sq)[16:].sum() / torch.diag(Hin_sq).sum()
        self.assertGreater(float(spec_ratio_sq), float(spec_ratio_lin) + 0.15)

    def test_maca_combine_hessians_is_scale_invariant(self):
        H2 = torch.diag(torch.tensor([100.0, 100.0, 1.0, 1.0])) * 1000.0  # huge raw token count
        H8 = torch.diag(torch.tensor([1.0, 1.0, 100.0, 100.0])) * 1.0     # small raw token count
        Hc = me.maca_combine_hessians({"2k": H2, "8k": H8}, {"2k": 0.5, "8k": 0.5})
        # Equal MaCa weights -> symmetric energy across both subspaces despite 1000x raw count diff!
        self.assertTrue(torch.allclose(torch.diag(Hc)[:2].sum(), torch.diag(Hc)[2:].sum(), rtol=1e-5))
        self.assertTrue(torch.equal(Hc, Hc.T))

    def test_ebss_coverage_report_detects_starved_expert(self):
        P = torch.full((500, 8), 1.0 / 8.0)
        P[:, 7] = 1e-4
        P[:5, 7] = 0.5
        rep = me.ebss_coverage_report(P, min_neff=50.0)
        self.assertEqual(rep["num_experts"], 8)
        self.assertIn(7, rep["starved_experts"])
        self.assertEqual(rep["n_starved"], 1)

    def test_encode_group_intra_block_curv_wire_compatible(self):
        g = torch.Generator().manual_seed(99)
        W = torch.randn(128, 128, generator=g) * 0.05
        A = torch.randn(256, 128, generator=g)
        A[:, :16] *= 4.0  # strong anisotropy
        H = (A.T @ A) / 256.0
        r_base = encode.encode_group([{"W": W, "H": H}], K=3, seed=42, seam="qtip", intra_block_curv=False)[0]
        r_curv = encode.encode_group([{"W": W, "H": H}], K=3, seed=42, seam="qtip", intra_block_curv=True)[0]
        self.assertEqual(r_base["qweight"].shape, r_curv["qweight"].shape)
        dec = wire.dequant(r_curv["qweight"], r_curv["scales"], r_curv["su"], r_curv["sv"])
        self.assertTrue(torch.allclose(dec.float(), r_curv["What"].float(), atol=1e-4))

    def test_gptaq_shift_recovers_exact_linear_map(self):
        g = torch.Generator().manual_seed(123)
        W = torch.randn(32, 64, generator=g)
        X = torch.randn(512, 64, generator=g)
        # Apply structured activation drift X_hat = X @ M
        M = torch.eye(64) + 0.05 * torch.randn(64, 64, generator=g)
        X_hat = X @ M
        H_hat = (X_hat.T @ X_hat) / 512.0
        cross_delta = ((X - X_hat).T @ X_hat) / 512.0
        W_eff = encode.apply_gptaq_shift(W, H_hat, cross_delta, beta=1.0, damp=1e-5)
        err_before = (W @ X_hat.T - W @ X.T).pow(2).mean().item()
        err_after = (W_eff @ X_hat.T - W @ X.T).pow(2).mean().item()
        self.assertLess(err_after, err_before * 0.05)

    def test_k_screen_kl_and_budget_ranking(self):
        ref = torch.randn(64, 100)
        cand_good = ref + 0.01 * torch.randn(64, 100)
        cand_bad = ref + 0.5 * torch.randn(64, 100)
        m_good = k_screen.compute_token_kl_metrics(ref, cand_good)
        m_bad = k_screen.compute_token_kl_metrics(ref, cand_bad)
        self.assertLess(m_good["kl_mean"], m_bad["kl_mean"])
        plan = k_screen.rank_layers_for_promotion([
            {"layer": 17, "kl_mean": 0.012, "extra_gib": 0.75},
            {"layer": 42, "kl_mean": 0.018, "extra_gib": 0.75},
            {"layer": 1,  "kl_mean": 0.015, "extra_gib": 0.75},
        ], max_extra_gib=1.50)
        self.assertEqual(plan["selected_layers"], [42, 1])


    def test_k_screen_chunked_matches_full(self):
        g = torch.Generator().manual_seed(99)
        ref = torch.randn(137, 256, generator=g, dtype=torch.bfloat16)
        cand = ref + 0.1 * torch.randn(137, 256, generator=g, dtype=torch.bfloat16)
        tgt = torch.randint(0, 256, (137,), generator=g)
        msk = torch.zeros(137, dtype=torch.bool)
        msk[10:90] = True
        m_full = k_screen.compute_token_kl_metrics(ref, cand, targets=tgt, mask=msk, chunk_tokens=1024)
        m_chunk = k_screen.compute_token_kl_metrics(ref, cand, targets=tgt, mask=msk, chunk_tokens=17)
        self.assertEqual(m_full["n_tokens"], m_chunk["n_tokens"])
        for k in ("kl_mean", "kl_p95", "top1", "ref_nll", "cand_nll", "delta_nll"):
            self.assertAlmostEqual(m_full[k], m_chunk[k], places=5, msg=k)


if __name__ == "__main__":
    unittest.main()
