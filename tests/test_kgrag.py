"""基础单元测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from kgrag.common import Candidate
from kgrag.contrastive import contrastive_rerank, hamming
from kgrag.data import load_metaqa, parse_question_line, qtype_to_relations
from kgrag.features import PlattCalibrator, expected_calibration_error
from kgrag.kg import KnowledgeGraph
from kgrag.semantic import JointPrior, LocalSemanticGuide, estimate_transition_prior

DATA = os.path.join(ROOT, "data", "MetaQA")


class TestKG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph.from_triples([
            ("M1", "directed_by", "D1"), ("M1", "starred_actors", "A1"),
            ("M2", "directed_by", "D1"), ("M2", "starred_actors", "A2"),
            ("M1", "in_language", "English"), ("M2", "in_language", "French"),
            ("M2", "release_year", "2001"), ("M1", "release_year", "1999"),
        ])

    def test_types(self):
        self.assertEqual(self.kg.ent_type[self.kg.entity_id("M1")], "movie")
        self.assertEqual(self.kg.ent_type[self.kg.entity_id("D1")], "person")
        self.assertEqual(self.kg.ent_type[self.kg.entity_id("2001")], "year")
        self.assertEqual(self.kg.ent_type[self.kg.entity_id("English")], "language")

    def test_realize_bidirectional(self):
        e0 = self.kg.entity_id("D1")
        r_dir = self.kg.rel2id["directed_by"]
        r_lang = self.kg.rel2id["in_language"]
        paths = self.kg.realize(e0, (r_dir, r_lang))
        ends = {self.kg.entities[p[-1]] for p in paths}
        self.assertEqual(ends, {"English", "French"})

    def test_qtype_mapping(self):
        self.assertEqual(qtype_to_relations("movie_to_actor_to_movie", 2), ("starred_actors", "starred_actors"))
        self.assertEqual(qtype_to_relations("actor_to_movie_to_director", 2), ("starred_actors", "directed_by"))
        self.assertEqual(qtype_to_relations("movie_to_director_to_movie_to_year", 3),
                         ("directed_by", "directed_by", "release_year"))
        self.assertIsNone(qtype_to_relations("movie_to_actor_to_movie", 3))


@unittest.skipUnless(os.path.exists(os.path.join(DATA, "kb.txt")), "需要 MetaQA 数据")
class TestGuideAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph.from_kb_file(os.path.join(DATA, "kb.txt"))
        train = load_metaqa(DATA, 2, "train", limit=100, seed=1)
        seqs = [s for it in train if (s := qtype_to_relations(it.qtype, it.hop))]
        cls.trans = estimate_transition_prior(cls.kg, seqs, alpha=1.0, weight=0.3, pos_weight=0.35)
        cls.lex = LocalSemanticGuide(cls.kg)
        cls.guide = JointPrior(cls.lex, cls.trans, pos_weight=0.8, trans_weight=0.8)

    def test_parse_and_prior_shape(self):
        it = parse_question_line("which person directed the movies starred by [John Krasinski]\tA|B\n", 0, 2)
        self.assertEqual(it.topic, "John Krasinski")
        S = self.guide.prior(it.text, it.topic, 2)
        self.assertEqual(S.shape, (2, self.kg.n_relations))
        np.testing.assert_allclose(S.sum(axis=1), np.ones(2), atol=1e-6)
        self.assertEqual(self.kg.relations[int(S[0].argmax())], "starred_actors")
        self.assertEqual(self.kg.relations[int(S[1].argmax())], "directed_by")

    def test_pipeline_answer(self):
        from kgrag.pipeline import HybridKGQA
        qa = HybridKGQA(self.kg, self.guide, tau=0.05)
        it = parse_question_line("who directed the movies starred by [John Krasinski]\t", 0, 2)
        res = qa.answer(it, method="hybrid", budget=60)
        self.assertFalse(res.abstained)
        self.assertIn("Nancy Meyers", res.answers)
        self.assertGreater(res.confidence, 0.5)

    def test_abstention(self):
        from kgrag.pipeline import HybridKGQA
        qa = HybridKGQA(self.kg, self.guide, tau=0.999)
        it = parse_question_line("who directed the movies starred by [John Krasinski]\t", 0, 2)
        res = qa.answer(it, method="hybrid", budget=30)
        self.assertTrue(res.abstained)
        self.assertEqual(res.answers, [])


class TestCalibrationAndContrastive(unittest.TestCase):
    def test_calibrator(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3))
        logits = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.3
        y = (rng.random(400) < 1 / (1 + np.exp(-logits))).astype(float)
        cal = PlattCalibrator(l2=0.1).fit(X, y)
        p = cal.predict_proba(X)
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertLess(expected_calibration_error(y, p), 0.08)
        d = cal.to_dict()
        cal2 = PlattCalibrator.from_dict(d)
        np.testing.assert_allclose(cal.predict_proba(X), cal2.predict_proba(X))

    def test_contrastive_margin(self):
        cands = [Candidate(relseq=(0, 1)), Candidate(relseq=(0, 2)), Candidate(relseq=(2, 2))]
        probs = np.array([0.6, 0.55, 0.2])
        final, margins = contrastive_rerank(cands, probs, lam=0.5)
        self.assertAlmostEqual(margins[0], 0.05, places=6)
        self.assertAlmostEqual(margins[1], -0.05, places=6)
        self.assertAlmostEqual(margins[2], -0.35, places=6)
        self.assertEqual(hamming((0, 1), (0, 2)), 1)


if __name__ == "__main__":
    unittest.main()
