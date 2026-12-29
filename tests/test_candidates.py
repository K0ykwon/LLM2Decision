"""Exercise candidate semantics without a checkpoint download."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from llm2decision._runtime.panel import LANGS

from llm2decision import DecisionModel
from llm2decision.candidates import _TEMPLATES
from llm2decision.cli import main


def _decision(*margins):
    # A deterministic replacement for inference reveals exactly which prompts
    # are sent, including ties, all-negative scores and duplicate candidates.
    model = DecisionModel.__new__(DecisionModel)
    model._temporary = None
    model._model = Mock()
    model._model.predict.side_effect = [
        {"margin": value, "positive": value > 0, "answer": "Yes" if value > 0 else "No"}
        for value in margins
    ]
    return model


class CandidateAPI(unittest.TestCase):
    def test_native_verification_and_binary_alias(self):
        self.assertEqual(set(_TEMPLATES), set(LANGS))
        prompts = set()
        for lang in LANGS:
            with self.subTest(lang=lang):
                model = _decision(-0.125, -0.125, -0.125)
                score = model.score("Q?", "A", lang=lang)
                prompt, language = model._model.predict.call_args.args
                self.assertEqual(language, lang)
                self.assertIn("Q?", prompt)
                self.assertIn("A", prompt)
                prompts.add(prompt)
                self.assertEqual(score, -0.125)
                self.assertEqual(
                    model.binary(prompt, lang), model.predict(prompt, lang)
                )
        self.assertEqual(len(prompts), len(LANGS))

    def test_cloze_substitutes_only_literal_candidate(self):
        model = _decision(1.25)
        model.score("Does {candidate} match {x} and {candidate}?", "{a.b}", "en")
        model._model.predict.assert_called_once_with(
            "Does {a.b} match {x} and {a.b}?", "en"
        )

    def test_ranking_uses_stable_order_and_original_indices(self):
        choices = ["a", "b", "c", "b"]
        model = _decision(-2, -1, -1)
        rows = model.rank("Q", iter(choices))
        self.assertEqual([r["index"] for r in rows], [1, 2, 3, 0])
        self.assertEqual([r["candidate"] for r in rows], ["b", "c", "b", "a"])
        self.assertEqual([r["score"] for r in rows], [-1, -1, -1, -2])
        self.assertEqual(model._model.predict.call_count, 3)
        self.assertEqual(_decision(-2, -1, -1).choose("Q", choices), rows[0])
        self.assertEqual(_decision(-1).choose("Q", ["only"])["candidate"], "only")

    def test_invalid_inputs_are_rejected_before_inference(self):
        model = _decision(1)
        for bad in ["abc", b"abc", {"a", "b"}, {"a": 1}, ["ok", None], ["a", 1]]:
            with self.subTest(choices=bad), self.assertRaises(TypeError):
                model.rank("Q", bad)
        for bad in [[], ["valid", " "], ()]:
            with self.subTest(choices=bad), self.assertRaises(ValueError):
                model.choose("Q", bad)
        with self.assertRaises(ValueError):
            model.score(" ", "answer")
        with self.assertRaises(ValueError):
            model.score("question", "answer", lang="unknown")
        model._model.predict.assert_not_called()

    def test_scores_unavailable_after_close(self):
        model = _decision(1)
        model.close()
        with self.assertRaises(RuntimeError):
            model.score("Q", "candidate")


class CandidateCLI(unittest.TestCase):
    def _run(self, *args):
        output = io.StringIO()
        model = _decision(-0.5, 1.5)
        with (
            patch("llm2decision.cli._require_runtime"),
            patch.dict("sys.modules", {"torch": Mock()}),
            patch.object(DecisionModel, "from_pretrained", return_value=model),
            redirect_stdout(output),
        ):
            self.assertEqual(main([*args, "--lang", "ko"]), 0)
        return output.getvalue().strip()

    def test_binary_alias_and_scores(self):
        self.assertEqual(
            self._run("predict", "path", "질문?"),
            self._run("binary", "path", "질문?"),
        )
        result = self._run("score", "path", "질문?", "정답", "--json")
        self.assertEqual(json.loads(result), {"candidate": "정답", "score": -0.5})

    def test_rank_and_choose(self):
        args = ("path", "질문?", "가", "나")
        ranking = json.loads(self._run("rank", *args, "--json"))
        self.assertEqual(ranking[0], {"index": 1, "score": 1.5, "candidate": "나"})
        self.assertEqual(json.loads(self._run("choose", *args, "--json")), ranking[0])
        self.assertEqual(self._run("choose", *args), "나")
        self.assertEqual(self._run("rank", *args), "1\t1.5\t나\n0\t-0.5\t가")
