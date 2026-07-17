from __future__ import annotations

import unittest

from src.evaluation.length_diagnostics import (
    ending_analysis,
    eos_configuration_matches,
    longest_adjacent_repeat,
    ngram_repetition_ratio,
    repeated_structure_stats,
    repetition_is_obvious,
)


def metrics_for(tokens: list[int], *, tail_novelty: float = 1.0) -> dict[str, object]:
    return {
        "repeat_4gram_ratio": ngram_repetition_ratio(tokens, 4),
        "last_128_tokens_new_information_ratio": tail_novelty,
        "same_sentence_max_repetitions": 1,
        "longest_continuous_repeat_tokens": 0,
        "repeated_paragraph": False,
        "repeated_title": False,
    }


class LengthDiagnosticTests(unittest.TestCase):
    def test_longest_adjacent_repeat_exact_run(self) -> None:
        self.assertEqual(
            longest_adjacent_repeat([1, 2, 3, 4] * 3),
            {"start": 0, "block_tokens": 4, "repeat_count": 3, "run_tokens": 12},
        )
        self.assertEqual(longest_adjacent_repeat(list(range(12)))["run_tokens"], 0)

    def test_repeated_paragraph_detection(self) -> None:
        text = "这是一个足够长的诊断段落，包含可核查内容。\n\n这是一个足够长的诊断段落，包含可核查内容。"
        self.assertTrue(repeated_structure_stats(text)["repeated_paragraph"])

    def test_half_sentence_ending_detection(self) -> None:
        result = ending_analysis("首先检查输入，然后继续分析并")
        self.assertTrue(result["half_sentence"])
        self.assertFalse(result["complete"])

    def test_closed_json_detection(self) -> None:
        result = ending_analysis('{"status": "ok", "items": [1, 2]}')
        self.assertTrue(result["complete"])
        self.assertEqual(result["ending_type"], "json_closed")

    def test_eos_id_comparison(self) -> None:
        template = "<|im_start|>assistant\n...<|im_end|>"
        self.assertTrue(eos_configuration_matches("<|im_end|>", 151645, 151645, 151645, template))
        self.assertFalse(eos_configuration_matches("<|endoftext|>", 151643, 151645, 151643, template))

    def test_short_normal_answer_is_not_repetition(self) -> None:
        values = metrics_for([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertFalse(repetition_is_obvious(values))
        self.assertFalse(ending_analysis("检查完成，配置正常。")["half_sentence"])

    def test_long_non_repeated_answer_is_not_repetition(self) -> None:
        values = metrics_for(list(range(600)))
        self.assertEqual(values["repeat_4gram_ratio"], 0.0)
        self.assertFalse(repetition_is_obvious(values))

    def test_high_repetition_with_low_tail_novelty_is_detected(self) -> None:
        values = metrics_for([1, 2, 3, 4] * 128, tail_novelty=0.0)
        self.assertTrue(repetition_is_obvious(values))


if __name__ == "__main__":
    unittest.main()
