import unittest

from src.evaluation.pipeline import _to_text, build_evaluation_dataset


class FakeChain:
    def answer_with_context(self, question: str) -> tuple[str, list[str]]:
        return [{"type": "text", "text": f"Answer for {question}"}], ["context"]


class EvaluationPipelineTests(unittest.TestCase):
    def test_to_text_normalizes_structured_response(self) -> None:
        value = [{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}]
        self.assertEqual(_to_text(value), "First\nSecond")

    def test_build_evaluation_dataset_normalizes_rows(self) -> None:
        import pandas as pd

        testset_df = pd.DataFrame(
            [
                {
                    "user_input": "What is the answer?",
                    "reference": "The reference answer",
                }
            ]
        )

        eval_data = build_evaluation_dataset(testset_df, FakeChain())

        self.assertEqual(eval_data[0]["user_input"], "What is the answer?")
        self.assertEqual(eval_data[0]["response"], "Answer for What is the answer?")
        self.assertEqual(eval_data[0]["reference"], "The reference answer")
        self.assertEqual(eval_data[0]["retrieved_contexts"], ["context"])


if __name__ == "__main__":
    unittest.main()
