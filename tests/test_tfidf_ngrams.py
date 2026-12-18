import unittest

from src.shortlisters.tfidf import TfidfShortlister


class TestTfidfNgrams(unittest.TestCase):
    def setUp(self):
        self.tools = [
            {
                "name": "getProfessorByCourse",
                "domain": "education",
                "description": "Find professor information by course",
                "parameters": {"course_id": {"type": "string"}},
            },
            {
                "name": "searchWeather",
                "domain": "weather",
                "description": "Get weather forecast for a city",
                "parameters": {"city": {"type": "string"}},
            },
        ]

    def test_default_remains_unigram(self):
        shortlister = TfidfShortlister()
        self.assertEqual(shortlister.vectorizer.ngram_range, (1, 1))

    def test_bigram_and_trigram_configuration(self):
        for ngram_range in ((1, 2), (1, 3)):
            with self.subTest(ngram_range=ngram_range):
                shortlister = TfidfShortlister(ngram_range=ngram_range)
                self.assertEqual(shortlister.vectorizer.ngram_range, ngram_range)
                shortlister.fit(self.tools)
                ranked = shortlister.rank("professor course", top_k=2)
                self.assertIn("getProfessorByCourse", ranked)

    def test_expanded_schema_supports_ngrams(self):
        shortlister = TfidfShortlister(schema_mode="expanded", ngram_range=(1, 2))
        shortlister.fit(self.tools)
        self.assertEqual(len(shortlister.rank("weather forecast", top_k=2)), 2)

    def test_invalid_ngram_range_is_rejected(self):
        for invalid in ((0, 2), (2, 1), (1,), (1, 2, 3)):
            with self.subTest(ngram_range=invalid):
                with self.assertRaises(ValueError):
                    TfidfShortlister(ngram_range=invalid)


if __name__ == "__main__":
    unittest.main()
