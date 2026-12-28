import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recommender


class RecommenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "movies.csv"
        path.write_text("title,genres\nToy Story (1995),Adventure|Animation|Children|Comedy|Fantasy\nJumanji (1995),Adventure|Children|Fantasy\nTom and Huck (1995),Adventure|Children\nHeat (1995),Action|Crime|Thriller\nUnknown Genre,(no genres listed)\nToy Story (1995),Adventure|Animation|Children|Comedy|Fantasy\n", encoding="utf-8")
        self.patcher = patch.object(recommender, "DATA_PATH", path)
        self.patcher.start()
        recommender.load_catalog.cache_clear()

    def tearDown(self):
        recommender.load_catalog.cache_clear()
        self.patcher.stop()
        self.tmp.cleanup()

    def test_catalog(self):
        self.assertIn("Toy Story (1995)", recommender.get_titles())
        self.assertEqual(len(recommender.get_titles()), 5)

    def test_similar_movies(self):
        results = recommender.recommend("  TOY STORY (1995) ")
        self.assertIn("Jumanji (1995)", results)
        self.assertNotIn("Toy Story (1995)", results)
        self.assertNotIn("Heat (1995)", results)
        self.assertEqual(len(results), len(set(results)))

    def test_limit(self):
        self.assertEqual(len(recommender.recommend("Toy Story (1995)", 1)), 1)

    def test_unknown(self):
        self.assertEqual(recommender.recommend("Missing"), [])

    def test_no_genres(self):
        self.assertEqual(recommender.recommend("Unknown Genre"), [])

if __name__ == "__main__":
    unittest.main()
