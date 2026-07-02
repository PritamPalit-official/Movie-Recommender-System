import unittest
import re

def parse_genres(genre_str):
    """Reflected logic: converts pipe separated genre string into list."""
    if not genre_str:
        return []
    return [g.strip() for g in genre_str.split('|')]

def clean_title(title):
    """Reflected logic: cleans movie title (lowercasing and strip year)."""
    if not title:
        return ""
    cleaned = re.sub(r'\s*\(\d{4}\)\s*$', '', title)
    return cleaned.strip().lower()

class TestMovieRecommenderPipeline(unittest.TestCase):
    def test_parse_genres(self):
        self.assertEqual(parse_genres("Animation|Children's|Comedy"), ["Animation", "Children's", "Comedy"])
        self.assertEqual(parse_genres("Drama"), ["Drama"])
        self.assertEqual(parse_genres(""), [])
        
    def test_clean_title(self):
        self.assertEqual(clean_title("Toy Story (1995)"), "toy story")
        self.assertEqual(clean_title("GoldenEye (1995)"), "goldeneye")
        self.assertEqual(clean_title("Titanic"), "titanic")
        self.assertEqual(clean_title(""), "")

if __name__ == '__main__':
    unittest.main()
