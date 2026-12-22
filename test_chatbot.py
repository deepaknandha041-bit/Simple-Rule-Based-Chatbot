import random
import unittest
from datetime import datetime

from chatbot import clean_text, evaluate_math, respond


class ChatbotTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.rng = random.Random(42)

    def test_normalizes_unicode_and_whitespace(self):
        self.assertEqual(clean_text("  ＨＥＹ \n there!  "), "hey there!")

    def test_matches_keywords_as_words(self):
        reply = respond("Hi there!", self.state, rng=self.rng)
        self.assertTrue(any(word in reply for word in ("Hello", "Hi", "Hey")))
        fallback = respond("This is a history lesson", self.state, rng=self.rng)
        self.assertIn("help", fallback.lower())

    def test_remembers_recalls_and_forgets_user_name(self):
        self.assertEqual(respond("My name is Ada", self.state), "Nice to meet you, Ada!")
        self.assertIn("Ada", respond("hello again", self.state))
        self.assertEqual(respond("what is my name?", self.state), "Your name is Ada!")
        self.assertIn("forgotten", respond("forget my name", self.state).lower())
        self.assertIn("don't know", respond("what is my name?", self.state).lower())

    def test_time_and_date_responses_can_be_controlled(self):
        fixed_now = datetime(2026, 1, 1, 9, 5)
        self.assertEqual(respond("what time is it?", self.state, fixed_now), "It's 9:05 AM.")
        self.assertEqual(
            respond("what is the date?", self.state, fixed_now),
            "Today is Thursday, January 1, 2026.",
        )

    def test_empty_input_gets_a_prompt(self):
        self.assertIn("didn't catch", respond("   ", self.state))

    def test_safe_math_evaluation(self):
        self.assertEqual(respond("calculate (4 + 6) * 2", self.state), "The answer is 20.")
        self.assertEqual(respond("15 / 2", self.state), "The answer is 7.5.")
        self.assertEqual(respond("2 ^ 5", self.state), "The answer is 32.")
        self.assertEqual(evaluate_math("10 / 0"), "I can't divide by zero.")
        self.assertIsNone(evaluate_math("__import__('os').system('ls')"))

    def test_mood_aware_feeling_responses(self):
        self.assertIn("glad", respond("I feel happy", self.state).lower())
        self.assertEqual(self.state["last_mood"], "happy")
        self.assertIn("sorry", respond("I'm feeling really stressed", self.state).lower())
        self.assertEqual(self.state["last_mood"], "stressed")

    def test_joke_follow_up_avoids_immediate_repeat(self):
        first = respond("tell me a joke", self.state, rng=self.rng)
        second = respond("another one", self.state, rng=self.rng)
        self.assertNotEqual(first, second)

    def test_coin_flip_and_dice_roll(self):
        coin = respond("flip a coin", self.state, rng=self.rng)
        self.assertTrue("Heads" in coin or "Tails" in coin)
        dice = respond("roll a d20", self.state, rng=self.rng)
        self.assertIn("d20", dice)

    def test_fuzzy_matching_handles_minor_typos(self):
        reply = respond("helo", self.state, rng=self.rng)
        self.assertTrue(any(word in reply for word in ("Hello", "Hi", "Hey")))
        respond("thnks", self.state, rng=self.rng)
        self.assertEqual(self.state["last_intent"], "thanks")

    def test_stats_and_reset(self):
        respond("my name is Grace", self.state)
        respond("i feel excited", self.state)
        stats = respond("stats", self.state)
        self.assertIn("Grace", stats)
        self.assertIn("excited", stats)
        self.assertIn("messages: 3", stats)
        self.assertIn("cleared", respond("reset", self.state).lower())
        self.assertEqual(self.state, {})


if __name__ == "__main__":
    unittest.main()
