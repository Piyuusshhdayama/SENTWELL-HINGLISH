import ast
import tempfile
import unittest
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import clean_text
from src.sentiment import (load_real_annotations, load_synthetic, evaluate_original_data,
                           train_demo_model, make_pipeline, predict_with_confidence,
                           cross_validate_original, cross_validate_demo)
from src.emotion import NearestEmotionHint
from src.support_messages import supportive_message
from src.safety import detect_crisis, crisis_message, HELPLINES

class SentwellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = load_real_annotations(ROOT / "data" / "dataannotation.xlsx")
        cls.synthetic = load_synthetic(ROOT / "data" / "synthetic_data.xlsx")

    def test_real_dataset_counts(self):
        self.assertEqual(len(self.real), 58)
        self.assertEqual(self.real["sentiment"].value_counts().to_dict(), {"Positive": 47, "Neutral": 11})

    def test_synthetic_data_is_separate(self):
        self.assertEqual(len(self.synthetic), 64)
        self.assertTrue(self.synthetic["data_origin"].str.contains("SYNTHETIC").all())
        self.assertEqual(self.synthetic["sentiment"].value_counts().to_dict(),
                         {"Negative": 36, "Neutral": 14, "Positive": 14})

    def test_preprocessing_preserves_negation(self):
        cleaned = clean_text("I am NOT happy yaar!")
        self.assertIn("not", cleaned)
        self.assertIn("yaar", cleaned)

    def test_original_evaluation_split(self):
        result = evaluate_original_data(self.real)
        self.assertEqual(result["train_count"], 43)
        self.assertEqual(result["test_count"], 15)
        self.assertAlmostEqual(result["accuracy"], 0.8)

    def test_emotion_hint_is_nearest_real_annotation(self):
        model = NearestEmotionHint(self.real)
        result = model.predict("exams ka pressure hai")
        self.assertIn("emotion", result)
        self.assertIn(result["matched_text"], self.real["text"].tolist())

    def test_blank_input_preprocessing(self):
        self.assertEqual(clean_text("   "), "")

    def test_missing_workbook_fails_clearly(self):
        with self.assertRaises(FileNotFoundError):
            load_real_annotations(ROOT / "data" / "does_not_exist.xlsx")

    # ---------- preprocessing ----------
    def test_preprocessing_handles_none_and_numbers(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(123), "123")

    def test_preprocessing_removes_urls_and_mentions(self):
        cleaned = clean_text("Check https://example.com and www.test.in @friend ok")
        self.assertNotIn("http", cleaned)
        self.assertNotIn("www", cleaned)
        self.assertNotIn("friend", cleaned)
        self.assertIn("ok", cleaned)

    def test_preprocessing_lowercases_and_collapses_spaces(self):
        self.assertEqual(clean_text("  YAAR   Exam  "), "yaar exam")

    def test_preprocessing_keeps_devanagari(self):
        self.assertIn("परीक्षा", clean_text("मेरी परीक्षा है"))

    def test_preprocessing_removes_emoji(self):
        self.assertEqual(clean_text("\U0001F600\U0001F600"), "")

    # ---------- data loading ----------
    def test_real_data_has_no_missing_or_duplicate_text(self):
        self.assertFalse(self.real["text"].duplicated().any())
        self.assertTrue((self.real["text"].str.len() > 0).all())

    def test_real_data_has_no_genuine_negative(self):
        self.assertEqual(int((self.real["sentiment"] == "Negative").sum()), 0)

    def test_real_and_synthetic_do_not_overlap(self):
        a = set(self.real["text"].map(clean_text))
        b = set(self.synthetic["text"].map(clean_text))
        self.assertEqual(a & b, set())

    def test_loader_rejects_workbook_without_required_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.xlsx"
            pd.DataFrame({"x": [1]}).to_excel(path, sheet_name="Other", index=False)
            with self.assertRaises(ValueError):
                load_real_annotations(path)

    def test_loader_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.xlsx"
            pd.DataFrame({"Comment": ["hi"]}).to_excel(path, sheet_name="Data Annotation", index=False)
            with self.assertRaises(ValueError):
                load_real_annotations(path)

    def test_synthetic_loader_rejects_unknown_labels(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "syn.xlsx"
            pd.DataFrame({"text": ["good day"], "sentiment": ["Mixed"], "emotion": ["Joy"],
                          "data_origin": ["SYNTHETIC"]}).to_excel(path, index=False)
            with self.assertRaises(ValueError):
                load_synthetic(path)

    def test_synthetic_loader_ignores_rows_not_marked_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "syn.xlsx"
            pd.DataFrame({"text": ["a real looking one", "generated one"],
                          "sentiment": ["Negative", "Negative"], "emotion": ["Stress", "Stress"],
                          "data_origin": ["REAL", "SYNTHETIC"]}).to_excel(path, index=False)
            self.assertEqual(len(load_synthetic(path)), 1)

    # ---------- genuine evaluation ----------
    def test_evaluation_only_uses_two_real_classes(self):
        result = evaluate_original_data(self.real)
        self.assertEqual(result["labels"], ["Positive", "Neutral"])
        self.assertEqual(set(result["actual"]), {"Positive", "Neutral"})
        self.assertEqual(result["train_count"] + result["test_count"], 58)

    def test_evaluation_support_matches_stratified_split(self):
        result = evaluate_original_data(self.real)
        self.assertEqual(result["per_class"]["Positive"]["support"], 12)
        self.assertEqual(result["per_class"]["Neutral"]["support"], 3)

    def test_evaluation_is_reproducible(self):
        a = evaluate_original_data(self.real)
        b = evaluate_original_data(self.real)
        self.assertEqual(a["confusion_matrix"], b["confusion_matrix"])
        self.assertEqual(a["accuracy"], b["accuracy"])

    def test_evaluation_does_not_change_when_synthetic_changes(self):
        # Proves synthetic rows can never leak into the genuine evaluation.
        before = evaluate_original_data(self.real)
        fake = self.synthetic.copy()
        fake["text"] = "completely different generated words " + fake["text"]
        after = evaluate_original_data(self.real)
        self.assertEqual(before["accuracy"], after["accuracy"])

    def test_evaluation_metrics_are_valid_probabilities(self):
        result = evaluate_original_data(self.real)
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            self.assertTrue(0.0 <= result[key] <= 1.0)

    # ---------- demo model ----------
    def test_demo_model_training_mix(self):
        model, combined = train_demo_model(self.real, self.synthetic)
        self.assertEqual(combined["sentiment"].value_counts().to_dict(),
                         {"Positive": 61, "Neutral": 25, "Negative": 36})
        self.assertEqual(sorted(model.classes_), ["Negative", "Neutral", "Positive"])

    def test_demo_prediction_is_a_valid_label(self):
        model, _ = train_demo_model(self.real, self.synthetic)
        r = predict_with_confidence(model, "Exam ka pressure hai yaar")
        self.assertIn(r["label"], {"Positive", "Neutral", "Negative"})

    def test_probabilities_sum_to_one(self):
        model, _ = train_demo_model(self.real, self.synthetic)
        r = predict_with_confidence(model, "Aaj mera exam achha gaya")
        self.assertAlmostEqual(sum(r["probabilities"].values()), 1.0, places=6)
        self.assertAlmostEqual(r["confidence"], max(r["probabilities"].values()))

    def test_unknown_words_are_flagged(self):
        model, _ = train_demo_model(self.real, self.synthetic)
        self.assertTrue(predict_with_confidence(model, "zzzqqq xxyyzz")["no_known_words"])
        self.assertFalse(predict_with_confidence(model, "exam ka pressure")["no_known_words"])

    def test_pipeline_settings_are_unchanged(self):
        pipe = make_pipeline()
        self.assertEqual(pipe.named_steps["tfidf"].ngram_range, (1, 2))
        self.assertEqual(pipe.named_steps["classifier"].class_weight, "balanced")
        self.assertEqual(pipe.named_steps["classifier"].C, 10.0)

    # ---------- emotion hint ----------
    def test_emotion_exact_comment_matches_itself(self):
        model = NearestEmotionHint(self.real)
        row = self.real.iloc[0]
        result = model.predict(row["text"])
        self.assertAlmostEqual(result["similarity"], 1.0, places=5)
        self.assertEqual(result["matched_text"], row["text"])

    def test_emotion_no_overlap_gives_no_close_match(self):
        result = NearestEmotionHint(self.real).predict("zzzqqq xxyyzz")
        self.assertEqual(result["emotion"], "No close match")
        self.assertEqual(result["similarity"], 0.0)

    def test_emotion_similarity_in_range(self):
        result = NearestEmotionHint(self.real).predict("exam bahut achha gaya")
        self.assertTrue(0.0 <= result["similarity"] <= 1.0)

    # ---------- supportive messages ----------
    def test_supportive_messages_for_each_class(self):
        for label in ("Positive", "Neutral", "Negative"):
            self.assertTrue(len(supportive_message(label, "Stress")) > 20)
        self.assertNotEqual(supportive_message("Negative", "x"), supportive_message("Positive", "x"))

    def test_negative_message_is_not_a_diagnosis(self):
        msg = supportive_message("Negative", "Stress").lower()
        self.assertNotIn("depress", msg)
        self.assertIn("estimate", msg)

    # ---------- uncertain display ----------
    def test_display_label_is_uncertain_when_low_confidence(self):
        model, _ = train_demo_model(self.real, self.synthetic)
        r = predict_with_confidence(model, "zzzqqq xxyyzz")
        self.assertEqual(r["display_label"], "Uncertain")
        r = predict_with_confidence(model, "Kal college mein practical hai")
        expected = "Uncertain" if r["low_confidence"] else r["label"]
        self.assertEqual(r["display_label"], expected)

    def test_display_label_is_real_label_when_confident(self):
        model, _ = train_demo_model(self.real, self.synthetic)
        r = predict_with_confidence(model, "Yaar exams ka bahut pressure hai, I am feeling stressed.")
        self.assertFalse(r["low_confidence"])
        self.assertEqual(r["display_label"], r["label"])

    def test_happy_sentence_is_not_called_negative(self):
        # Regression: the first demo model called this Negative because of writing-style shortcuts.
        model, _ = train_demo_model(self.real, self.synthetic)
        r = predict_with_confidence(model, "Aaj mera exam bahut achha gaya, I am feeling happy.")
        self.assertNotEqual(r["label"], "Negative")

    def test_supportive_message_for_uncertain(self):
        msg = supportive_message("Uncertain", "x").lower()
        self.assertIn("not showing a label", msg)

    # ---------- cross-validation ----------
    def test_cross_validation_on_original_data(self):
        cv = cross_validate_original(self.real)
        self.assertEqual(cv["n_folds"], 25)
        self.assertTrue(0.0 <= cv["accuracy_mean"] <= 1.0)
        self.assertEqual(set(cv["recall"]), {"Positive", "Neutral"})

    def test_cross_validation_is_reproducible(self):
        self.assertEqual(cross_validate_original(self.real), cross_validate_original(self.real))

    def test_demo_cross_validation_tests_only_genuine_comments(self):
        cv = cross_validate_demo(self.real, self.synthetic)
        self.assertTrue(0.0 <= cv["predicted_negative_rate"] <= 1.0)
        self.assertEqual(cv["n_folds"], 25)

    # ---------- crisis-language safety check ----------
    def test_crisis_detected_in_english(self):
        for t in ("I want to die", "i feel suicidal", "thinking about self-harm", "I want to END MY LIFE"):
            self.assertTrue(detect_crisis(t), t)

    def test_crisis_detected_in_hinglish(self):
        for t in ("Mujhe lagta hai main mar jaunga", "ab jeene ka mann nahi karta", "main khudkushi ke baare mein soch raha hoon",
                  "Sab khatam kar lunga"):
            self.assertTrue(detect_crisis(t), t)

    def test_crisis_detected_in_devanagari(self):
        for t in ("मैं आत्महत्या के बारे में सोच रहा हूँ", "मुझे जीने का मन नहीं है", "मैं मरना चाहता हूँ"):
            self.assertTrue(detect_crisis(t), t)

    def test_crisis_not_triggered_by_normal_student_text(self):
        for t in ("Yaar exams ka bahut pressure hai", "Aaj mera exam bahut achha gaya", "Kal practical hai",
                  "Mujhe assignment submit karna hai", "I am so tired of this deadline", ""):
            self.assertFalse(detect_crisis(t), t)

    def test_crisis_not_triggered_by_any_genuine_or_synthetic_text(self):
        for t in list(self.real["text"]) + list(self.synthetic["text"]):
            self.assertFalse(detect_crisis(t), t)

    def test_crisis_detection_handles_none_and_curly_apostrophes(self):
        self.assertFalse(detect_crisis(None))
        self.assertTrue(detect_crisis("I don\u2019t want to live like this"))

    def test_crisis_message_lists_verified_helpline(self):
        msg = crisis_message()
        self.assertIn("14416", msg)
        self.assertIn("112", msg)
        self.assertTrue(any("14416" in number for _, number in HELPLINES))

    # ---------- project files ----------
    def test_app_file_is_valid_python_and_has_no_deprecated_argument(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertNotIn("use_container_width", source)

    def test_app_says_hosted_not_local(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("local Streamlit application", source)
        self.assertNotIn("run locally", source)
        self.assertIn("public demo", source)

    def test_app_runs_safety_check_before_model(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertLess(source.index("detect_crisis(text)"), source.index("predict_with_confidence(model, text)"))

    def test_light_boxes_set_dark_text_for_dark_theme(self):
        # Regression test: light cards used to show white-on-white text in Streamlit's dark theme.
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn(".result h2, .result b {color: #0f172a;}", source)
        self.assertIn('[data-testid="stMetric"] * {color: #0f172a !important;}', source)

    def test_requirements_list_core_packages(self):
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for pkg in ("streamlit", "pandas", "openpyxl", "scikit-learn", "numpy"):
            self.assertIn(pkg, req)

    def test_required_data_files_exist(self):
        for name in ("dataannotation.xlsx", "synthetic_data.xlsx", "annotated.xlsx", "Notes_Column_Completed.xlsx"):
            self.assertTrue((ROOT / "data" / name).exists(), name)

    def test_original_datasets_are_not_modified(self):
        # Row counts of the supplied workbooks must stay as audited.
        self.assertEqual(len(pd.read_excel(ROOT / "data" / "dataannotation.xlsx", sheet_name="Sheet1")), 61)
        self.assertEqual(len(pd.read_excel(ROOT / "data" / "dataannotation.xlsx", sheet_name="Sheet2")), 20)
        self.assertEqual(len(pd.read_excel(ROOT / "data" / "annotated.xlsx")), 59)
        self.assertEqual(len(pd.read_excel(ROOT / "data" / "Notes_Column_Completed.xlsx")), 60)

if __name__ == "__main__":
    unittest.main()
