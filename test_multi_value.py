"""Tests for multi_value: other values for the same question, quoted from the documents."""
import multi_value as mv


def hit(text, page=1, source="Report.pdf", kind="text"):
    return {"text": f"[{source} | page {page} | Results] {text}", "meta": {"source": source, "page": page, "type": kind}}


RESULTS = hit("The custom CNN achieved a higher accuracy 96% compared to ResNet-50 90% for the binary classification "
              "task. For the multi-class classification, the results of the models were quite similar with their "
              "accuracies being 84.1% and 79.78% respectively.", page=3)
SUMMARY = hit("In the multiclass classification setting, both models achieved similar overall accuracies "
              "(ResNet50: 79.78%, Custom CNN: 84.1%).", page=56)
LITERATURE = hit("Several studies have used deeper networks. For instance, studies [13 and 41] employed ResNet-50 and "
                 "ResNet-101. They achieved accuracies above 92% on the APTOS and XHO datasets.", page=16)


def test_missing_second_value_is_found():
    found = mv.also_found("What was the accuracy achieved by the resnet models?",
                          "ResNet-50 achieved an accuracy of 90% for binary classification.", [RESULTS, SUMMARY])
    assert found and "79.78%" in found[0][0]


def test_repeated_values_are_shown_once():
    found = mv.also_found("What was the accuracy achieved by the resnet models?",
                          "ResNet-50 achieved 90% (binary).", [RESULTS, SUMMARY, SUMMARY])
    assert len(found) == 1


def test_complete_answer_gets_nothing():
    a = "ResNet-50 achieved 90% (binary) and 79.78% (multiclass); the custom CNN 96% and 84.1%."
    assert mv.also_found("What was the accuracy achieved by the resnet models?", a, [RESULTS, SUMMARY]) == []


def test_other_studies_are_not_offered():
    assert mv.also_found("What accuracy did the ResNet models achieve?", "ResNet-50 achieved 90%.", [LITERATURE]) == []


def test_other_studies_are_offered_when_asked():
    assert mv.also_found("What accuracy did other studies achieve with ResNet models?", "90%.", [LITERATURE])


def test_named_condition_excludes_other_conditions():
    q = "What was the binary accuracy of the custom CNN model?"
    found = mv.also_found(q, "The custom CNN reached 96% accuracy.", [SUMMARY])
    assert found == []                       # the multiclass sentence is about another setting


def test_tables_are_left_to_the_table_checks():
    row = hit("Grade: Grade 3; Tuition: 4500; Activity Fee: 350; Total per Term: 5050", kind="table_row")
    assert mv.also_found("What is the activity fee for Grade 3?", "It is 350.", [row]) == []
    untyped = {"text": "Grade: Grade 3; Tuition: 4500; Activity Fee: 350", "meta": {"source": "x", "page": 1}}
    assert mv.also_found("What is the activity fee for Grade 3?", "It is 350.", [untyped]) == []


def test_clause_section_years_and_names_are_not_values():
    s = hit("Zinc plated bolts shall have a minimum coating thickness of 12 micrometres, measured to HIP-STD-205 "
            "clause 6.3. 5.1.2.4 Bolts tested in 2019 used M12 samples.")
    assert mv.also_found("What is the minimum zinc coating thickness for bolts?", "12 micrometres.", [s]) == []


def test_graph_axis_text_is_ignored():
    s = hit("Figure 19 ResNet-50 final accuracy graph Accuracy 0.90 0.85 0.80 0.75 0.70 0.65 0.60 0.55 Loss 0.6 0.5")
    assert mv.also_found("What was the final accuracy of the ResNet model?", "About 90%.", [s]) == []


def test_unrelated_sentence_is_ignored():
    s = hit("The dataset contained 3662 images split into training and test sets.")
    assert mv.also_found("What was the accuracy achieved by the resnet models?", "90%.", [s]) == []


def test_mid_sentence_start_is_marked():
    s = hit("tom CNN achieved 96% while ResNet models achieved an accuracy of 90% and 79.78% overall.")
    found = mv.also_found("What accuracy did the ResNet models achieve?", "90%.", [s])
    assert found and found[0][0].startswith("…")


def test_answer_without_a_value_gets_nothing():
    s = hit("Residual unbalance is limited by U=6GW/N; for rotors below 1000 rpm, G shall not exceed 2.5 mm/s.")
    assert mv.also_found("What is residual unbalance?", "Unbalance that remains after balancing.", [s]) == []


def test_degree_of_freedom_and_page_notes_are_not_values():
    s = hit("As for a 1-DOF development, keep the final test amplitudes from time compression no more than 3 dB above "
            "the maximum measured field data (printed page number 89 in the document).")
    assert mv.also_found("How far above the maximum measured field data may final test amplitudes from time "
                         "compression be?", "No more than 3 dB.", [s]) == []


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:             # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
