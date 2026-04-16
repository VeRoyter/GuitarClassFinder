"""
test_expert_solver.py -- Testovyj skript dlya proverki yadra ekspertnoj sistemy.

Zapusk:
    python test_expert_solver.py
"""

import sys

from expert_solver import ExpertSystemClassifier


def print_result(title: str, result: dict) -> None:
    """Vyvodit rezul'tat klassifikacii v konsoln."""
    print(f"\n{'=' * 60}")
    print(f"  TEST: {title}")
    print(f"{'=' * 60}")

    if result["suitable_classes"]:
        print(f"\n  [OK] Podkhodyashchie klassy: {result['suitable_classes']}")
    else:
        print("\n  [!!] Ni odin klass ne podoshyol!")

    if result["explanations"]:
        print(f"\n  Prichiny isklyucheniya ({len(result['explanations'])}):")
        for i, explanation in enumerate(result["explanations"], 1):
            print(f"    {i}. {explanation}")
    else:
        print("\n  Vse klassy podoshli, oprovergenij net.")

    print()


def main() -> None:
    print("=" * 60)
    print("  TEST EXPERT SOLVER -- Proverka yadra ES")
    print("=" * 60)

    with ExpertSystemClassifier() as classifier:
        # Vyvodim zagruzhennye klassy
        classes = classifier.get_available_classes()
        print(f"\n[OK] Zagruzheno klassov iz BD: {len(classes)}")
        for cls in classes:
            props = classifier.get_class_properties(cls)
            print(f"  - {cls}: {len(props)} svojstv")

        # ------------------------------------------------------------------
        # TEST 1: Tipichnaya Elektrogitara
        # ------------------------------------------------------------------
        test_electric = {
            "Tip korpusa": "elektricheskij",
            "Konstrukciya korpusa": "cel'nyj",
            "Kolichestvo strun": "6",
            "Material korpusa": "ol'kha",
            "Tip zvukosnimatelej": "khambaker",
            "Forma grifa": "vestern",
            "Vid strun": "metall",
        }

        # Oops -- nuzhno ispol'zovat' russkie nazvaniya iz BD!
        # Pereproverim -- v BD khranyatsya russkie nazvaniya
        test_electric_ru = {
            "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u044d\u043b\u0435\u043a\u0442\u0440\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
            "\u041a\u043e\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0446\u0435\u043b\u044c\u043d\u044b\u0439",
            "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "6",
            "\u041c\u0430\u0442\u0435\u0440\u0438\u0430\u043b \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u043e\u043b\u044c\u0445\u0430",
            "\u0422\u0438\u043f \u0437\u0432\u0443\u043a\u043e\u0441\u043d\u0438\u043c\u0430\u0442\u0435\u043b\u0435\u0439": "\u0445\u0430\u043c\u0431\u0430\u043a\u0435\u0440",
            "\u0424\u043e\u0440\u043c\u0430 \u0433\u0440\u0438\u0444\u0430": "\u0432\u0435\u0441\u0442\u0435\u0440\u043d",
            "\u0412\u0438\u0434 \u0441\u0442\u0440\u0443\u043d": "\u043c\u0435\u0442\u0430\u043b\u043b",
        }

        result1 = classifier.classify(test_electric_ru)
        print_result("Tipichnaya Elektrogitara (6 strun, khamb., vestern)", result1)

        # ------------------------------------------------------------------
        # TEST 2: Tipichnaya Bas-gitara
        # ------------------------------------------------------------------
        test_bass_ru = {
            "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u044d\u043b\u0435\u043a\u0442\u0440\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
            "\u041a\u043e\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0446\u0435\u043b\u044c\u043d\u044b\u0439",
            "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "4",
            "\u041c\u0430\u0442\u0435\u0440\u0438\u0430\u043b \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u044f\u0441\u0435\u043d\u044c",
            "\u0422\u0438\u043f \u0437\u0432\u0443\u043a\u043e\u0441\u043d\u0438\u043c\u0430\u0442\u0435\u043b\u0435\u0439": "\u043f\u044c\u0435\u0437\u043e",
            "\u0424\u043e\u0440\u043c\u0430 \u0433\u0440\u0438\u0444\u0430": "\u0431\u0430\u0441",
            "\u0412\u0438\u0434 \u0441\u0442\u0440\u0443\u043d": "\u0431\u0430\u0441\u043e\u0432\u044b\u0435",
        }

        result2 = classifier.classify(test_bass_ru)
        print_result("Tipichnaya Bas-gitara (4 struny, p'ezo, bas)", result2)

        # ------------------------------------------------------------------
        # TEST 3: Neodnoznachnyj sluchaj (6 strun, khamb., cel'nyj --
        # podkhodit i Elektro i Bas)
        # ------------------------------------------------------------------
        test_ambiguous_ru = {
            "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u044d\u043b\u0435\u043a\u0442\u0440\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
            "\u041a\u043e\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0446\u0435\u043b\u044c\u043d\u044b\u0439",
            "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "6",
            "\u041c\u0430\u0442\u0435\u0440\u0438\u0430\u043b \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u043e\u043b\u044c\u0445\u0430",
            "\u0422\u0438\u043f \u0437\u0432\u0443\u043a\u043e\u0441\u043d\u0438\u043c\u0430\u0442\u0435\u043b\u0435\u0439": "\u0445\u0430\u043c\u0431\u0430\u043a\u0435\u0440",
        }

        result3 = classifier.classify(test_ambiguous_ru)
        print_result("Neodnoznachnyj (6 strun, khamb. -- bez grifa i strun)", result3)

        # ------------------------------------------------------------------
        # TEST 4: Neizvestnaya gitara (12 strun -- net v BD)
        # ------------------------------------------------------------------
        test_unknown_ru = {
            "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0430\u043a\u0443\u0441\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
            "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "12",
        }

        result4 = classifier.classify(test_unknown_ru)
        print_result("Neizvestnaya gitara (akusticheskij, 12 strun)", result4)

    print("=" * 60)
    print("  VSE TESTY ZAVERSHENY")
    print("=" * 60)


if __name__ == "__main__":
    main()
