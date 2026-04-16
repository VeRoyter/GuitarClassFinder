"""
test_ml_solver.py -- Testovyj skript dlya proverki inferece obuchennogo Random Forest.
"""

from ml_solver import MLClassifier

def print_result(title: str, input_props: dict, result: dict):
    print("=" * 60)
    print(f"  TEST: {title}")
    print("=" * 60)
    print("Vvodnye parametry:")
    for key, val in input_props.items():
        print(f"  - {key}: {val}")
    
    print("\nRezultat raboty ML-modeli:")
    print(f"  [>] Klass: {result['predicted_class']}")
    print(f"  [>] Uverennost (Confidence): {result['confidence_percent']}%")
    print("\nVse veroyatnosti:")
    for cls_name, prob in result['all_probabilities'].items():
        print(f"  - {cls_name}: {prob}%")
    print()


def main():
    print("Inicilizaciya MLClassifier...")
    classifier = MLClassifier()
    print("[OK] Model i komponenty uspeshno zagruzheny.\n")

    # TEST 1: Polnaya chetkaya Elektrogitara
    test_electric_ru = {
        "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u044d\u043b\u0435\u043a\u0442\u0440\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
        "\u041a\u043e\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0446\u0435\u043b\u044c\u043d\u044b\u0439",
        "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "6",
        "\u041c\u0430\u0442\u0435\u0440\u0438\u0430\u043b \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u043e\u043b\u044c\u0445\u0430",
        "\u0422\u0438\u043f \u0437\u0432\u0443\u043a\u043e\u0441\u043d\u0438\u043c\u0430\u0442\u0435\u043b\u0435\u0439": "\u0445\u0430\u043c\u0431\u0430\u043a\u0435\u0440",
        "\u0424\u043e\u0440\u043c\u0430 \u0433\u0440\u0438\u0444\u0430": "\u0432\u0435\u0441\u0442\u0435\u0440\u043d",
        "\u0412\u0438\u0434 \u0441\u0442\u0440\u0443\u043d": "\u043c\u0435\u0442\u0430\u043b\u043b",
    }
    
    res1 = classifier.predict(test_electric_ru)
    print_result("Polnyj nabor svojstv (Tipichnaya Elektrogitara)", test_electric_ru, res1)


    # TEST 2: Chastichnye dannye, kharakternye dlya bas-gitary
    test_partial_bass = {
        "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "4",
        "\u0424\u043e\u0440\u043c\u0430 \u0433\u0440\u0438\u0444\u0430": "\u0431\u0430\u0441",
    }
    
    res2 = classifier.predict(test_partial_bass)
    print_result("Nepolnyj nabor svojstv (Yavnye priznaki basa)", test_partial_bass, res2)


    # TEST 3: Ekzoticheskie/Nevizvestnye znacheniya (Zashchita ot polomki)
    test_unknown = {
        "\u0422\u0438\u043f \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u0430\u043a\u0443\u0441\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439",
        "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e \u0441\u0442\u0440\u0443\u043d": "12",
        "\u041c\u0430\u0442\u0435\u0440\u0438\u0430\u043b \u043a\u043e\u0440\u043f\u0443\u0441\u0430": "\u043a\u0430\u0440\u0431\u043e\u043d",
    }
    
    res3 = classifier.predict(test_unknown)
    print_result("Anomalii/Neizvestnyye dannyye (Otsutstviye realnykh matchyey)", test_unknown, res3)

if __name__ == "__main__":
    main()
