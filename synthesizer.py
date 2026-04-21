"""
synthesizer.py -- Generator sinteticheskogo dataseta dlya obucheniya ML-modeli.

Zapusk:
    python synthesizer.py

Algoritm:
  1. Dinamicheski schityvaet klassy gitar i ikh razreshyonnye znacheniya iz SQLite.
  2. Generiruet 2000 strok "chistykh" dannykh (znacheniya strogo iz BD).
  3. Vnedryaet ~5% shuma (anomal'nye znacheniya).
  4. Sokhranjaet rezultat v guitars_dataset.csv.
"""

import random
from collections import defaultdict

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import SessionLocal, init_db
from models import (
    GuitarClass,
    Property,
    PropertyForGuitar,
    ValueForGuitar,
)

# ---------------------------------------------------------------------------
# Konfiguraciya
# ---------------------------------------------------------------------------
DATASET_SIZE = 5000
NOISE_FRACTION = 0.05  # 5% shuma
OUTPUT_FILE = "guitars_dataset.csv"
RANDOM_SEED = 42


def load_knowledge(session: Session) -> dict:
    """
    Dinamicheski zagruzhaet iz BD strukturu:
    {
        "Elektrogitara": {
            "Tip korpusa": ["elektricheskij"],
            "Kolichestvo strun": ["6", "7", "8"],
            ...
        },
        "Bas-gitara": { ... }
    }

    A takzhe sobiraet global'nyj slovar' vsekh unikal'nykh znachenij
    po kazhdomu svojstvu (dlya generacii shuma).
    """
    # Zapros: GuitarClass -> PropertyForGuitar -> Property, ValueForGuitar
    stmt = (
        select(
            GuitarClass.name.label("class_name"),
            Property.name.label("property_name"),
            ValueForGuitar.value.label("allowed_value"),
        )
        .join(PropertyForGuitar, GuitarClass.guitar_id == PropertyForGuitar.guitar_id)
        .join(Property, PropertyForGuitar.property_id == Property.property_id)
        .join(
            ValueForGuitar,
            PropertyForGuitar.property_for_guitar_id
            == ValueForGuitar.property_for_guitar_id,
        )
    )

    rows = session.execute(stmt).all()

    # Struktura znanij po klassam
    knowledge: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    # Global'nyj slovar' vsekh znachenij po svojstvam (dlya shuma)
    all_values: dict[str, set[str]] = defaultdict(set)

    for class_name, property_name, allowed_value in rows:
        knowledge[class_name][property_name].append(allowed_value)
        all_values[property_name].add(allowed_value)

    # Preobrazuem defaultdict -> obychnyj dict
    knowledge = {k: dict(v) for k, v in knowledge.items()}
    all_values = {k: list(v) for k, v in all_values.items()}

    return knowledge, all_values


def generate_clean_dataset(
    knowledge: dict, size: int, rng: random.Random
) -> pd.DataFrame:
    """
    Generiruet DataFrame iz 'chistykh' dannykh:
    dlya kazhdoj stroki vybiraeetsya sluchajnyj klass,
    zatem dlya kazhdogo svojstva -- sluchajnoe razreshyonnoe znachenie.
    """
    class_names = list(knowledge.keys())
    property_names = sorted(
        {prop for props in knowledge.values() for prop in props}
    )

    records: list[dict[str, str]] = []

    for _ in range(size):
        guitar_class = rng.choice(class_names)
        row: dict[str, str] = {"guitar_class": guitar_class}

        for prop in property_names:
            allowed = knowledge[guitar_class].get(prop)
            if allowed:
                row[prop] = rng.choice(allowed)
            else:
                row[prop] = "N/A"

        records.append(row)

    return pd.DataFrame(records)


def inject_noise(
    df: pd.DataFrame,
    all_values: dict[str, list[str]],
    knowledge: dict,
    fraction: float,
    rng: random.Random,
) -> int:
    """
    Vnedryaet shum v ~fraction dolyu yacheek dataseta.

    Strategii shuma:
      1. Podstanovka znacheniya iz drugogo klassa (naprimer, bas-gitare -- 8 strun).
      2. Podstanovka polnost'yu sluchajnogo znacheniya ("neizvestnyj_material").

    Vozvrashchaet kolichestvo vnesyonnykh izmenenij.
    """
    feature_cols = [c for c in df.columns if c != "guitar_class"]
    n_rows = len(df)
    n_cells = n_rows * len(feature_cols)
    n_noise = int(n_cells * fraction)

    # Dopolnitel'nye anomal'nye znacheniya, kotorykh net v BD
    exotic_values = [
        "12", "akusticheskij", "poluyj", "karbon", "neizvestnyj",
        "piezo_active", "klassicheskij", "nejlon", "10", "titan",
    ]

    noise_count = 0
    cells_modified: set[tuple[int, str]] = set()

    while noise_count < n_noise:
        row_idx = rng.randint(0, n_rows - 1)
        col = rng.choice(feature_cols)

        if (row_idx, col) in cells_modified:
            continue

        guitar_class = df.at[row_idx, "guitar_class"]
        current_val = df.at[row_idx, col]

        # Strategiya: 70% -- znachenie iz drugogo klassa, 30% -- ekzoticheskoe
        if rng.random() < 0.7:
            # Sobirayem znacheniya etogo svojstva iz DRUGIKH klassov
            other_values = set()
            for cls, props in knowledge.items():
                if cls != guitar_class and col in props:
                    other_values.update(props[col])

            # Ubirayem znacheniya, kotorye i tak razresheny dlya tekushchego klassa
            allowed_for_current = set(knowledge.get(guitar_class, {}).get(col, []))
            candidates = list(other_values - allowed_for_current)

            if candidates:
                new_val = rng.choice(candidates)
            else:
                new_val = rng.choice(exotic_values)
        else:
            new_val = rng.choice(exotic_values)

        if new_val != current_val:
            df.at[row_idx, col] = new_val
            cells_modified.add((row_idx, col))
            noise_count += 1

    return noise_count


def main() -> None:
    """Tochka vkhoda: zagruzka znanij -> generaciya -> shum -> eksport."""
    print("=" * 60)
    print("  SYNTHESIZER.PY -- Generaciya sinteticheskogo dataseta")
    print("=" * 60)

    rng = random.Random(RANDOM_SEED)

    # Inicializaciya BD (tablicy dolzhny sushchestvovat')
    init_db()

    session = SessionLocal()
    try:
        # 1. Dinamicheskoe chtenie znanij iz BD
        knowledge, all_values = load_knowledge(session)

        class_names = list(knowledge.keys())
        all_props = sorted({p for props in knowledge.values() for p in props})

        print(f"\n[OK] Zagruzheno klassov: {len(class_names)}")
        for cls in class_names:
            props = knowledge[cls]
            total_vals = sum(len(v) for v in props.values())
            print(f"  - {cls}: {len(props)} svojstv, {total_vals} znachenij")

        print(f"\n[OK] Vsego unikal'nykh svojstv (kolonok): {len(all_props)}")
        print(f"  Kolonki: {all_props}")

        # 2. Generaciya chistogo dataseta
        print(f"\n[...] Generaciya {DATASET_SIZE} strok chistykh dannykh...")
        df = generate_clean_dataset(knowledge, DATASET_SIZE, rng)
        print(f"[OK] Chistyj dataset sgenerirovan: {df.shape}")

        # 3. Vnedreniye shuma
        print(f"\n[...] Vnedreniye ~{NOISE_FRACTION*100:.0f}% shuma...")
        noise_count = inject_noise(df, all_values, knowledge, NOISE_FRACTION, rng)
        total_cells = DATASET_SIZE * len(all_props)
        actual_pct = noise_count / total_cells * 100
        print(f"[OK] Vneseno anomalij: {noise_count} iz {total_cells} yacheek ({actual_pct:.1f}%)")

        # 4. Eksport v CSV
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\n[OK] Dataset sokhranyon: {OUTPUT_FILE}")

        # 5. Statistika
        print("\n" + "=" * 60)
        print("  RASPREDELENIYE KLASSOV")
        print("=" * 60)
        class_dist = df["guitar_class"].value_counts()
        for cls_name, count in class_dist.items():
            pct = count / len(df) * 100
            print(f"  {cls_name}: {count} ({pct:.1f}%)")

        print("\n" + "=" * 60)
        print("  PERVYE 5 STROK DATASETA")
        print("=" * 60)
        # Vyvodim tablitsu bez obrezaniya kolonok
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 200)
        print(df.head().to_string(index=False))

        print("\n" + "=" * 60)
        print(f"  GOTOVO! Fajl: {OUTPUT_FILE} | Strok: {len(df)}")
        print("=" * 60)

    except Exception as e:
        print(f"[FAIL] Oshibka: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
