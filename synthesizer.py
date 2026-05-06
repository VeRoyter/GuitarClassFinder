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

DATASET_SIZE = 10000
NOISE_FRACTION = 0.05  # 5% шума
OUTPUT_FILE = "guitars_dataset.csv"
RANDOM_SEED = 42


def load_knowledge(session: Session) -> dict:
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

    knowledge: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    all_values: dict[str, set[str]] = defaultdict(set)

    for class_name, property_name, allowed_value in rows:
        knowledge[class_name][property_name].append(allowed_value)
        all_values[property_name].add(allowed_value)

    knowledge = {k: dict(v) for k, v in knowledge.items()}
    all_values = {k: list(v) for k, v in all_values.items()}

    return knowledge, all_values


def generate_clean_dataset(
    knowledge: dict, size: int, rng: random.Random
) -> pd.DataFrame:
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

    feature_cols = [c for c in df.columns if c != "guitar_class"]
    n_rows = len(df)
    n_cells = n_rows * len(feature_cols)
    n_noise = int(n_cells * fraction)

    # Дополнительные аномальные значения, которых нет в БД
    exotic_values = [
        "12", "акустический", "полый", "карбон", "неизвестный",
        "piezo_active", "классический", "нейлон", "10", "титан",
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

        if rng.random() < 0.7:
            other_values = set()
            for cls, props in knowledge.items():
                if cls != guitar_class and col in props:
                    other_values.update(props[col])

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
    print("=" * 60)
    print("  SYNTHESIZER.PY -- Генерация синтетического датасета")
    print("=" * 60)

    rng = random.Random(RANDOM_SEED)

    init_db()

    session = SessionLocal()
    try:
        knowledge, all_values = load_knowledge(session)

        class_names = list(knowledge.keys())
        all_props = sorted({p for props in knowledge.values() for p in props})

        print(f"\n[OK] Загружено классов: {len(class_names)}")
        for cls in class_names:
            props = knowledge[cls]
            total_vals = sum(len(v) for v in props.values())
            print(f"  - {cls}: {len(props)} свойств, {total_vals} значений")

        print(f"\n[OK] Всего уникальных свойств (колонок): {len(all_props)}")
        print(f"  Колонки: {all_props}")

        # 2. Генерация чистого датасета
        print(f"\n[...] Генерация {DATASET_SIZE} строк чистых данных...")
        df = generate_clean_dataset(knowledge, DATASET_SIZE, rng)
        print(f"[OK] Чистый датасет сгенерирован: {df.shape}")

        # 3. Внедрение шума
        print(f"\n[...] Внедрение ~{NOISE_FRACTION*100:.0f}% шума...")
        noise_count = inject_noise(df, all_values, knowledge, NOISE_FRACTION, rng)
        total_cells = DATASET_SIZE * len(all_props)
        actual_pct = noise_count / total_cells * 100
        print(f"[OK] Внесено аномалий: {noise_count} из {total_cells} ячеек ({actual_pct:.1f}%)")

        # 4. Экспорт в CSV
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\n[OK] Датасет сохранен: {OUTPUT_FILE}")

        # 5. Статистика
        print("\n" + "=" * 60)
        print("  РАСПРЕДЕЛЕНИЕ КЛАССОВ")
        print("=" * 60)
        class_dist = df["guitar_class"].value_counts()
        for cls_name, count in class_dist.items():
            pct = count / len(df) * 100
            print(f"  {cls_name}: {count} ({pct:.1f}%)")

        print("\n" + "=" * 60)
        print("  ПЕРВЫЕ 5 СТРОК ДАТАСЕТА")
        print("=" * 60)
        # Выводим таблицу без обрезания колонок
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 200)
        print(df.head().to_string(index=False))

        print("\n" + "=" * 60)
        print(f"  ГОТОВО! Файл: {OUTPUT_FILE} | Строк: {len(df)}")
        print("=" * 60)

    except Exception as e:
        print(f"[FAIL] Ошибка: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()