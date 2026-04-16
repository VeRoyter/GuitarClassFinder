"""
seed.py — Скрипт идемпотентного наполнения БД базовыми знаниями.

Запуск:
    python seed.py

При каждом запуске:
  1. Создаёт таблицы (если не существуют).
  2. Очищает все таблицы в безопасном порядке (дочерние → родительские).
  3. Заполняет БД данными для двух классов: Электрогитара и Бас-гитара.
"""

from database import SessionLocal, init_db
from models import (
    GuitarClass,
    PossibleValue,
    Property,
    PropertyForGuitar,
    ValueForGuitar,
)

# ---------------------------------------------------------------------------
# Справочник знаний для сидирования
# ---------------------------------------------------------------------------
# Формат: { "Название класса": { "Свойство": ["значение1", "значение2", …] } }
KNOWLEDGE_BASE: dict[str, dict[str, list[str]]] = {
    "Электрогитара": {
        "Тип корпуса": ["электрический"],
        "Конструкция корпуса": ["цельный"],
        "Количество струн": ["6", "7", "8"],
        "Материал корпуса": ["ольха", "ясень", "красное дерево", "липа"],
        "Тип звукоснимателей": ["сингл", "хамбакер"],
        "Форма грифа": ["вестерн"],
        "Вид струн": ["металл"],
    },
    "Бас-гитара": {
        "Тип корпуса": ["электрический"],
        "Конструкция корпуса": ["цельный"],
        "Количество струн": ["4", "5", "6"],
        "Материал корпуса": ["ольха", "ясень", "красное дерево", "липа"],
        "Тип звукоснимателей": ["сингл", "хамбакер", "пьезо"],
        "Форма грифа": ["бас"],
        "Вид струн": ["басовые"],
    },
}


def clear_database(session) -> None:
    """Очищает все таблицы в порядке, безопасном для FK-ограничений."""
    # Порядок удаления: от дочерних к родительским
    session.query(ValueForGuitar).delete()
    session.query(PropertyForGuitar).delete()
    session.query(PossibleValue).delete()
    session.query(GuitarClass).delete()
    session.query(Property).delete()
    session.commit()
    print("[OK] База очищена -- все таблицы пусты.")


def collect_all_possible_values() -> dict[str, set[str]]:
    """Собирает глобальный справочник всех уникальных значений по свойствам."""
    all_values: dict[str, set[str]] = {}
    for _class_name, properties in KNOWLEDGE_BASE.items():
        for prop_name, values in properties.items():
            all_values.setdefault(prop_name, set()).update(values)
    return all_values


def seed_database(session) -> None:
    """Наполняет БД знаниями из KNOWLEDGE_BASE."""

    # ------------------------------------------------------------------
    # 1. Создаём свойства (Property) и их глобальные допустимые значения
    # ------------------------------------------------------------------
    all_possible = collect_all_possible_values()
    property_objects: dict[str, Property] = {}

    for prop_name, values in all_possible.items():
        prop = Property(name=prop_name)
        session.add(prop)
        session.flush()  # получаем property_id

        for val in sorted(values):
            pv = PossibleValue(property_id=prop.property_id, value=val)
            session.add(pv)

        property_objects[prop_name] = prop
        print(f"  [+] Свойство: '{prop_name}' -- допустимые значения: {sorted(values)}")

    session.flush()
    print(f"[OK] Создано свойств: {len(property_objects)}")

    # ------------------------------------------------------------------
    # 2. Создаём классы гитар и связываем со свойствами и значениями
    # ------------------------------------------------------------------
    for class_name, properties in KNOWLEDGE_BASE.items():
        guitar = GuitarClass(name=class_name)
        session.add(guitar)
        session.flush()  # получаем guitar_id

        for prop_name, values in properties.items():
            prop = property_objects[prop_name]

            # Связь «Класс ↔ Свойство»
            pfg = PropertyForGuitar(
                guitar_id=guitar.guitar_id,
                property_id=prop.property_id,
            )
            session.add(pfg)
            session.flush()  # получаем property_for_guitar_id

            # Допустимые значения этого свойства для данного класса
            for val in values:
                vfg = ValueForGuitar(
                    property_for_guitar_id=pfg.property_for_guitar_id,
                    value=val,
                )
                session.add(vfg)

        print(f"  [+] Класс: '{class_name}' -- свойств: {len(properties)}")

    session.commit()
    print("[OK] Сидирование завершено успешно.")


def print_summary(session) -> None:
    """Выводит краткую статистику по содержимому БД."""
    classes = session.query(GuitarClass).count()
    props = session.query(Property).count()
    poss_vals = session.query(PossibleValue).count()
    pfg = session.query(PropertyForGuitar).count()
    vfg = session.query(ValueForGuitar).count()

    print("\n" + "=" * 50)
    print("  СТАТИСТИКА БАЗЫ ДАННЫХ")
    print("=" * 50)
    print(f"  Классов гитар:            {classes}")
    print(f"  Свойств:                  {props}")
    print(f"  Глобальных значений:      {poss_vals}")
    print(f"  Связей класс-свойство:    {pfg}")
    print(f"  Значений для классов:     {vfg}")
    print("=" * 50)


def main() -> None:
    """Точка входа: инициализация БД → очистка → наполнение → отчёт."""
    print("=" * 50)
    print("  SEED.PY — Наполнение базы знаний")
    print("=" * 50)

    # Создаём таблицы (если ещё не существуют)
    init_db()
    print("[OK] Таблицы созданы / уже существуют.")

    session = SessionLocal()
    try:
        clear_database(session)
        seed_database(session)
        print_summary(session)
    except Exception as e:
        session.rollback()
        print(f"[FAIL] Ошибка при сидировании: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
