"""
expert_solver.py -- Ядро экспертной системы: классификация гитар
методом опровержения гипотез.

Алгоритм:
  1. Загружает все классы гитар и их разрешённые значения из БД.
  2. Все классы -- начальные гипотезы.
  3. Для каждого класса проверяет: совпадают ли введённые
     значения свойств с разрешёнными в БД.
  4. Если нет -- гипотеза опровергнута, причина фиксируется.
  5. Возвращает подходящие классы + объяснения.
"""

from collections import defaultdict

from sqlalchemy.orm import Session

from database import SessionLocal, init_db
from models import (
    GuitarClass,
    Property,
    PropertyForGuitar,
    ValueForGuitar,
)


class ExpertSystemClassifier:
    """
    Классификатор на основе экспертной системы.

    Использует метод опровержения гипотез:
    каждый класс гитары считается возможной гипотезой,
    пока не будет опровергнут хотя бы одним свойством.
    """

    def __init__(self, session: Session = None):
        """
        Инициализация классификатора.

        Args:
            session: сессия SQLAlchemy. Если None, создаётся новая.
        """
        self._owns_session = session is None
        if session is None:
            init_db()
            self.session = SessionLocal()
        else:
            self.session = session

        self._knowledge = self._load_knowledge()

    def _load_knowledge(self) -> dict[str, dict[str, set[str]]]:
        """
        Загружает из БД структуру знаний:
        {
            "Электрогитара": {
                "Тип корпуса": {"электрический"},
                "Количество струн": {"6", "7", "8"},
                ...
            },
            ...
        }
        """
        knowledge: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        # Сначала инициализируем все классы, даже если у них нет свойств (чтобы работало добавление пустых классов)
        from models import GuitarClass # Локальный импорт на всякий случай, хотя он уже есть
        all_classes_in_db = self.session.query(GuitarClass.name).all()
        for (cls_name,) in all_classes_in_db:
            knowledge[cls_name] = defaultdict(set)

        # Используем outerjoin, чтобы не терять классы без свойств и свойства без значений
        results = (
            self.session.query(
                GuitarClass.name,
                Property.name,
                ValueForGuitar.value,
            )
            .outerjoin(PropertyForGuitar, GuitarClass.guitar_id == PropertyForGuitar.guitar_id)
            .outerjoin(Property, PropertyForGuitar.property_id == Property.property_id)
            .outerjoin(ValueForGuitar, PropertyForGuitar.property_for_guitar_id == ValueForGuitar.property_for_guitar_id)
            .all()
        )

        for class_name, prop_name, value in results:
            if prop_name is not None:
                if prop_name not in knowledge[class_name]:
                    knowledge[class_name][prop_name] = set()
                if value is not None:
                    knowledge[class_name][prop_name].add(value)

        # Преобразуем в обычные dict
        return {
            cls: {prop: vals for prop, vals in props.items()}
            for cls, props in knowledge.items()
        }

    def classify(self, input_properties: dict[str, str]) -> dict:
        """
        Классифицирует гитару по введённым свойствам
        методом опровержения гипотез.

        Args:
            input_properties: словарь {название_свойства: значение}.

        Returns:
            {
                "suitable_classes": ["список подходящих классов"],
                "explanations": ["список строк с причинами исключения"]
            }
        """
        suitable_classes: list[str] = []
        explanations: list[str] = []

        # Все классы из БД -- начальные гипотезы
        all_classes = list(self._knowledge.keys())

        for class_name in all_classes:
            class_props = self._knowledge[class_name]
            hypothesis_refuted = False

            for prop_name, input_value in input_properties.items():
                # Проверяем, есть ли такое свойство у данного класса
                if prop_name not in class_props:
                    explanation = (
                        "Класс гитары "
                        + chr(171) + class_name + chr(187)
                        + " опровергнут, так как свойство "
                        + chr(171) + prop_name + chr(187)
                        + " не определено для этого класса гитары."
                    )
                    explanations.append(explanation)
                    hypothesis_refuted = True
                    break

                allowed_values = class_props[prop_name]

                if input_value not in allowed_values:
                    # Значение не разрешено -- гипотеза опровергнута
                    explanation = (
                        "Класс гитары "
                        + chr(171) + class_name + chr(187)
                        + " опровергнут, так как значение "
                        + chr(171) + input_value + chr(187)
                        + " свойства "
                        + chr(171) + prop_name + chr(187)
                        + " не соответствует описанию класса гитары."
                    )
                    explanations.append(explanation)
                    hypothesis_refuted = True
                    break

            if not hypothesis_refuted:
                suitable_classes.append(class_name)

        return {
            "suitable_classes": suitable_classes,
            "explanations": explanations,
        }

    def get_available_classes(self) -> list[str]:
        """Возвращает список всех классов гитар в БД."""
        return list(self._knowledge.keys())

    def get_class_properties(self, class_name: str) -> dict[str, set[str]]:
        """Возвращает свойства и разрешённые значения для класса."""
        return self._knowledge.get(class_name, {})

    def get_all_knowledge(self) -> dict:
        """Возвращает полную базу знаний в виде словаря (оставляя списки вместо множеств для JSON)."""
        return {
            cls: {prop: list(vals) for prop, vals in props.items()}
            for cls, props in self._knowledge.items()
        }

    def reload_knowledge(self) -> None:
        """Перезагружает знания из БД в оперативную память."""
        self._knowledge = self._load_knowledge()

    def close(self) -> None:
        """Закрывает сессию БД, если она была создана классификатором."""
        if self._owns_session:
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
