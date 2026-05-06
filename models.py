"""
models.py — ORM-модели базы знаний для классификации гитар.

Схема базы данных:
  guitar_class          — классы гитар (Электрогитара, Бас-гитара, …)
  property              — свойства/характеристики (Тип корпуса, Количество струн, …)
  possible_value        — допустимые значения свойства (глобальный справочник)
  property_for_guitar   — связь «класс гитары ↔ свойство» (M2M)
  value_for_guitar      — конкретные допустимые значения свойства для класса гитары
"""

from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from database import Base


class GuitarClass(Base):
    """Класс (тип) гитары: Электрогитара, Бас-гитара и т.д."""

    __tablename__ = "guitar_class"

    guitar_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)

    # Связь с таблицей property_for_guitar
    properties = relationship(
        "PropertyForGuitar",
        back_populates="guitar_class",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<GuitarClass(guitar_id={self.guitar_id}, name='{self.name}')>"


class Property(Base):
    """Свойство (характеристика) гитары: Тип корпуса, Количество струн и т.д."""

    __tablename__ = "property"

    property_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)
    # ФИКС БАГ 2: Тип свойства хранится в БД, а не только в JS-клиенте
    # Допустимые значения: 'categorical' | 'numeric'
    property_type = Column(String(20), nullable=False, default="categorical")

    # Глобальный справочник допустимых значений
    possible_values = relationship(
        "PossibleValue",
        back_populates="property",
        cascade="all, delete-orphan",
    )

    # Связь с таблицей property_for_guitar
    guitar_properties = relationship(
        "PropertyForGuitar",
        back_populates="property",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Property(property_id={self.property_id}, name='{self.name}', type='{self.property_type}')>"


class PossibleValue(Base):
    """Глобально допустимое значение для свойства (справочник)."""

    __tablename__ = "possible_value"

    possible_value_id = Column(Integer, primary_key=True, autoincrement=True)
    property_id = Column(
        Integer,
        ForeignKey("property.property_id", ondelete="CASCADE"),
        nullable=False,
    )
    value = Column(String(100), nullable=False)

    property = relationship("Property", back_populates="possible_values")

    def __repr__(self) -> str:
        return (
            f"<PossibleValue(possible_value_id={self.possible_value_id}, "
            f"value='{self.value}')>"
        )


class PropertyForGuitar(Base):
    """Связь класса гитары с конкретным свойством (M2M)."""

    __tablename__ = "property_for_guitar"

    property_for_guitar_id = Column(Integer, primary_key=True, autoincrement=True)
    guitar_id = Column(
        Integer,
        ForeignKey("guitar_class.guitar_id", ondelete="CASCADE"),
        nullable=False,
    )
    property_id = Column(
        Integer,
        ForeignKey("property.property_id", ondelete="CASCADE"),
        nullable=False,
    )

    guitar_class = relationship("GuitarClass", back_populates="properties")
    property = relationship("Property", back_populates="guitar_properties")

    # Допустимые значения этого свойства для данного класса гитары
    values = relationship(
        "ValueForGuitar",
        back_populates="property_for_guitar",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return (
            f"<PropertyForGuitar(id={self.property_for_guitar_id}, "
            f"guitar_id={self.guitar_id}, property_id={self.property_id})>"
        )


class ValueForGuitar(Base):
    """Допустимое значение свойства для конкретного класса гитары."""

    __tablename__ = "value_for_guitar"

    value_guitar_id = Column(Integer, primary_key=True, autoincrement=True)
    property_for_guitar_id = Column(
        Integer,
        ForeignKey(
            "property_for_guitar.property_for_guitar_id", ondelete="CASCADE"
        ),
        nullable=False,
    )
    value = Column(String(100), nullable=False)

    property_for_guitar = relationship(
        "PropertyForGuitar", back_populates="values"
    )

    def __repr__(self) -> str:
        return (
            f"<ValueForGuitar(value_guitar_id={self.value_guitar_id}, "
            f"value='{self.value}')>"
        )
