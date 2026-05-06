"""
schemas.py — Pydantic-схемы для строгой валидации данных.

Каждая ORM-модель имеет две Pydantic-схемы:
  - *Create  — для валидации входных данных при создании записи
  - *Read    — для валидации/сериализации данных при чтении из БД
"""

from pydantic import BaseModel, ConfigDict, Field 


# ---------------------------------------------------------------------------
# GuitarClass
# ---------------------------------------------------------------------------

class GuitarClassCreate(BaseModel):
    """Схема для создания нового класса гитары."""

    name: str = Field(
        ..., min_length=1, max_length=100, description="Название класса гитары"
    )


class GuitarClassRead(BaseModel):
    """Схема для чтения класса гитары из БД."""

    model_config = ConfigDict(from_attributes=True)

    guitar_id: int
    name: str


# ---------------------------------------------------------------------------
# Property
# ---------------------------------------------------------------------------

class PropertyCreate(BaseModel):
    """Схема для создания нового свойства."""

    name: str = Field(
        ..., min_length=1, max_length=100, description="Название свойства"
    )


class PropertyRead(BaseModel):
    """Схема для чтения свойства из БД."""

    model_config = ConfigDict(from_attributes=True)

    property_id: int
    name: str


# ---------------------------------------------------------------------------
# PossibleValue
# ---------------------------------------------------------------------------

class PossibleValueCreate(BaseModel):
    """Схема для создания допустимого значения свойства."""

    property_id: int = Field(..., gt=0, description="ID связанного свойства")
    value: str = Field(
        ..., min_length=1, max_length=100, description="Значение свойства"
    )


class PossibleValueRead(BaseModel):
    """Схема для чтения допустимого значения из БД."""

    model_config = ConfigDict(from_attributes=True)

    possible_value_id: int
    property_id: int
    value: str


# ---------------------------------------------------------------------------
# PropertyForGuitar
# ---------------------------------------------------------------------------

class PropertyForGuitarCreate(BaseModel):
    """Схема для привязки свойства к классу гитары."""

    guitar_id: int = Field(..., gt=0, description="ID класса гитары")
    property_id: int = Field(..., gt=0, description="ID свойства")


class PropertyForGuitarRead(BaseModel):
    """Схема для чтения привязки свойства к классу гитары."""

    model_config = ConfigDict(from_attributes=True)

    property_for_guitar_id: int
    guitar_id: int
    property_id: int


# ---------------------------------------------------------------------------
# ValueForGuitar
# ---------------------------------------------------------------------------

class ValueForGuitarCreate(BaseModel):
    """Схема для создания допустимого значения свойства для класса гитары."""

    property_for_guitar_id: int = Field(
        ..., gt=0, description="ID связи свойство-гитара"
    )
    value: str = Field(
        ..., min_length=1, max_length=100, description="Допустимое значение"
    )


class ValueForGuitarRead(BaseModel):
    """Схема для чтения допустимого значения для класса гитары."""

    model_config = ConfigDict(from_attributes=True)

    value_guitar_id: int
    property_for_guitar_id: int
    value: str
