"""
api_schemas.py -- Схемы Pydantic для валидации и документации FastAPI-эндпоинтов.

Определяем контракты для входящего запроса (ClassificationRequest) 
и исходящего ответа (ClassificationResponse).
"""

from typing import Optional, List, Dict
from pydantic import BaseModel, Field


class ClassificationRequest(BaseModel):
    """
    Модель входящих данных. 
    Все поля Optional, так как мы поддерживаем классификацию по неполным данным.
    Используем alias для связывания английских имен переменных с русскими ключами.
    """
    model_config = {"extra": "allow"}
    body_type: Optional[str] = Field(None, alias="Тип корпуса", description="Например: электрический, акустический")
    body_construction: Optional[str] = Field(None, alias="Конструкция корпуса", description="Например: цельный, полый")
    string_count: Optional[str] = Field(None, alias="Количество струн", description="Например: 4, 6, 7, 8")
    body_material: Optional[str] = Field(None, alias="Материал корпуса", description="Например: ольха, красное дерево")
    pickup_type: Optional[str] = Field(None, alias="Тип звукоснимателей", description="Например: сингл, хамбакер, пьезо")
    neck_shape: Optional[str] = Field(None, alias="Форма грифа", description="Например: вестерн, бас")
    string_type: Optional[str] = Field(None, alias="Вид струн", description="Например: металл, нейлон, басовые")


class ExpertSystemResult(BaseModel):
    """Часть ответа с результатами от Символьного ИИ (Экспертной системы)."""
    suitable_classes: List[str] = Field(description="Список классов, которые не были опровергнуты")
    explanations: List[str] = Field(description="Логические объяснения, почему другие классы были отвергнуты")


class MLResult(BaseModel):
    """Часть ответа с результатами от Machine Learning модели."""
    predicted_class: str = Field(description="Наиболее вероятный класс по мнению модели")
    confidence_percent: float = Field(description="Уверенность модели в предсказании (в процентах)")
    all_probabilities: Dict[str, float] = Field(description="Распределение вероятностей по всем классам")


class ClassificationResponse(BaseModel):
    """
    Агрегированный ответ, объединяющий результаты обоих подходов.
    Это сердцевина нашей 'Гибридной системы'.
    """
    expert_system: ExpertSystemResult
    machine_learning: MLResult


class GuitarClassBase(BaseModel):
    """Базовая модель с характеристиками гитары для CRUD-операций (Режим Эксперта)."""
    model_config = {"extra": "allow"}
    
    body_type: List[str] = Field(default_factory=list, alias="Тип корпуса", description="Например: электрический, акустический")
    body_construction: List[str] = Field(default_factory=list, alias="Конструкция корпуса", description="Например: цельный, полый")
    string_count: List[str] = Field(default_factory=list, alias="Количество струн", description="Например: 4, 6, 7, 8")
    body_material: List[str] = Field(default_factory=list, alias="Материал корпуса", description="Например: ольха, красное дерево")
    pickup_type: List[str] = Field(default_factory=list, alias="Тип звукоснимателей", description="Например: сингл, хамбакер, пьезо")
    neck_shape: List[str] = Field(default_factory=list, alias="Форма грифа", description="Например: вестерн, бас")
    string_type: List[str] = Field(default_factory=list, alias="Вид струн", description="Например: металл, нейлон, басовые")


class GuitarClassCreate(GuitarClassBase):
    """Схема для создания нового класса гитар."""
    name: str = Field(..., description="Уникальное название класса гитары")


class GuitarClassUpdate(GuitarClassBase):
    """Схема для обновления существующего класса гитар."""
    pass


class PossibleValueAdd(BaseModel):
    """
    Схема для добавления одного допустимого значения к свойству.
    Используется в эндпоинте POST /api/properties/{prop_name}/values.
    """
    value: str = Field(..., min_length=1, description="Значение для добавления в справочник (строка или целое число в виде строки)")
