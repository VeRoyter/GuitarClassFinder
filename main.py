"""
main.py -- Главный файл FastAPI приложения.
Служит оркестратором: принимает запросы, делегирует их в оба решателя 
и склеивает результаты в единый ответ.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from database import get_session
from models import GuitarClass, Property, PossibleValue, PropertyForGuitar, ValueForGuitar
from api_schemas import (
    ClassificationRequest, ClassificationResponse, ExpertSystemResult, MLResult,
    GuitarClassCreate, GuitarClassUpdate, PossibleValueAdd
)
from expert_solver import ExpertSystemClassifier
from ml_solver import MLClassifier

# Глобальные переменные для решателей
expert_classifier: ExpertSystemClassifier = None
ml_classifier: MLClassifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Управление жизненным циклом приложения FastAPI.
    Код до yield выполняется при запуске сервера: здесь мы инициализируем
    оба наших ядра (чтобы не пересоздавать их и не грузить модели 
    с диска при каждом HTTP-запросе).
    """
    global expert_classifier, ml_classifier
    print("[INIT] Startup: Ожидание загрузки моделей классификации...")
    
    expert_classifier = ExpertSystemClassifier()
    print("[INIT] Экспертная система успешна инициализирована (данные из БД загружены).")
    
    ml_classifier = MLClassifier()
    print("[INIT] Модель ML успешно загружена из файлов.")
    
    yield  # Сервер работает и принимает запросы
    
    # Ресурсы освобождаются при остановке сервера
    print("[SHUTDOWN] Остановка сервера и освобождение ресурсов...")
    expert_classifier.close()


# Инициализация приложения
app = FastAPI(
    title="Hybrid Guitar Classifier API",
    description="Гибридная экспертная система для классификации гитар (Symbolic AI + Machine Learning)",
    version="1.0.0",
    lifespan=lifespan
)

# Настройка CORS для будущего фронтенда
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Разрешить запросы откуда угодно
    allow_credentials=True,
    allow_methods=["*"],  # Разрешить все HTTP-методы (GET, POST, OPTIONS и т.д.)
    allow_headers=["*"],  # Разрешить любые заголовки
)


@app.post("/api/classify", response_model=ClassificationResponse, summary="Классифицировать гитару")
async def classify_guitar(request: ClassificationRequest):
    """
    Принимает параметры гитары, очищает пропуски и передает данные
    параллельно в оба решателя. Возвращает совмещённый вердикт.
    """
    # 1. Извлекаем данные через by_alias=True чтобы получить русскоязычные ключи,
    # и exclude_none=True чтобы убрать все пустые (непереданные) свойства.
    input_properties = request.model_dump(by_alias=True, exclude_none=True)

    # 2. Опрос Символьного ИИ (Экспертная логика на базе БД)
    expert_result_raw = expert_classifier.classify(input_properties)
    
    expert_res = ExpertSystemResult(
        suitable_classes=expert_result_raw["suitable_classes"],
        explanations=expert_result_raw["explanations"]
    )

    # 3. Опрос ML Модели (Random Forest)
    ml_result_raw = ml_classifier.predict(input_properties)
    
    ml_res = MLResult(
        predicted_class=ml_result_raw["predicted_class"],
        confidence_percent=ml_result_raw["confidence_percent"],
        all_probabilities=ml_result_raw["all_probabilities"]
    )

    # 4. Склеиваем ответ
    return ClassificationResponse(
        expert_system=expert_res,
        machine_learning=ml_res
    )


# ==============================================================================
# Эндпоинты Режима Эксперта (Управление Базой Знаний)
# ==============================================================================

@app.get("/api/classes", summary="Получить все классы гитар")
def get_classes():
    return expert_classifier.get_all_knowledge()


@app.post("/api/classes", summary="Добавить новый класс гитар")
def create_class(guitar_class: GuitarClassCreate, db: Session = Depends(get_session)):
    existing = db.query(GuitarClass).filter(GuitarClass.name == guitar_class.name).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Класс '{guitar_class.name}' уже существует.")
    
    gc_obj = GuitarClass(name=guitar_class.name)
    db.add(gc_obj)
    db.flush()

    props = guitar_class.model_dump(by_alias=True, exclude_unset=True, exclude={"name"})
    
    for prop_name, values in props.items():
            
        prop = db.query(Property).filter(Property.name == prop_name).first()
        if not prop:
            prop = Property(name=prop_name)
            db.add(prop)
            db.flush()
            
        pfg = PropertyForGuitar(guitar_id=gc_obj.guitar_id, property_id=prop.property_id)
        db.add(pfg)
        db.flush()
        
        for val in values:
            pv = db.query(PossibleValue).filter(
                PossibleValue.property_id == prop.property_id, 
                PossibleValue.value == val
            ).first()
            if not pv:
                pv = PossibleValue(property_id=prop.property_id, value=val)
                db.add(pv)
                db.flush()

            vfg = ValueForGuitar(property_for_guitar_id=pfg.property_for_guitar_id, value=val)
            db.add(vfg)
            
    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Класс '{guitar_class.name}' успешно добавлен."}


@app.put("/api/classes/{class_name}", summary="Обновить существующий класс гитар")
def update_class(class_name: str, guitar_class: GuitarClassUpdate, db: Session = Depends(get_session)):
    gc_obj = db.query(GuitarClass).filter(GuitarClass.name == class_name).first()
    if not gc_obj:
        raise HTTPException(status_code=404, detail=f"Класс '{class_name}' не найден.")

    db.query(PropertyForGuitar).filter(PropertyForGuitar.guitar_id == gc_obj.guitar_id).delete()
    db.flush()

    props = guitar_class.model_dump(by_alias=True, exclude_unset=True)

    for prop_name, values in props.items():

        prop = db.query(Property).filter(Property.name == prop_name).first()
        if not prop:
            prop = Property(name=prop_name, property_type="categorical")
            db.add(prop)
            db.flush()

        # ФИКС БАГ 2: для числовых свойств проверяем, что значения
        # укладываются в глобальный диапазон possible_value.
        # Запись в possible_value НЕ производится — только в value_for_guitar.
        if prop.property_type == "numeric" and values:
            global_vals = db.query(PossibleValue).filter(
                PossibleValue.property_id == prop.property_id
            ).all()
            if global_vals:
                g_nums = [int(pv.value) for pv in global_vals if pv.value.lstrip("-").isdigit()]
                if g_nums:
                    g_min, g_max = min(g_nums), max(g_nums)
                    in_nums = [int(v) for v in values if str(v).lstrip("-").isdigit()]
                    if in_nums:
                        v_min, v_max = min(in_nums), max(in_nums)
                        if v_min < g_min or v_max > g_max:
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    f"Диапазон [{v_min}; {v_max}] для свойства '{prop_name}' "
                                    f"шире глобально допустимого [{g_min}; {g_max}]. "
                                    f"Измените глобальный диапазон или сузьте значения класса."
                                )
                            )

        pfg = PropertyForGuitar(guitar_id=gc_obj.guitar_id, property_id=prop.property_id)
        db.add(pfg)
        db.flush()

        for val in values:
            # ФИКС БАГ 2: пишем ТОЛЬКО в value_for_guitar (специфика класса).
            # Глобальный possible_value НЕ трогаем — изоляция данных соблюдена.
            vfg = ValueForGuitar(property_for_guitar_id=pfg.property_for_guitar_id, value=val)
            db.add(vfg)

    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Класс '{class_name}' успешно обновлен."}



@app.delete("/api/classes/{class_name}", summary="Удалить класс гитар")
def delete_class(class_name: str, db: Session = Depends(get_session)):
    gc_obj = db.query(GuitarClass).filter(GuitarClass.name == class_name).first()
    if not gc_obj:
        raise HTTPException(status_code=404, detail=f"Класс '{class_name}' не найден.")

    # Каскад по таблице: GuitarClass -> PropertyForGuitar -> ValueForGuitar
    db.delete(gc_obj)
    db.flush()

    # ФИКС БАГ 1: Удаляем СИРОТСКИЕ (orphaned) Property-записи —
    # те, которые больше не связаны ни с одним классом гитары.
    # Без этого при повторном создании класса с тем же именем
    # старые Property-записи возвращались через /api/properties.
    all_props = db.query(Property).all()
    for prop in all_props:
        still_linked = db.query(PropertyForGuitar).filter(
            PropertyForGuitar.property_id == prop.property_id
        ).first()
        if not still_linked:
            db.delete(prop)  # каскад удалит и PossibleValue

    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Класс '{class_name}' успешно удален."}


# ==============================================================================
# Эндпоинты управления глобальными свойствами и их допустимыми значениями
# ==============================================================================

@app.get("/api/properties", summary="Получить все свойства с их допустимыми значениями")
def get_properties(db: Session = Depends(get_session)):
    """
    ФИКС БАГ 2: Теперь возвращает и тип свойства из БД.
    Формат: { "Название": { "values": [...], "type": "categorical"|"numeric" } }
    """
    props = db.query(Property).all()
    result = {}
    for prop in props:
        values = [pv.value for pv in prop.possible_values]
        result[prop.name] = {
            "values": sorted(values),
            "type": prop.property_type  # <-- тип из БД
        }
    return result


@app.post("/api/properties/{prop_name}/values", summary="Добавить возможное значение к свойству")
def add_possible_value(
    prop_name: str,
    body: PossibleValueAdd,
    db: Session = Depends(get_session)
):
    """
    Добавляет одно значение в глобальный справочник possible_value.
    Если свойство не существует — создаёт его.
    Если значение уже есть — возвращает 200 без дубликата.
    """
    # Найти или создать свойство
    prop = db.query(Property).filter(Property.name == prop_name).first()
    if not prop:
        prop = Property(name=prop_name, property_type="categorical")
        db.add(prop)
        db.flush()

    # Проверить дубликат
    existing = db.query(PossibleValue).filter(
        PossibleValue.property_id == prop.property_id,
        PossibleValue.value == body.value
    ).first()
    if existing:
        return {"message": f"Значение '{body.value}' уже существует для свойства '{prop_name}'."}

    pv = PossibleValue(property_id=prop.property_id, value=body.value)
    db.add(pv)
    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Значение '{body.value}' добавлено к свойству '{prop_name}'."}


@app.delete("/api/properties/{prop_name}/values/{value}", summary="Удалить возможное значение свойства")
def delete_possible_value(
    prop_name: str,
    value: str,
    db: Session = Depends(get_session)
):
    """
    Удаляет значение из глобального справочника possible_value.
    """
    prop = db.query(Property).filter(Property.name == prop_name).first()
    if not prop:
        raise HTTPException(status_code=404, detail=f"Свойство '{prop_name}' не найдено.")

    pv = db.query(PossibleValue).filter(
        PossibleValue.property_id == prop.property_id,
        PossibleValue.value == value
    ).first()
    if not pv:
        raise HTTPException(status_code=404, detail=f"Значение '{value}' не найдено.")

    db.delete(pv)
    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Значение '{value}' удалено из свойства '{prop_name}'."}


@app.put("/api/properties/{prop_name}/type", summary="Изменить тип свойства (категориальное/числовое)")
def set_property_type(
    prop_name: str,
    body: dict,
    db: Session = Depends(get_session)
):
    """
    ФИКС БАГ 2: Сохраняет тип свойства в БД, а не только в JS-состоянии.
    Тело запроса: { "type": "numeric" } или { "type": "categorical" }
    """
    new_type = body.get("type")
    if new_type not in ("categorical", "numeric"):
        raise HTTPException(status_code=422, detail="Тип должен быть 'categorical' или 'numeric'.")

    prop = db.query(Property).filter(Property.name == prop_name).first()
    if not prop:
        # Если свойство ещё не в БД (только в JS) — создаём его
        prop = Property(name=prop_name, property_type=new_type)
        db.add(prop)
    else:
        prop.property_type = new_type

    db.commit()
    return {"message": f"Тип свойства '{prop_name}' изменён на '{new_type}'."}
# Подключение раздачи статики (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", summary="Открыть веб-интерфейс")
async def serve_frontend():
    return FileResponse("static/index.html")
