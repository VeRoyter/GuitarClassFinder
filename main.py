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
    GuitarClassCreate, GuitarClassUpdate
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

    props = guitar_class.model_dump(by_alias=True, exclude={"name"})
    
    for prop_name, values in props.items():
        if not values:
            continue
            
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
    
    props = guitar_class.model_dump(by_alias=True)
    
    for prop_name, values in props.items():
        if not values:
            continue
            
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
    return {"message": f"Класс '{class_name}' успешно обновлен."}


@app.delete("/api/classes/{class_name}", summary="Удалить класс гитар")
def delete_class(class_name: str, db: Session = Depends(get_session)):
    gc_obj = db.query(GuitarClass).filter(GuitarClass.name == class_name).first()
    if not gc_obj:
        raise HTTPException(status_code=404, detail=f"Класс '{class_name}' не найден.")
        
    db.delete(gc_obj)
    db.commit()
    expert_classifier.reload_knowledge()
    return {"message": f"Класс '{class_name}' успешно удален."}


# Подключение раздачи статики (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", summary="Открыть веб-интерфейс")
async def serve_frontend():
    return FileResponse("static/index.html")
