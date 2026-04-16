"""
main.py -- Главный файл FastAPI приложения.
Служит оркестратором: принимает запросы, делегирует их в оба решателя 
и склеивает результаты в единый ответ.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api_schemas import ClassificationRequest, ClassificationResponse, ExpertSystemResult, MLResult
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

# Подключение раздачи статики (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", summary="Открыть веб-интерфейс")
async def serve_frontend():
    return FileResponse("static/index.html")
