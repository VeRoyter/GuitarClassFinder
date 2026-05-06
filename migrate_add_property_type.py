"""
migrate_add_property_type.py
----------------------------
Одноразовая миграция: добавляет колонку property_type в таблицу property.
Запуск: python migrate_add_property_type.py
"""
import sqlite3
import os

DB_PATH = "guitar_kb.db"

if not os.path.exists(DB_PATH):
    print(f"[INFO] Файл {DB_PATH} не найден — таблицы создадутся автоматически при старте сервера.")
else:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(property)")
    cols = [row[1] for row in cur.fetchall()]
    print(f"[INFO] Колонки таблицы property: {cols}")

    if "property_type" not in cols:
        cur.execute(
            "ALTER TABLE property ADD COLUMN property_type VARCHAR(20) NOT NULL DEFAULT 'categorical'"
        )
        # Устанавливаем numeric для стандартного числового свойства
        cur.execute(
            "UPDATE property SET property_type = 'numeric' WHERE name = 'Количество струн'"
        )
        conn.commit()
        print("[OK] Миграция применена: колонка property_type добавлена.")
        print("[OK] 'Количество струн' помечено как numeric.")
    else:
        print("[OK] Колонка property_type уже существует, миграция не нужна.")

    conn.close()
