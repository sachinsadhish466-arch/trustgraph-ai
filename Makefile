.PHONY: install migrate seed train evaluate test api web docker-up docker-down

PYTHON ?= .venv/Scripts/python.exe

install:
	$(PYTHON) -m pip install -r requirements.txt

migrate:
	$(PYTHON) -m alembic upgrade head

seed:
	$(PYTHON) -m scripts.seed_all

train:
	$(PYTHON) -m scripts.train_all

evaluate:
	$(PYTHON) -m scripts.generate_evaluation_report

test:
	$(PYTHON) -m pytest -q

api:
	$(PYTHON) -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload

web:
	cd apps/web && npm run dev

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
