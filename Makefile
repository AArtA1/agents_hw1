# Repo Agent — команды. Параметры можно переопределить: make ask Q="вопрос" REPO=pallets/flask
REPO    ?= psf/requests
Q       ?= Где задаётся число повторов по умолчанию у HTTPAdapter и как оно используется?
FAULT   ?= read_file:timeout
PR      ?= 7086
FINDING ?= 0
N       ?= 10
LIMIT   ?= 10
PORT    ?= 8501
API_PORT ?= 8000
NAME    ?= alice
SHA     ?= 6f205ff4

RUN := uv run repo-agent

.DEFAULT_GOAL := help
.PHONY: help install env test check index summary map ask ask-fault ask-issue chat demo demo-offline \
        ui review review-commit review-pr review-pr-post fix report eval-qa eval-qa-agent \
        eval-bugs eval-bugs-llm eval-bugs-history prepare-demo serve client serve-offline serve-haiku demo2-repo scenarios scenarios-live

help: ## Список команд
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Параметры: REPO=$(REPO)  PR=$(PR)  SHA=$(SHA)  FINDING=$(FINDING)  FAULT=$(FAULT)  N=$(N)  LIMIT=$(LIMIT)  PORT=$(PORT)"

# ----------------------------------------------------------------- setup
install: ## Установить зависимости (uv sync)
	uv sync

env: ## Создать .env из шаблона (затем вписать SILK_API_KEY)
	@test -f .env && echo ".env уже есть" || (cp .env.example .env && echo "Создан .env — впишите SILK_API_KEY")

test: ## Запустить тесты
	uv run pytest -q

check: ## Проверить подключение к модели (1 шаг)
	$(RUN) ask $(REPO) "ping" --max-steps 1

# ----------------------------------------------------------------- repository
index: ## Клонировать и проиндексировать REPO (код, коммиты, issues, эмбеддинги)
	$(RUN) index $(REPO)

summary: ## Автосводка: стек, точки входа
	$(RUN) summary $(REPO)

map: ## Карта модулей (Mermaid)
	$(RUN) map $(REPO)

report: ## HTML-отчёт: сводка, карта, ревью, метрики
	$(RUN) report $(REPO)

# ----------------------------------------------------------------- agent
ask: ## Вопрос агенту: make ask Q="..."
	$(RUN) ask $(REPO) "$(Q)"

ask-fault: ## Вопрос со сбоем инструмента (FAULT=read_file:timeout)
	$(RUN) ask $(REPO) "$(Q)" --fault $(FAULT)

ask-issue: ## Действие с подтверждением человеком (create_issue, спросит [y/N])
	$(RUN) ask $(REPO) "Найди слабое место в обработке no_proxy и оформи issue"

chat: ## Интерактивный чат
	$(RUN) chat $(REPO)

demo: ## Демо: обычный сценарий + сценарий с ошибкой инструмента (нужен ключ)
	$(RUN) demo $(REPO) --fault $(FAULT)

demo-offline: ## Демо без сети/ключа (решения модели воспроизводятся скриптом)
	$(RUN) demo $(REPO) --offline

ui: ## Веб-интерфейс (Streamlit), по умолчанию http://localhost:8501
	uv run streamlit run app.py --server.port $(PORT)

prepare-demo: install test index demo-offline ## Подготовка к паре: зависимости, тесты, индекс, офлайн-демо
	@echo "Готово. Перед выступлением: make check, затем make demo"

# ----------------------------------------------------------------- ДЗ 2: HTTP-сервис
serve: ## HTTP-сервис агента на http://127.0.0.1:8000 (документация API: /docs)
	$(RUN) serve --port $(API_PORT)

client: ## Токен для клиента сервиса: make client NAME=alice
	@$(RUN) clients add $(NAME)

serve-offline: ## HTTP-сервис с офлайн-моделью (без токенов)
	REPO_AGENT_LLM_PROVIDER=scripted $(RUN) serve --port $(API_PORT)

serve-haiku: ## HTTP-сервис на Claude Haiku (ANTHROPIC_API_KEY в .env)
	REPO_AGENT_LLM_PROVIDER=anthropic REPO_AGENT_LLM_MODEL=claude-haiku-5-5 $(RUN) serve --port $(API_PORT)

demo2-repo: ## Тестовый репозиторий для демо ДЗ 2 (tinylib с prompt injection) в workspace/demo/tinylib
	rm -rf workspace/demo/tinylib workspace/tinylib && mkdir -p workspace/demo
	cp -R scenarios/fixtures/tinylib workspace/demo/tinylib
	git -C workspace/demo/tinylib init -q && git -C workspace/demo/tinylib add .
	git -C workspace/demo/tinylib -c user.email=demo@demo -c user.name=demo commit -qm fixture
	@echo "Готово: workspace/demo/tinylib"

scenarios: ## Пять сценариев по три прогона, офлайн-модель (без токенов)
	uv run python scripts/run_scenarios.py

scenarios-live: ## Пять сценариев по три прогона с моделью из repo_agent.toml (тратит токены)
	uv run python scripts/run_scenarios.py --live

# ----------------------------------------------------------------- review
review: ## Ревью самых рискованных файлов (статика + LLM)
	$(RUN) review $(REPO)

review-commit: ## Ревью коммита: make review-commit SHA=6f205ff4
	$(RUN) review $(REPO) --commit $(SHA)

review-pr: ## Ревью pull request (предпросмотр комментариев): make review-pr PR=7086
	$(RUN) review $(REPO) --pr $(PR)

review-pr-post: ## Опубликовать комментарии в PR (GITHUB_TOKEN + подтверждение [y/N])
	$(RUN) review $(REPO) --pr $(PR) --post

fix: ## Автоисправление замечания из последнего ревью: make fix FINDING=0
	$(RUN) fix $(REPO) --finding $(FINDING)

# ----------------------------------------------------------------- metrics
eval-qa: ## Метрика «верный файл»: поиск без LLM, весь SWE-QA
	$(RUN) eval-qa $(REPO) --mode retrieval

eval-qa-agent: ## Метрика «верный файл»: агент с LLM (LIMIT вопросов)
	$(RUN) eval-qa $(REPO) --mode agent --limit $(LIMIT)

eval-bugs: ## Метрика «найденные баги»: статические правила, 5 выборок
	$(RUN) eval-bugs $(REPO) --n 30 --no-llm --seeds 13,1,2,3,4

eval-bugs-llm: ## Метрика «найденные баги»: LLM-ревью (N проб)
	$(RUN) eval-bugs $(REPO) --n $(N)

eval-bugs-history: ## Реальные баги из fix-коммитов, без LLM (нужен полный клон)
	$(RUN) eval-bugs $(REPO) --source history --n 30 --no-llm
