.PHONY: setup run eval clean

setup:
	@echo "==> Installing dependencies..."
	pip install -r requirements.txt
	@echo "==> Building FAISS index from data/..."
	python -m portfolio_ask.rag.store --build
	@echo "==> Setup complete. Configure your OLLAMA_MODEL in .env"

run:
	@python -m portfolio_ask "$(QUERY)"

eval:
	@echo "==> Running evaluation harness..."
	python -m portfolio_ask.evals.runner

clean:
	@echo "==> Removing FAISS index and traces..."
	del /Q index.faiss index.pkl 2>nul || rm -f index.faiss index.pkl
	rmdir /S /Q evals\traces 2>nul || rm -rf evals/traces
