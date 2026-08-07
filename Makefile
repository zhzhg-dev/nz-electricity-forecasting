.PHONY: setup data features train report test app all

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m src.pipeline data

features:
	$(PYTHON) -m src.pipeline features

train:
	$(PYTHON) -m src.pipeline train

report:
	$(PYTHON) -m src.pipeline report

test:
	$(PYTHON) -m pytest -q

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

all:
	$(PYTHON) -m src.pipeline all
