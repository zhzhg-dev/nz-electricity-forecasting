.PHONY: setup data features train report replay forward test app all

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

replay:
	$(PYTHON) -m src.pipeline replay

forward:
	$(PYTHON) -m src.pipeline forward

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

all:
	$(PYTHON) -m src.pipeline all
