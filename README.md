# LSHTC NLP Lab

Streamlit app for the practical tasks in `NLP - Lab Final.pdf`: preprocessing, Bag of Words and TF-IDF, POS tagging, named entity recognition, classification, evaluation, and interactive prediction.

**Live app:** [lshtc-nlp-lab.streamlit.app](https://lshtc-nlp-lab.streamlit.app/)

## Included data

- `data/lshtc/DB_LSHTC4.*` — the three LSHTC4 HSQLDB files from the public [Knowm Datasets GitHub project](https://github.com/knowm/Datasets), which links to the [public database folder](https://drive.google.com/drive/folders/0ByP7_A9vXm17VXhuZzBrcnNubEE?usp=sharing). These files are in the full local ZIP.
- `data/lshtc/train_sample.txt` — a reproducible 12,000-row sample of labeled LSHTC4 records, exported from the database for the Streamlit classifier.
- `data/demo_corpus.csv` — a small, authored five-category corpus used to demonstrate natural-language input. LSHTC feature IDs have no included word dictionary, so the LSHTC model accepts sparse feature vectors rather than arbitrary prose.

The source project identifies Kaggle as the original raw-data source and describes 2,365,437 training rows and 452,167 test rows. The packaged sample uses only labeled records and is intended to keep the demo responsive.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The first text analysis may fetch NLTK tokenizer, POS tagger, and named-entity resources. Stopwords have a small fallback list if the NLTK stopword corpus is unavailable.

## Rebuild the LSHTC sample

The sample is already included, so Java is not needed to run the app. To regenerate it from the HSQLDB database, use a Java JDK and HSQLDB 2.3.0 JDBC jar:

```powershell
javac -cp hsqldb-2.3.0.jar -d tools tools\ExportLshtcSample.java
java -cp "hsqldb-2.3.0.jar;tools" ExportLshtcSample data\lshtc\DB_LSHTC4 data\lshtc\train_sample.txt 12000
```

The exporter opens the database read-only and writes the first 12,000 labeled rows in LSHTC sparse-vector format.

## Deploy with Streamlit Community Cloud

The live app is deployed from the public [`Usmanalicui/lshtc-streamlit-lab`](https://github.com/Usmanalicui/lshtc-streamlit-lab) repository with `app.py` as its entry point. The lightweight bundle `LSHTC_Streamlit_Deploy.zip` includes the code and `data/lshtc/train_sample.txt` needed for deployment.

The 1 GB `DB_LSHTC4.data` file is excluded from the public repository. It is included in `LSHTC_Streamlit_Lab.zip`; the deployed app only needs the exported training sample.

## Project files

- `app.py` — Streamlit interface and classifiers.
- `src/lshtc_pipeline.py` — preprocessing, sparse-vector parsing, and evaluation helpers.
- `tools/export_lshtc_sample.java` — optional one-time database sample exporter.
- `data/demo_corpus.csv` — small natural-language demo corpus.
- `data/lshtc/train_sample.txt` — LSHTC training sample used by the app.
- `requirements.txt` — Python dependencies.
