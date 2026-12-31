# RAG Evaluation Dashboard

Compares TF-IDF, embedding and hybrid retrieval on your own PDF and questions.

## Run
    pip install -r requirements.txt
    streamlit run app.py

Make a CSV with the columns `question,page`, where page is the PDF page
(counting from 1) that holds the answer. Quote questions containing commas.

## Metrics
- Hit rate: how often the right page is in the top k results
- MRR: rewards ranking the right page higher

## Results
Add your results here after testing at least 20 questions.
