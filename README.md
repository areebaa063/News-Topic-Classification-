# News Topic Classification (AIC354 Assignment 4)

End-to-end ML system: TF-IDF + 6 algorithms compared on the full AG News dataset (120,000 train / 7,600 test), plus an external test on 20 BBC headlines. Best model (Linear SVM, ~91.7% accuracy) deployed as a Streamlit app. Classes: World, Sports, Business, Sci/Tech.

- `News_Topic_Classification.ipynb`: full pipeline
- `app.py`: Streamlit web app
- `model/`: trained pipeline and comparison table
- `data/`: `ag_news_train.csv`, `ag_news_test.csv` (AG News), `bbc_headlines_test.csv` (20 BBC headlines)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`

Live app: https://news-topic-classification-areebaa063.streamlit.app/
