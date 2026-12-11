# AI essay detector (Streamlit demo)

A demo of my reproduction of Ansary (2026), "A Multirepresentation Stacked Ensemble for
AI-Generated Text Detection", trained on the DAIGT V2 essay dataset (without the LLaMA features).

Paste an essay to get a calibrated 0-100 AI score, the most likely model family, and the reasons:
feature-group effects, the 8 base classifier votes, style statistics, the most similar training
essays and, optionally, which sentences push the score. The "Full results" tab has the report.

The saved d1 model is in `files/` (compressed to about 130 MB). The BERT, RoBERTa, DistilBERT and
MiniLM encoders are downloaded from Hugging Face on start-up and loaded one at a time to stay
within the free memory limit, so a check takes a few seconds on CPU.

Deploy on Streamlit Community Cloud with Python 3.13 and `streamlit_app.py` as the main file.

Trained on student essays only: other kinds of writing may be misjudged. Use the score as
evidence for review, not proof.

## License

The code is released under the MIT License (see `LICENSE`). It does not cover third-party material:

- The essays come from the Kaggle datasets "DAIGT V2 Train Dataset" and "LLM Detect AI Generated Text",
  which have their own terms. The saved model files in `files/` were trained on them.
- The encoders (bert-base-uncased, roberta-base, distilbert-base-uncased and all-MiniLM-L6-v2) are
  downloaded from Hugging Face and keep their own licenses.
