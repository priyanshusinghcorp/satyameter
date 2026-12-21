# Deploy: GitHub, then Streamlit

## 1. Put the code on GitHub

Create an empty repository at https://github.com/new (no README). Then, inside this folder:

```bash
git init
git add .
git commit -m "Satyameter"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/satyameter.git
git push -u origin main
```

Use `git` or GitHub Desktop, not drag-and-drop: the web uploader takes at most 100 files
at a time (this project has more) and hidden folders such as `.streamlit` are easy to miss.

## 2. Get a Groq key (optional but recommended)

Create one at https://console.groq.com/keys. Without it the app still checks pasted
answers, but claims are split by sentence and questions are answered by quoting sources.

## 3. Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io and create an app from your repository.
2. Branch `main`, main file path `app/streamlit_app.py`.
3. Under **Advanced settings** choose **Python 3.12** and add the secret:

   ```toml
   GROQ_API_KEY = "your_key"
   ```

4. Deploy. The first build and the first check are slow because models are downloaded.

## If something goes wrong

| Problem | Fix |
|---|---|
| App crashes or says it exceeded resource limits | Add the secret `NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"` and reboot. It uses much less memory and is somewhat less accurate. |
| Build fails on `torch` | Check that the app uses Python 3.12. |
| Warning "Keyword-match fallback" | The AI models could not be downloaded. Reboot the app later. Do not rely on results while this shows. |
| Answers are only quoted sentences | The Groq key is missing, wrong or rate limited. The warning under the answer says which. |

## Use the checking layer from your own code

```python
from satyameter.layer import check_answer

report = check_answer("Who discovered penicillin?", "Alexander Fleming, in 1928.")
print(report["verdict"], report["message"])
for claim in report["claims"]:
    print(claim["status"], claim["claim"], claim["url"])
```

## What the result means

The layer compares claims with Wikipedia and any text you paste. It cannot prove truth.
`UNVERIFIED` does not mean false, and a `SUPPORTED` claim can still be wrong if the
source is wrong or the model misreads it. The number and name checks are strict: they can
mark a true claim unverified when the source words it differently ("twenty" and "20").
The TextCNN model scored 46.8% on its benchmark, so use **Guarded RAG** for real checking.
