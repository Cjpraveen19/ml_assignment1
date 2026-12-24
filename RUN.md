# Which pages should an editor review first?

This package overlays the existing Cjpraveen19/ml_assignment1 repository. Keep its original instructions, requirements, starter CSV and workflows. The initial package is a pilot. Do not upload it as the final paper.

## Run locally from the repo root

1. Install the original requirements with Python 3.11+ and python -m pip install -r requirements.txt. Use duckdb>=1.4 with HTTPS access to the extensions and Hugging Face.
2. Run python work/scripts/build.py pilot to reproduce the starter study. The HTML is work/preview/index.html. Earlier teaching notebooks use the starter file. The Week 1 notebook was reconstructed from the stated research question.
3. Accept the FlyRank/internship-warehouse access terms on Hugging Face. Set HF_TOKEN privately to a read token in the execution environment. Never put it in code, a public notebook or Git.
4. Run python work/scripts/build.py warehouse. This rewrites Weeks 5–7 and capstone plus docs/index.html and work/outputs/warehouse-metrics.json. Client-grouped validation on a single period is exploratory. The May and June partitions of the full fact table supply the 60 days needed. Only items with 30 covered days in each window are evaluated. The query checks per-page daily grain and excludes missing search flags. The release is expected to match the repo's July 2026 schema. If fields differ, inspect the release before changing the loader. Delete the private Parquet cache before changing the release or cohort. Never upload the cache or the queue CSV. Use a clean runtime for later reruns.
5. Check results before publication. A negative result is valid. Run python work/scripts/release.py warehouse to create Publish.zip with only the notebooks, scripts, run guide, aggregate metrics and paper. Extract and merge into your repo root. Commit those files, then push main. The alternative Colab launcher performs the build and export.
6. In GitHub Pages select main and /docs. Check your public page and notebook links on desktop and phone. Run python work/scripts/release.py register YOUR_LIVE_HTTPS_URL to verify the exact HTML. Commit submission/paper_url.txt and push. If your host transforms HTML, verify the paper manually and put only its direct HTTPS URL on one line. Submit the repo URL.
