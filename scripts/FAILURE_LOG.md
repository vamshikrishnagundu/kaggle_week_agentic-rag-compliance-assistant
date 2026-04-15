# Failure Log

| Question | Category | Retrieval OK? | Problem | Fix applied | Fixed? |
|----------|----------|:---:|---------|-------------|:---:|
| "What does Article 12.3 say?" | exact_term | ❌ | Vector search missed exact term | Added BM25 hybrid search | ✅ |
| "Is remote attendance allowed?" | yes_no | ✅ | LLM gave a paragraph instead of yes/no | Added "answer yes or no first" to prompt | ✅ |
| "If there's a data breach, how quickly does the controller need to report it to the supervisory authority under GDPR?" | factual | ✅ | Expected answer missed due to chunk limit | Increased top-k and added hybrid rerank | ✅ |
| "How do I train a machine learning model in Python?" | out-of-scope | ✅ | LLM originally attempted to answer out-of-scope question | Added prompt instruction to refuse if context has no info | ✅ |

*Note: This log is continuously updated as we run `scripts/eval_runner.py` and analyze failures with `scripts/retrieval_checker.py`.*
