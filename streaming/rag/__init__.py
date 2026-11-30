"""Retrieval-augmented localisation of the log line that explains an alert.

Pipeline: window of log lines -> retrieve evidence from the training period (message-type history,
similar past windows, optional runbook notes) -> LLM names the responsible line(s) as JSON ->
grounding check (the cited line must exist and the quote must match) -> fall back to the retrieval
ranking if the LLM answer is missing or invalid.
"""
