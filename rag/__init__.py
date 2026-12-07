"""RAG pipeline (Phase 4, not started): document loading, embeddings, hybrid retrieval, assistant.

Design constraints already decided:
  * knowledge base is isolated per company (never retrieve across datasets)
  * structured questions go to SQL via database.queries.run_readonly_sql, never free text to the LLM
  * the LLM must not invent statistics: numbers come from SQL / predictions, advice from retrieved documents
"""
