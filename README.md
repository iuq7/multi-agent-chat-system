# Multi-Agent Chat System

## Architecture Overview
- **Coordinator**: Receives queries, decomposes (via Groq LLM or rules), routes to agents, synthesizes.
- **Agents**: Research (mock KB), Analysis (reasoning), Memory (Chroma vector DB).
- **Memory**: Chroma with 3 collections; vector (SentenceTransformers) + keyword search. Retrieval influences decisions (check first).
- Sequence: Query → Decompose → Memory check → Route (research → analysis) → Store → Respond.

## How to Run
1. `pip install -r requirements.txt`
2. Set `GROQ_API_KEY` in .env
3. `python src/main.py` (console)
4. Docker: `docker-compose up`

## Memory Design
- Collections: conversation_memory, knowledge_base, agent_state.
- Schema: Text + metadata (timestamp, topic, source, confidence, provenance).
- Retrieval: Vector similarity (>0.7 reuse) + keywords. Avoids redundancy.

## LLM Config
- Groq meta-llama/llama-4-scout-17b-16e-instruct model for decomposition/summarization.
- Fallback: Rule-based if API fails.

![Example Run](Screenshot.png)