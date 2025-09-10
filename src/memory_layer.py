import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import uuid
import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MemoryLayer:
    def __init__(self):
        self.client = chromadb.Client(Settings(persist_directory="./chroma_db"))
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.conversation_collection = self.client.get_or_create_collection("conversation_memory")
        self.knowledge_collection = self.client.get_or_create_collection("knowledge_base")
        self.agent_state_collection = self.client.get_or_create_collection("agent_state")
    
    def _embed_text(self, text):
        return self.embedder.encode(text).tolist()
    
    def store_conversation(self, query, response, metadata={}):
        id = str(uuid.uuid4())
        timestamp = datetime.datetime.now().isoformat()
        metadata.update({"timestamp": timestamp, "type": "conversation"})
        embedding = self._embed_text(response)
        self.conversation_collection.add(ids=[id], embeddings=[embedding], metadatas=[metadata], documents=[response])
        logger.info(f"Stored conversation: {id}")
    
    def store_knowledge(self, fact, topic, source, confidence=0.8, provenance=""):
        id = str(uuid.uuid4())
        timestamp = datetime.datetime.now().isoformat()
        metadata = {"timestamp": timestamp, "topic": topic, "source": source, "confidence": confidence, "provenance": provenance, "type": "knowledge"}
        embedding = self._embed_text(fact)
        self.knowledge_collection.add(ids=[id], embeddings=[embedding], metadatas=[metadata], documents=[fact])
        logger.info(f"Stored knowledge: {id} on topic {topic}")
    
    def store_agent_state(self, agent_id, task_id, output, confidence=0.8):
        id = str(uuid.uuid4())
        timestamp = datetime.datetime.now().isoformat()
        metadata = {"timestamp": timestamp, "agent_id": agent_id, "task_id": task_id, "confidence": confidence, "type": "agent_state"}
        embedding = self._embed_text(output)
        self.agent_state_collection.add(ids=[id], embeddings=[embedding], metadatas=[metadata], documents=[output])
        logger.info(f"Stored agent state: {id} for {agent_id}")
    
    def search(self, query, collection_name="knowledge_base", top_k=3, min_similarity=0.5):
        collection = self.client.get_collection(collection_name)
        embedding = self._embed_text(query)
        results = collection.query(query_embeddings=[embedding], n_results=top_k)
        filtered = [
            {"document": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0])
            if dist < (1 - min_similarity)  # Chroma uses cosine distance (0=similar, 1=dissimilar)
        ]
        logger.info(f"Search in {collection_name}: Found {len(filtered)} results")
        return filtered
    
    def keyword_search(self, keywords, collection_name="knowledge_base"):
        # Simple metadata filter (Chroma supports it)
        collection = self.client.get_collection(collection_name)
        results = collection.get(where={"topic": {"$in": keywords}})  # Approximate keyword match
        logger.info(f"Keyword search in {collection_name}: Found {len(results['documents'])}")
        return results['documents']