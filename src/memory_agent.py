import logging

logger = logging.getLogger(__name__)

class MemoryAgent:
    def __init__(self, memory_layer):
        self.memory_layer = memory_layer
    
    def update(self, data_type, **kwargs):
        try:
            if data_type == "conversation":
                self.memory_layer.store_conversation(**kwargs)
            elif data_type == "knowledge":
                self.memory_layer.store_knowledge(**kwargs)
            elif data_type == "agent_state":
                self.memory_layer.store_agent_state(**kwargs)
            logger.info(f"Memory updated: {data_type}")
            return {"status": "success", "confidence": 1.0}
        except Exception as e:
            logger.error(f"Memory update error: {e}")
            return {"status": "error", "confidence": 0.0}
    
    def retrieve(self, query, collection="knowledge_base", use_vector=True):
        try:
            if use_vector:
                results = self.memory_layer.search(query, collection)
            else:
                results = self.memory_layer.keyword_search(query.split(), collection)
            if results:
                logger.info(f"Retrieved: {results[0]['document'] if 'document' in results[0] else results}")
                return {"result": results, "confidence": 0.95 - results[0].get('distance', 0)}
            return {"result": "No relevant memory found", "confidence": 0.3}
        except Exception as e:
            logger.error(f"Retrieve error: {e}")
            return {"result": "Error retrieving", "confidence": 0.1}