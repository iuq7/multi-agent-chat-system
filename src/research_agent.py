import logging

logger = logging.getLogger(__name__)

class ResearchAgent:
    def __init__(self, memory_layer):
        self.memory_layer = memory_layer
        self.mock_kb = {  # Pre-loaded mock data
            "neural networks": "Main types: CNN, RNN, Transformers.",
            "transformer architectures": "Efficient for NLP; high compute.",
            "reinforcement learning": "Papers: DQN, PPO; challenges: sample efficiency.",
            "machine learning optimization": "Techniques: Gradient Descent, Adam, RMSprop."
        }
    
    def research(self, task, confidence=0.9):
        try:
            # Check memory first to avoid redundancy
            prior = self.memory_layer.search(task, top_k=1)
            if prior and prior[0]['distance'] < 0.3:  # High similarity
                logger.info(f"Research reused from memory: {prior[0]['document']}")
                return {"result": prior[0]['document'], "confidence": prior[0]['metadata'].get('confidence', 0.8)}
            
            # Mock research
            result = next((v for k, v in self.mock_kb.items() if task.lower() in k.lower()), "No data found.")
            logger.info(f"Research result: {result}")
            return {"result": result, "confidence": confidence}
        except Exception as e:
            logger.error(f"Research error: {e}")
            return {"result": "Error in research", "confidence": 0.2}