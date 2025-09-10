import logging

logger = logging.getLogger(__name__)

class AnalysisAgent:
    def __init__(self, memory_layer):
        self.memory_layer = memory_layer
    
    def analyze(self, task, input_data, confidence=0.85):
        try:
            # Check prior analysis
            prior = self.memory_layer.search(task + str(input_data), collection_name="agent_state", top_k=1)
            if prior and prior[0]['distance'] < 0.3:
                logger.info(f"Analysis reused: {prior[0]['document']}")
                return {"result": prior[0]['document'], "confidence": prior[0]['metadata'].get('confidence', 0.8)}
            
            # Simple mock analysis
            if "compare" in task.lower():
                result = f"Comparison of {input_data}: Adam is often more effective than GD for noisy data."
            elif "summarize" in task.lower():
                result = f"Summary: {input_data[:100]}... Key trade-offs: speed vs accuracy."
            else:
                result = "Analysis: Default reasoning applied."
            logger.info(f"Analysis result: {result}")
            return {"result": result, "confidence": confidence}
        except Exception as e:
            logger.error(f"Analysis error: {e}")
            return {"result": "Error in analysis", "confidence": 0.2}