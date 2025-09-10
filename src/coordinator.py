from groq import Groq
import os
import logging
from dotenv import load_dotenv
from research_agent import ResearchAgent
from analysis_agent import AnalysisAgent
from memory_agent import MemoryAgent
from memory_layer import MemoryLayer
import uuid

load_dotenv()
logger = logging.getLogger(__name__)

class Coordinator:
    def __init__(self):
        self.memory_layer = MemoryLayer()
        self.research_agent = ResearchAgent(self.memory_layer)
        self.analysis_agent = AnalysisAgent(self.memory_layer)
        self.memory_agent = MemoryAgent(self.memory_layer)
        self.llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.conversation_history = []  # Global state
    
    def _decompose_task(self, query):
        try:
            # LLM for decomposition
            completion = self.llm_client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",  # Free tier model
                messages=[{"role": "user", "content": f"Decompose this query into sub-tasks for research, analysis, memory: {query}. Output as list."}]
            )
            tasks = completion.choices[0].message.content.strip().split("\n")
            logger.info(f"LLM decomposed: {tasks}")
            return tasks
        except Exception as e:
            logger.warning(f"LLM error: {e}. Falling back to rule-based.")
            # Rule-based fallback
            if "what did we" in query.lower():
                return ["memory_retrieve"]
            elif "analyze" in query.lower() or "compare" in query.lower():
                return ["research", "analyze"]
            else:
                return ["research"]
    
    def handle_query(self, query):
        try:
            # Maintain context
            self.conversation_history.append({"user": query})
            
            # Complexity analysis & decomposition
            tasks = self._decompose_task(query)
            results = {}
            task_id = str(uuid.uuid4())
            
            for task in tasks:
                # Prioritize: Check memory first
                mem_check = self.memory_agent.retrieve(query)
                if mem_check["confidence"] > 0.7:
                    results[task] = mem_check["result"]
                    logger.info(f"Reused memory for {task}")
                    continue
                
                # Route based on task
                if "research" in task.lower():
                    res = self.research_agent.research(task)
                    results["research"] = res
                    self.memory_agent.update("agent_state", agent_id="research", task_id=task_id, output=res["result"], confidence=res["confidence"])
                elif "analyze" in task.lower():
                    input_data = results.get("research", {}).get("result", "")
                    res = self.analysis_agent.analyze(task, input_data)
                    results["analysis"] = res
                    self.memory_agent.update("agent_state", agent_id="analysis", task_id=task_id, output=res["result"], confidence=res["confidence"])
                elif "memory" in task.lower():
                    res = self.memory_agent.retrieve(query)
                    results["memory"] = res
                
                # Error handling: Retry once
                if res.get("confidence", 0) < 0.5:
                    logger.warning("Low confidence, retrying...")
                    # Retry logic (simplified: call again)
                    if "research" in task.lower():
                        res = self.research_agent.research(task, confidence=0.6)
            
            # Synthesize
            final = " ".join([r.get("result", "") for r in results.values()])
            confidence = sum([r.get("confidence", 0) for r in results.values()]) / len(results) if results else 0.5
            
            # Update memories
            self.memory_agent.update("conversation", query=query, response=final)
            self.memory_agent.update("knowledge", fact=final, topic=query[:50], source="coordinator", confidence=confidence)
            
            self.conversation_history.append({"system": final})
            logger.info(f"Final response: {final} (confidence: {confidence})")
            return final
        except Exception as e:
            logger.error(f"Coordination error: {e}")
            return "Error processing query. Please try again."