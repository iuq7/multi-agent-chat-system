from coordinator import Coordinator
import logging

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    coord = Coordinator()
    print("Multi-Agent System Ready. Type 'exit' to quit.")
    while True:
        query = input("User: ")
        if query.lower() == "exit":
            break
        response = coord.handle_query(query)
        print(f"System: {response}")