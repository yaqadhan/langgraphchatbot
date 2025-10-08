from src.graph import create_graph
from langgraph.types import Command

def main():
    """Main chatbot loop"""
    graph = create_graph()
    config = {"configurable": {"thread_id": "1"}}
    
    print("Chatbot initialized! Type 'quit', 'exit', or 'q' to stop.")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            
            # Stream initial response
            events = list(graph.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                config,
                stream_mode="values",
            ))
            
            # Print messages
            for event in events:
                if "messages" in event:
                    event["messages"][-1].pretty_print()
            
            # Check if graph is interrupted (waiting for human assistance)
            state = graph.get_state(config)
            while state.next and state.tasks:
                # Check if there's an interrupt
                task = state.tasks[0]
                if task.interrupts:
                    interrupt_data = task.interrupts[0].value
                    
                    print("\n" + "=" * 50)
                    print("HUMAN ASSISTANCE REQUESTED")
                    print("=" * 50)
                    print(f"Query: {interrupt_data['query']}\n")
                    
                    # Get expert response from user
                    expert_response = input("Your expert response: ")
                    
                    print("\nResuming conversation with your input...\n")
                    
                    # Resume graph with expert response
                    events = list(graph.stream(
                        Command(resume={"data": expert_response}),
                        config,
                        stream_mode="values",
                    ))
                    
                    # Print messages
                    for event in events:
                        if "messages" in event:
                            event["messages"][-1].pretty_print()
                    
                    # Check state again
                    state = graph.get_state(config)
                else:
                    break
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            continue

if __name__ == "__main__":
    main()
