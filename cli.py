"""Chat with the multi-agent system in the terminal:  python cli.py"""
from app.agents import SupportSystem
from app.llm import model_name

if __name__ == "__main__":
    system, history = SupportSystem(), []
    print(f"ShopNest support ({model_name()}). Type 'quit' to exit.\n")
    while (msg := input("You: ").strip()) and msg.lower() not in ("quit", "exit"):
        out = system.ask(msg, history)
        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": out["answer"]}]
        print(f"\nBot: {out['answer']}")
        print(f"     [{' -> '.join(out['agents'])}]"
              + (f" sources={out['sources']}" if out["sources"] else "")
              + (f" tools={[t['tool'] for t in out['tool_calls']]}" if out["tool_calls"] else "")
              + (f" ticket={out['ticket_id']}" if out["ticket_id"] else "") + "\n")
