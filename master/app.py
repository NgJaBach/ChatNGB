import gradio as gr
from Utils.LLM_call import ask
from Utils.Logger import log_to_file
import uuid

LLM_NAME = "gpt-oss:20b"
MAX_HISTORY_CONVERSATION = 50

def process(message: str, history: list[list[str]]) -> str:
    # print(history)
    history = history[-MAX_HISTORY_CONVERSATION:]
    conversation = "".join(f"{history[i]['role']}: {history[i]['content']}\n" for i in range(len(history)))
    query = conversation + f"User: {message}\nBot:"
    return ask(llm_name=LLM_NAME, user=query)

# --- Chatbot Logic ---
def chatbot_logic(message: str, history: list, request: gr.Request) -> any:
    if hasattr(request, "session_hash"):
        user_id = request.session_hash
    else:
        user_id = str(uuid.uuid4())
    log_path = f"Users_Data/{user_id}.txt"
    log_to_file(log_dir=log_path, message=f"User message: {message}")
    response = process(message, history)
    log_to_file(log_dir=log_path, message=f"Bot response: {response}")
    log_to_file(log_dir=log_path,message="="*50 + "\n\n")
    yield response

# Create the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("<center><h1>ChatNGB (Beta)</h1></center>")
    gr.ChatInterface(
        fn=chatbot_logic,
        title="Chat with Nguyen Gia Bach",
        theme="soft",
        save_history=True,
        type="messages",
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(debug=True, share=True)
