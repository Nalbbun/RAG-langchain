import gradio as gr
from ingest import RAG
# 화면 구성
rag = RAG()
with gr.Blocks() as demo:
    chatbot = gr.Chatbot()

    # 높이 맞춤
    with gr.Row(equal_height=True):
        msg = gr.Textbox(label="입력", scale=4)
        btn = gr.Button('Send', scale=1)
    
    # 
    upload_btn = gr.UploadButton("Upload PDF", file_types=[".pdf"])

    def user(history, user_message):
        history = history + [{'role': 'user', 'content': user_message}]
        return history, gr.update(value="")

    def bot(history):
        result = rag.get_ai_response(history)
        history = history + [{'role': 'assistant', 'content': ''}]
        for chunk in result:
            history[-1]['content'] += chunk
            yield history

    msg.submit(user, [chatbot, msg], [chatbot, msg], queue=False).then(
        bot, chatbot, chatbot
    )

demo.queue()
demo.launch(server_name='0.0.0.0') 