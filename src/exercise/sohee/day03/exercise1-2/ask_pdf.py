# 실습 #2: 만든 ChatGPT 어플리케이션을 gradio 인터페이스로 수정하시오. 
# 파일을 VectorDB로 변환하는 ingest.py와 해당 VectorDB를 사용하는 ask_pdf.py 두개 파일로 생성하시오. 
#스트리밍을 사용하시오. (시간이 된다면) 파일 업로드 기능을 추가한다.

# ask_pdf.py
import gradio as gr
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

DB_PATH = "vector_db"

# VectorDB 로드
embedding = OpenAIEmbeddings()
vectorstore = FAISS.load_local(
    DB_PATH,
    embedding,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever()

# Prompt
prompt = ChatPromptTemplate.from_template("""
다음 문서 내용에만 근거해서 질문에 답하세요.
문서에 없는 내용이면 "문서에 근거한 답변을 찾을 수 없습니다."라고 말하세요.

문서:
{context}

질문:
{question}
""")

# Streaming LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    streaming=True
)

chain = (
    RunnableParallel(
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
    )
    | prompt
    | llm
    | StrOutputParser()
)

# 스트리밍 응답 함수
def ask(question):
    result = ""
    for chunk in chain.stream(question):
        result += chunk
        yield result

# Gradio UI
demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(label="PDF에 질문하기", lines=10),
    outputs=gr.Textbox(label="답변", lines=10, interactive=False),
    title="📄 PDF 기반 ChatGPT (RAG)",
    description="PDF 문서를 VectorDB로 변환하여 근거 기반 답변을 제공합니다."
)

if __name__ == "__main__":
    demo.launch()
