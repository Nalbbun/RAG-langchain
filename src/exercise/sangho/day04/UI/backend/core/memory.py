import tiktoken
import openai
from backend.core.config import OPENAI_API_KEY

openai.api_key = OPENAI_API_KEY

class ChatMemoryManager:
    def __init__(self, model="gpt-4o", max_tokens=3000):
        self.model = model
        self.max_tokens = max_tokens
        try:
            self.encoder = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, messages):
        num_tokens = 0
        for message in messages:
            num_tokens += 3
            for key, value in message.items():
                if isinstance(value, str):
                    num_tokens += len(self.encoder.encode(value))
        num_tokens += 3
        return num_tokens

    def _summarize_old_conversations(self, text_chunk):
        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "너는 대화 요약 전문가야. 핵심만 3문장 이내로 요약해."},
                    {"role": "user", "content": f"다음 대화를 요약해줘:\n{text_chunk}"}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[Memory Error] 요약 실패: {e}")
            return text_chunk

    def optimize_history(self, messages):
        current_tokens = self.count_tokens(messages)
        if current_tokens <= self.max_tokens:
            return messages

        system_msgs = [msg for msg in messages if msg["role"] == "system"]
        chat_msgs = [msg for msg in messages if msg["role"] != "system"]

        preserve_count = 5 
        if len(chat_msgs) <= preserve_count:
            return messages

        to_summarize_msgs = chat_msgs[:-preserve_count]
        recent_msgs = chat_msgs[-preserve_count:]

        text_block = ""
        for msg in to_summarize_msgs:
            content = msg.get('content') or "" 
            text_block += f"{msg['role']}: {content}\n"

        summary_text = self._summarize_old_conversations(text_block)

        new_messages = system_msgs + [
            {"role": "system", "content": f"[이전 대화 요약 내역]: {summary_text}"}
        ] + recent_msgs
        return new_messages

memory_manager = ChatMemoryManager(max_tokens=4000)