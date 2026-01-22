from typing import List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# 1. 단일 리뷰 스키마
class ReviewData(BaseModel):
    store_name: str = Field(description="식당 이름 (알 수 없으면 '정보 없음')")
    visit_date: Optional[str] = Field(description="방문 날짜 (YYYY-MM-DD), 없으면 null")
    menus: List[str] = Field(description="주문한 메뉴 목록")
    sentiment: str = Field(description="리뷰의 감성 (긍정/부정)")
    summary: str = Field(description="리뷰 요약 (한 문장)")

# 2. [추가됨] 리뷰 리스트 스키마 (컨테이너)
class ReviewList(BaseModel):
    reviews: List[ReviewData] = Field(description="추출된 리뷰들의 목록")

class LLMProcessor:
    def __init__(self, api_key: str):
        self.llm = ChatOpenAI(
            model="gpt-4o", 
            temperature=0,
            openai_api_key=api_key
        )
        # [수정] 파서의 대상을 단일 객체에서 리스트 컨테이너로 변경
        self.parser = PydanticOutputParser(pydantic_object=ReviewList)

    def parse_review(self, text: str) -> List[ReviewData]:
        prompt = PromptTemplate(
            template="""
            다음 텍스트에서 식당 리뷰들을 찾아 정보를 추출하시오.
            리뷰가 여러 개라면 모두 추출하여 리스트로 반환하시오.
            
            [텍스트]
            {text}
            
            [형식 지침]
            {format_instructions}
            """,
            input_variables=["text"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )
        
        chain = prompt | self.llm | self.parser
        result = chain.invoke({"text": text})
        
        # 결과 객체(ReviewList)에서 실제 리스트(.reviews)만 반환
        return result.reviews

    def restore_review(self, data: ReviewData) -> str:
        prompt = PromptTemplate(
            template="""
            다음 데이터를 바탕으로 블로그 스타일의 맛집 리뷰를 다시 작성하시오.
            이모지를 사용하여 생동감 있게 작성해 주세요.
            
            [데이터]
            {data}
            """,
            input_variables=["data"]
        )
        
        chain = prompt | self.llm
        return chain.invoke({"data": data.model_dump_json()}).content