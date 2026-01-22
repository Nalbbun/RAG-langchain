from typing import List
from database import DBConnection
from llm_processor import ReviewData

class ReviewRepository:
    def save(self, data: ReviewData):
        """리뷰 데이터 1개를 저장"""
        with DBConnection() as conn:
            cursor = conn.cursor()
            json_str = data.model_dump_json()
            cursor.execute(
                "INSERT INTO parsed_reviews (store_name, full_json) VALUES (?, ?)",
                (data.store_name, json_str)
            )
            conn.commit()
            print(f"[Repository] 저장 완료: {data.store_name}")

    def get_latest(self) -> ReviewData:
        """가장 최근 1개 조회"""
        with DBConnection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT full_json FROM parsed_reviews ORDER BY id DESC LIMIT 1")
            row = cursor.fetchone()
            if row:
                return ReviewData.model_validate_json(row[0])
            return None

    # [추가됨] 모든 리뷰 조회
    def get_all(self) -> List[ReviewData]:
        """DB에 저장된 모든 리뷰를 가져옵니다 (최신순)"""
        with DBConnection() as conn:
            cursor = conn.cursor()
            # ID 역순(최신순)으로 전체 조회
            cursor.execute("SELECT full_json FROM parsed_reviews ORDER BY id DESC")
            rows = cursor.fetchall()
            
            # 리스트 컴프리헨션으로 변환: [Row -> ReviewData 객체]
            return [ReviewData.model_validate_json(row[0]) for row in rows]