import json
import requests
from datetime import datetime, timedelta
from pykrx import stock
from backend.core.config import KAKAO_REST_API_KEY, KAKAO_SEARCH_URL

def search_kakao_places(query: str, category_group_code: str = ""):
    print(f"[Backend] 카카오 검색: {query}")
    headers = {"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"}
    params = {"query": query, "size": 5, "sort": "accuracy"}
    if category_group_code:
        params["category_group_code"] = category_group_code

    try:
        response = requests.get(KAKAO_SEARCH_URL, headers=headers, params=params, timeout=5)
        response.raise_for_status()
        data = response.json().get("documents", [])
        if not data: return json.dumps({"result": "검색 결과 없음"})
        
        simple_places = [
            {
                "name": p['place_name'],
                "category": p['category_name'],
                "phone": p['phone'],
                "url": p['place_url'],
                "address": p['road_address_name'] or p['address_name']
            } for p in data
        ]
        return json.dumps(simple_places, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

def get_stock_analysis(ticker: str, start_date: str, end_date: str):
    if not end_date:
        end_date = datetime.now().strftime("%Y%m%d")
    
    if not start_date or start_date == end_date:
        end_dt = datetime.strptime(end_date, "%Y%m%d")
        start_date = (end_dt - timedelta(days=1)).strftime("%Y%m%d")

    print(f"\n[Backend] 주식 데이터 분석: {ticker} ({start_date}~{end_date})") 
    
    try:
        df = stock.get_market_ohlcv_by_date(
            fromdate=start_date, todate=end_date, ticker=ticker, adjusted=True
        )
        if df.empty:
            return json.dumps({"error": "해당 기간의 데이터가 없습니다."})

        df["일간수익률"] = df["종가"].pct_change()
        df["누적수익률"] = (1 + df["일간수익률"]).cumprod() - 1
        cum = (1 + df["일간수익률"].fillna(0)).cumprod()
        peak = cum.cummax()
        mdd = (cum / peak).cummin() - 1

        result = {
            "ticker": ticker,
            "period": f"{start_date} ~ {end_date}",
            "start_price": int(df.iloc[0]["종가"]),
            "end_price": int(df.iloc[-1]["종가"]),
            "total_return_pct": round(df["누적수익률"].iloc[-1] * 100, 2),
            "mdd_pct": round(mdd.iloc[-1] * 100, 2),
            "recent_trend": df.tail(3)["종가"].astype(int).tolist()
        }
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"분석 중 오류 발생: {str(e)}"})