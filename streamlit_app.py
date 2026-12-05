import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from dateutil import relativedelta as datere
import time
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import plotly.graph_objects as go
import os
from warnings import simplefilter
from bs4 import BeautifulSoup
import re
from math import log
from collections import Counter
import plotly.express as px
import itertools
import matplotlib.colors as mcolors
from supabase import Client, create_client
from sklearn.ensemble import IsolationForest
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

# ==================== 0. 頁面與字型設定 ====================
st.set_page_config(page_title="Jockey Race", layout="wide")

# --- 自動處理中文字型 (專為 Streamlit Cloud 設計) ---
FONT_URL = "https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Regular.otf"
FONT_FILE = "NotoSansCJKtc-Regular.otf"

@st.cache_resource
def get_chinese_font():
    # 如果字型檔不存在，則下載
    if not os.path.exists(FONT_FILE):
        with st.spinner("正在下載中文字型 (首次運行需要)..."):
            try:
                r = requests.get(FONT_URL)
                with open(FONT_FILE, "wb") as f:
                    f.write(r.content)
            except:
                st.warning("無法下載中文字型，圖表文字可能顯示為方框。")
                return None
    
    # 加入字型管理器
    if os.path.exists(FONT_FILE):
        fm.fontManager.addfont(FONT_FILE)
        # 設定 Matplotlib 全局字型
        plt.rcParams['font.family'] = fm.FontProperties(fname=FONT_FILE).get_name()
    return FONT_FILE
# 1. 確保連線被 Cache，不隨循環重複創建
def get_supabase_client() -> Client:
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])

supabase = get_supabase_client()

# 2. 安全寫入函式 (防止網路異常卡死主程序)
def safe_insert_alert(alerts_list):
    if not alerts_list:
        return
    try:
        # 使用批量寫入
        supabase.table("moneyflow_alerts").insert(alerts_list).execute()
    except Exception as e:
        print(f"[Supabase Error] 寫入警報失敗: {e}")
# 初始化字型
get_chinese_font()

st.title("🏇 Jockey Race 賽馬預測 (Streamlit 版)")

# ==================== 1. Session State 初始化 ====================
def init_session_state():
    defaults = {
        'monitoring': False, # 控制是否正在監控
        'reset': False,
        'odds_dict': {},
        'investment_dict': {},
        'overall_investment_dict': {},
        'weird_dict': {},
        'diff_dict': {},
        'race_dict': {},
        'post_time_dict': {},
        'numbered_list_dict': {},
        'race_dataframes': {},
        'ucb_dict': {},
        'count_history' : {},
        'api_called': False,
        'last_update': None,
        'last_db_save': 0.0,
        'jockey_ranking_df': pd.DataFrame(),
        'trainer_ranking_df': pd.DataFrame(),
        'top_rank_history': [],
        'top_4_history': [],
        'horse_history': {},
        'high_moneyflow_alerts': pd.DataFrame(columns=["分鐘","時間", "馬號", "當刻賠率", "moneyflow"]),
        'tce_investment_df': pd.DataFrame(),
        'tce_combo_dict': {"odds": pd.DataFrame(), "investment": pd.DataFrame()},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ==================== 2. 數據下載與處理函數 ====================

URL = "https://info.cld.hkjc.com/graphql/base/"

HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://bet.hkjc.com/",
    "Origin": "https://bet.hkjc.com",
    "Accept": "*/*",
    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}

# 白名單可用的 odds query（不要改欄位順序/空白也盡量別動）
ODDS_QUERY = """query racing($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
  raceMeetings(date: $date, venueCode: $venueCode) {
    pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
      id
      status
      sellStatus
      oddsType
      lastUpdateTime
      guarantee
      minTicketCost
      name_en
      name_ch
      leg {
        number
        races
      }
      cWinSelections {
        composite
        name_ch
        name_en
        starters
      }
      oddsNodes {
        combString
        oddsValue
        hotFavourite
        oddsDropValue
        bankerOdds {
          combString
          oddsValue
        }
      }
    }
  }
}"""

# 白名單可用的 investment query
INV_QUERY = """
query racing($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
  raceMeetings(date: $date, venueCode: $venueCode) {
    totalInvestment
    poolInvs: pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
      id
      leg {
        number
        races
      }
      status
      sellStatus
      oddsType
      investment
      mergedPoolId
      lastUpdateTime
    }
  }
}
"""

def _fetch_graphql_data(operation_name, query, variables):
    payload = {
        "operationName": operation_name,
        "variables": variables,
        "query": query,
    }
    session = requests.Session()
    for attempt in range(3):
        try:
            resp = session.post(URL, headers=HEADERS, json=payload, timeout=12)
            if resp.status_code != 200:
                st.warning(f"HTTP {resp.status_code} (attempt {attempt+1})")
                time.sleep(0.8)
                continue

            data = resp.json()
            if data.get("errors"):
                # 這裡可以看出是不是 WHITELIST / 其他錯誤
                st.error(f"GraphQL error: {data['errors']}")
                return None
            return data
        except Exception as e:
            st.error(f"連線異常: {e}")
            time.sleep(0.5)
    return None

def get_odds_data(Date, place, race_no, methodlist):
    variables = {
        "date": str(Date),          # 建議 "YYYY-MM-DD"
        "venueCode": place,         # "ST" / "HV"
        "raceNo": int(race_no),
        "oddsTypes": list(methodlist),
    }
    data = _fetch_graphql_data("racing", ODDS_QUERY, variables)

    odds_values = {
        "WIN": [], "PLA": [], "QIN": [], "QPL": [],
        "FCT": [], "TRI": [], "FF": [],
    }
    if not data:
        return odds_values

    for meeting in data.get("data", {}).get("raceMeetings") or []:
        for pool in meeting.get("pmPools") or []:
            odds_type = pool.get("oddsType")
            if odds_type not in odds_values:
                continue

            # 海外場過濾（保留你原本邏輯）
            if place not in ("ST", "HV"):
                pool_id = pool.get("id") or ""
                if len(pool_id) >= 10 and pool_id[8:10] != place:
                    continue

            odds_values[odds_type] = []
            for node in pool.get("oddsNodes") or []:
                raw = node.get("oddsValue")
                if raw == "SCR":
                    val = np.inf
                else:
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        continue

                if odds_type in ("QIN", "QPL", "FCT", "TRI", "FF"):
                    comb = node.get("combString")
                    if comb:
                        odds_values[odds_type].append((comb, val))
                else:
                    odds_values[odds_type].append(val)

    for o_type in ("QIN", "QPL", "FCT", "TRI", "FF"):
        if odds_values[o_type]:
            odds_values[o_type].sort(key=lambda x: x[0])

    return odds_values

def get_investment_data(Date, place, race_no, methodlist):
    variables = {
        "date": str(Date),
        "venueCode": place,
        "raceNo": int(race_no),
        "oddsTypes": list(methodlist),
    }
    data = _fetch_graphql_data("racing", INV_QUERY, variables)

    investments = {
        "WIN": [], "PLA": [], "QIN": [], "QPL": [],
        "FCT": [], "TRI": [], "FF": [],
    }
    if not data:
        return investments

    for meeting in data.get("data", {}).get("raceMeetings") or []:
        for pool in meeting.get("poolInvs") or []:
            odds_type = pool.get("oddsType")
            if odds_type not in investments:
                continue

            if place not in ("ST", "HV"):
                pool_id = pool.get("id") or ""
                if len(pool_id) >= 10 and pool_id[8:10] != place:
                    continue

            inv = pool.get("investment")
            if inv is not None:
                try:
                    investments[odds_type].append(float(inv))
                except (TypeError, ValueError):
                    pass
    return investments

def fetch_hkjc_jockey_ranking():
    # 目前 2026 年 1 月正處於 2025/26 賽季中期
    season = "25/26" 

    # 1. 完整的 Query Payload (與官方 F12 抓取內容完全一致，不進行任何簡化)
    query = """query rw_GetJockeyRanking($season: String) {
  jockeyStat(season: $season) {
    code
    name_ch
    name_en
    status
    id
    isCurSsn
    season
    ssnStat {
      numFirst
      numSecond
      numThird
      numFourth
      numFifth
      numStarts
      stakeWon
      trk
      ven
    }
    dhStat {
      numFirst
      numSecond
      numThird
      numFourth
      numFifth
      numStarts
      stakeWon
      trk
      ven
    }
  }
}"""

    # 官方請求通常包含 operationName
    payload = {
        "operationName": "rw_GetJockeyRanking",
        "variables": {
            "season": season
        },
        "query": query
    }

    # 2. 完整的 Headers (模擬瀏覽器真實環境，防止被攔截)
    headers = {
        "accept": "*/*",
        "accept-language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "content-type": "application/json",
        "priority": "u=1, i",
        "sec-ch-ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"Windows"',
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-site",
        "Referer": "https://racing.hkjc.com/racing/information/Chinese/Jockey/JockeyRanking.aspx",
        "Origin": "https://racing.hkjc.com",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    }

    try:
        # 執行請求
        response = requests.post(
            "https://info.cld.hkjc.com/graphql/base/", 
            json=payload, 
            headers=headers, 
            timeout=15
        )
        response.raise_for_status()
        result = response.json()

        # 錯誤處理邏輯
        if isinstance(result, list):
            return None, f"API 返回錯誤列表: {result[0].get('message')}"
            
        data = result.get("data")
        if not data:
            error_msg = result.get("errors", [{}])[0].get("message", "Unknown error")
            return None, f"GraphQL 錯誤: {error_msg}"

        jockeys = data.get("jockeyStat", [])
        if not jockeys:
            return None, f"找不到賽季 {season} 的資料 (請確認官方 API 是否變動)"

        rows = []
        for j in jockeys:
            # 解析 ssnStat (這是一個 List)
            ssn_stats = j.get("ssnStat", [])
            
            # 初始化數據容器
            stat_all = {}
            
            # 遍歷列表尋找 trk="ALL" and ven="ALL" (總計數據)
            if isinstance(ssn_stats, list):
                for s in ssn_stats:
                    if s.get("trk") == "ALL" and s.get("ven") == "ALL":
                        stat_all = s
                        break
                
                # 若找不到 ALL，則嘗試抓取第一筆
                if not stat_all and len(ssn_stats) > 0:
                    stat_all = ssn_stats[0]

            rows.append({
                "騎師編號": j.get("code"),
                "騎師": j.get("name_ch"),
                "英文名": j.get("name_en"),
                "勝": stat_all.get("numFirst", 0),
                "亞": stat_all.get("numSecond", 0),
                "季": stat_all.get("numThird", 0),
                "殿": stat_all.get("numFourth", 0),
                "第五": stat_all.get("numFifth", 0),
                "出賽": stat_all.get("numStarts", 0),
                "獎金": stat_all.get("stakeWon", 0),
                "賽季": j.get("season")
            })

        df = pd.DataFrame(rows)
        
        # 數據清理：轉換為數字以便排序
        numeric_cols = ["勝", "亞", "季", "殿", "第五", "出賽", "獎金"]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

        # 計算勝率
        df["勝率 (%)"] = (df["勝"] / df["出賽"].replace(0, 1) * 100).round(1)
        
        # 按照馬會排名規則排序 (勝 > 亞 > 季)
        df = df.sort_values(by=["勝", "亞", "季"], ascending=False).reset_index(drop=True)
        
        # 插入排名欄
        df.insert(0, "排名", df.index + 1)

        return df, None

    except Exception as e:
        return None, f"系統抓取異常: {str(e)}"

def fetch_hkjc_trainer_ranking():
    # 25/26 賽季，嚴格遵循官方格式
    season = "25/26"

    # 完全還原你提供的 Query 字串，不省略任何欄位
    query = """
query rw_GetTrainerRanking($season: String) {
  trainerStat(season: $season) {
    code
    name_ch
    name_en
    status 
    id
    isCurSsn
    season
    visitingIndex
    ssnStat {
      numFirst
      numSecond
      numThird
      numFourth
      numFifth
      numStarts
      stakeWon
      trk
      ven
    }
    dhStat {
      numFirst
      numSecond
      numThird
      numFourth
      numFifth
      numStarts
      stakeWon
      trk
      ven
    }
  }
}
"""

    # 嚴格遵循官方的 Payload 結構
    payload = {
        "operationName": "rw_GetTrainerRanking",
        "variables": {
            "season": season
        },
        "query": query
    }

    # 模擬 200 OK 請求所需的完整 Headers
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0",
        "Referer": "https://racing.hkjc.com/racing/information/Chinese/Trainers/TrainerRanking.aspx",
        "Origin": "https://racing.hkjc.com",
        "Accept": "*/*",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-site"
    }

    try:
        # 使用你測試成功的 URL
        url = "https://info.cld.hkjc.com/graphql/base/"
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        
        result = resp.json()

        # 檢查 GraphQL 內層是否有錯誤
        if "errors" in result:
            return None, f"GraphQL 錯誤: {result['errors'][0].get('message')}"

        data_section = result.get("data")
        if not data_section:
            return None, "API 回傳 data 欄位為空"

        # 關鍵：針對練馬師，Key 是 trainerStat
        trainers = data_section.get("trainerStat", [])
        if not trainers:
            return None, f"找不到賽季 {season} 的練馬師資料"

        rows = []
        for t in trainers:
            # 解析 ssnStat (List 格式)
            ssn_list = t.get("ssnStat", [])
            target_stat = {}
            
            # 遍歷尋找 trk="ALL" 且 ven="ALL" 的總計數據
            if isinstance(ssn_list, list):
                for s in ssn_list:
                    if s.get("trk") == "ALL" and s.get("ven") == "ALL":
                        target_stat = s
                        break
                # 保底邏輯：如果沒找到 ALL，取列表第一筆
                if not target_stat and len(ssn_list) > 0:
                    target_stat = ssn_list[0]

            # 封裝數據
            rows.append({
                "練馬師": t.get("name_ch", "").strip(),
                "勝": target_stat.get("numFirst", 0),
                "亞": target_stat.get("numSecond", 0),
                "季": target_stat.get("numThird", 0),
                "出賽": target_stat.get("numStarts", 0),
                "獎金": target_stat.get("stakeWon", 0)
            })

        df = pd.DataFrame(rows)
        # 強制轉換數字類型確保後續計算不報錯
        numeric_cols = ["勝", "亞", "季", "出賽", "獎金"]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        
        return df, None

    except Exception as e:
        return None, f"抓取異常: {str(e)}"
        
def fetch_horse_age_only(date_val, place_val, race_no):
    if place_val in ['ST','HV']:
        base_url = "https://racing.hkjc.com/racing/information/Chinese/racing/RaceCard.aspx?"
        date_str = str(date_val).replace('-', '/')
        url = f"{base_url}RaceDate={date_str}&Racecourse={place_val}&RaceNo={race_no}"
    
        try:
            # 使用同步 requests 取得網頁
            response = requests.get(url, timeout=20)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                # 這是馬會排位表每行馬匹數據的 class
                table_rows = soup.find_all('tr', class_='f_tac f_fs13')
                
                age_data = []
                for row in table_rows:
                    tds = row.find_all('td')
                    if tds[16]:  # 確保索引 16 (馬齡) 存在
                        age_data.append({
                            "編號": tds[0].text.strip(),
                            "馬名": tds[3].text.strip(),
                            "馬齡": tds[16].text.strip()
                        })
                
                # 返回 DataFrame 並設定編號為索引
                return pd.DataFrame(age_data).set_index("編號")
        except Exception as e:
            st.error(f"獲取馬齡失敗: {e}")
            return None


def save_odds_data(time_now,odds):
  for method in methodlist:
      if method in ['WIN', 'PLA']:
        if st.session_state.odds_dict[method].empty:
            # Initialize the DataFrame with the correct number of columns
            st.session_state.odds_dict[method] = pd.DataFrame(columns=np.arange(1, len(odds[method]) + 1))
        st.session_state.odds_dict[method].loc[time_now] = odds[method]
      elif method in ['QIN','QPL',"FCT","TRI","FF"]:
        if odds[method]:
          combination, odds_array = zip(*odds[method])
          if st.session_state.odds_dict[method].empty:
            st.session_state.odds_dict[method] = pd.DataFrame(columns=combination)
            # Set the values with the specified index
          st.session_state.odds_dict[method].loc[time_now] = odds_array
  #st.write(st.session_state.odds_dict)

def save_investment_data(time_now,investment,odds):
  for method in methodlist:
      if method in ['WIN', 'PLA']:
        if st.session_state.investment_dict[method].empty:
            # Initialize the DataFrame with the correct number of columns
            st.session_state.investment_dict[method] = pd.DataFrame(columns=np.arange(1, len(odds[method]) + 1))
        investment_df = [round(investments[method][0]  / 1000 / odd, 2) for odd in odds[method]]
        st.session_state.investment_dict[method].loc[time_now] = investment_df
      elif method in ['QIN','QPL',"FCT","TRI","FF"]:
        if odds[method]:
          combination, odds_array = zip(*odds[method])
          if st.session_state.investment_dict[method].empty:
            st.session_state.investment_dict[method] = pd.DataFrame(columns=combination)
          investment_df = [round(investments[method][0]  / 1000 / odd, 2) for odd in odds_array]
              # Set the values with the specified index
          st.session_state.investment_dict[method].loc[time_now] = investment_df

def investment_combined(time_now,method,df):
  sums = {}
  for col in df.columns:
      # Split the column name to get the numbers
      num1, num2 = col.split(',')
      # Convert to integers
      num1, num2 = int(num1), int(num2)

      # Sum the column values
      col_sum = df[col].sum()

      # Add the sum to the corresponding numbers in the dictionary
      if num1 in sums:
          sums[num1] += col_sum
      else:
          sums[num1] = col_sum

      if num2 in sums:
          sums[num2] += col_sum
      else:
          sums[num2] = col_sum

  # Convert the sums dictionary to a dataframe for better visualization
  sums_df = pd.DataFrame([sums],index = [time_now]) /2
  return sums_df

def get_overall_investment(time_now,dict):
    investment_df = st.session_state.investment_dict
    no_of_horse = len(investment_df['WIN'].columns)
    total_investment_df = pd.DataFrame(index =[time_now], columns=np.arange(1,no_of_horse +1))
    for method in methodlist:
        if method in ['WIN', 'PLA']:
            # Replace _append with pd.concat
            new_data = st.session_state.investment_dict[method].tail(1)
            st.session_state.overall_investment_dict[method] = pd.concat(
                [st.session_state.overall_investment_dict[method], new_data]
            )
            
        elif method in ['QIN', 'QPL']:
            if not investment_df[method].empty:
                # Replace _append with pd.concat
                new_data = investment_combined(time_now, method, st.session_state.investment_dict[method].tail(1))
                st.session_state.overall_investment_dict[method] = pd.concat(
                    [st.session_state.overall_investment_dict[method], new_data]
                )
            else:
                continue

    for horse in range(1,no_of_horse+1):
        total_investment = 0
        for method in methodlist:
            if method in ['WIN', 'PLA']:
                investment = st.session_state.overall_investment_dict[method][horse].values[-1]
            elif method in ['QIN','QPL']:
              if not investment_df[method].empty: 
                investment = st.session_state.overall_investment_dict[method][horse].values[-1]
              else:
                continue
            total_investment += investment
        total_investment_df[horse] = total_investment
    st.session_state.overall_investment_dict['overall'] = pd.concat([st.session_state.overall_investment_dict['overall'], total_investment_df])


def weird_data(time_now, investments, odds, methodlist):
    for method in methodlist:
        if st.session_state.investment_dict[method].empty or len(st.session_state.investment_dict[method]) < 2:
            continue
            
        latest_investment = st.session_state.investment_dict[method].tail(1).values
        # Using previous odds for expectation calculation might be safer, but logic follows user code
        last_time_odds_df = st.session_state.odds_dict[method].tail(2).head(1)
        
        if last_time_odds_df.empty: continue
        last_time_odds = last_time_odds_df.values
        
        try:
            pool_total = investments[method][0]
            expected = pool_total / 1000 / last_time_odds
            # Handling infinity/zero division
            expected = np.where(last_time_odds == np.inf, 0, expected)
            
            diff = np.round(latest_investment - expected, 0)
            diff_df = pd.DataFrame(diff, columns=st.session_state.investment_dict[method].columns, index=[time_now])

            if method in ['WIN','PLA']:
                st.session_state.diff_dict[method] = pd.concat([st.session_state.diff_dict.get(method, pd.DataFrame()), diff_df])
            elif method in ['QIN','QPL']:
                combined_diff = investment_combined(time_now, method, diff_df)
                st.session_state.diff_dict[method] = pd.concat([st.session_state.diff_dict.get(method, pd.DataFrame()), combined_diff])
        except Exception as e:
            # st.error(f"Error in weird_data: {e}")
            pass

def weird_data(investments):
    for method in methodlist:
        if st.session_state.investment_dict[method].empty:
            continue
            
        latest_investment = st.session_state.investment_dict[method].tail(1).values
        last_time_odds = st.session_state.odds_dict[method].tail(2).head(1)
        
         #Calculation logic remains the same
        expected_investment = investments[method][0] / 1000 / last_time_odds
        diff = (latest_investment - expected_investment).round(0)
        
        if method in ['WIN', 'PLA']:
             #Replace _append with pd.concat
            st.session_state.diff_dict[method] = pd.concat(
                [st.session_state.diff_dict[method], diff]
            )
        elif method in ['QIN', 'QPL']:
             #Replace _append with pd.concat
            combined_diff = investment_combined(time_now, method, diff)
            st.session_state.diff_dict[method] = pd.concat(
                [st.session_state.diff_dict[method], combined_diff]
            )
    
def change_overall(time_now):
    total_investment = 0
    for method in methodlist:
        # Summing the diffs for each method
        total_investment += st.session_state.diff_dict[method].sum(axis=0)
    
    # Create the single-row DataFrame for the current time
    total_investment_df = pd.DataFrame([total_investment], index=[time_now])
    
    # Replace _append with pd.concat
    st.session_state.diff_dict['overall'] = pd.concat(
        [st.session_state.diff_dict['overall'], total_investment_df]
    )
    
def time_str_show():
    # --- 時間處理與開跑倒數 ---
    HK_TZ = timezone(timedelta(hours=8))
    now = datetime.now(HK_TZ)
    post_time_dict = st.session_state.get("post_time_dict", {})
    post_time_raw = post_time_dict.get(
        race_no,
        post_time_dict.get(str(race_no))
    )

    if post_time_raw is not None and not pd.isna(post_time_raw):
        try:
            post_time = pd.Timestamp(post_time_raw)
            if post_time.tzinfo is None:
                post_time = post_time.tz_localize(HK_TZ)
            else:
                post_time = post_time.tz_convert(HK_TZ)

            seconds_left = (post_time - pd.Timestamp(now)).total_seconds()
            time_str = (
                "🏁 已開跑"
                if seconds_left <= 0
                else f" {int(seconds_left // 60)} 分"
            )
        except (TypeError, ValueError):
            time_str = "未載入"
    else:
        time_str = "未載入"

    # --- 最後同步時間 ---
    last_update = st.session_state.get("last_update")
    if last_update is not None:
        try:
            last_update_time = pd.Timestamp(last_update)
            if last_update_time.tzinfo is not None:
                last_update_time = last_update_time.tz_convert(HK_TZ)
            last_upd = last_update_time.strftime("%H:%M:%S")
        except (TypeError, ValueError):
            last_upd = "N/A"
    else:
        last_upd = "N/A"

    st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")
        
def request_tce_investment(
    date: str,
    venue_code: str,
    race_no: int,
    time_now=None
) -> pd.DataFrame:
    """請求三重彩投注額，以時間為 Index、馬號及名次為 Columns"""

    if isinstance(date, (datetime, pd.Timestamp)):
        date = date.strftime("%Y-%m-%d")
    elif hasattr(date, "strftime"):
        date = date.strftime("%Y-%m-%d")
    else:
        date = str(date)

    # 如果沒有傳入時間，就使用目前時間
    if time_now is None:
        time_now = datetime.now()

    # 取得現有歷史 DataFrame
    tce_df = st.session_state.get(
        "tce_investment_df",
        pd.DataFrame()
    )

    # 舊版 DataFrame 結構不符合新格式時，重新初始化
    if (
        not tce_df.empty 
        and (
            not isinstance(tce_df.columns, 
                           pd.MultiIndex) 
            or tce_df.columns.nlevels != 2
        )
    ):
        tce_df = pd.DataFrame()

    url = "https://info.cld.hkjc.com/graphql/base/"

    payload = {
        "operationName": "sp4e_racing_pmPool",
        "variables": {
            "date": date,
            "venueCode": venue_code,
            "raceNo": race_no,
            "oddsTypes": ["WIN", "TCEInvest"]
        },
        "query": """
        query sp4e_racing_pmPool($date:String$venueCode:String$oddsTypes:[OddsType]$raceNo:Int){raceMeetings(date:$date venueCode:$venueCode){pmPools(oddsTypes:$oddsTypes raceNo:$raceNo){id status sellStatus oddsType lastUpdateTime oddsLastUpdateTime guarantee minTicketCost name_en name_ch leg{number races}cWinSelections{composite name_ch name_en starters}oddsNodes{combString oddsValue hotFavourite oddsDropValue bankerOdds{combString oddsValue}}}}}
        """
    }

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0",
        "Referer": "https://racing.hkjc.com/racing/information/Chinese/Trainers/TrainerRanking.aspx",
        "Origin": "https://racing.hkjc.com",
        "Accept": "*/*",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-site"
    }

    try:
        resp = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=10)

        resp.raise_for_status()
        data = resp.json()

        meetings = data.get("data", {}).get("raceMeetings", [])

        if not meetings:
            st.session_state["tce_investment_df"] = tce_df
            return tce_df

        pools = meetings[0].get("pmPools", [])

        tce_pool = next(
            (p for p in pools if p.get("oddsType") == "TCEInvest"),
            None 
        )

        if not tce_pool or not tce_pool.get("oddsNodes"):
            st.session_state["tce_investment_df"] = tce_df
            return tce_df

        # ==================================================
        # 整理每匹馬的三個名次投注額
        # ==================================================
        tce_values = {}

        for node in tce_pool["oddsNodes"]:
            horse = str(node.get("combString", "")).strip()
            if not horse:
                continue
                
            inv = {
                str(b.get("combString")): int(b.get("oddsValue") or 0)
                for b in node.get("bankerOdds", [])
            }

            first = inv.get("1", 0)
            second = inv.get("2", 0)
            third = inv.get("3", 0)

            # 三個名次全部為 0，就視為退出馬匹，不儲存
            if first == 0 and second == 0 and third == 0:
                continue

            # 第一層：馬號
            # 第二層：名次
            tce_values[(horse, "第一名")] = first
            tce_values[(horse, "第二名")] = second
            tce_values[(horse, "第三名")] = third

        # 沒有有效投注資料
        if not tce_values:
            st.session_state["tce_investment_df"] = tce_df
            return tce_df

        # ==================================================
        # 建立當次時間的 DataFrame
        # ==================================================

        new_df = pd.DataFrame(
            [tce_values],
            index=[time_now]
        )

        new_df.columns = pd.MultiIndex.from_tuples(
            new_df.columns,
            names=["馬號", "名次"]
        )

        # ==================================================
        # 將新資料加入歷史 DataFrame
        # ==================================================

        # 同一個 time_now 不重複新增
        tce_df = tce_df.drop(
            index=time_now,
            errors="ignore"
        )

        tce_df = pd.concat(
            [tce_df, new_df],
            axis=0
        )

        # 不同時間可能出現不同馬號，合併所有 Columns
        tce_df = tce_df.fillna(0)

        # ==================================================
        # 按照馬號及名次排序
        # ==================================================

        rank_order = {
            "第一名": 1,
            "第二名": 2,
            "第三名": 3
        }

        sorted_columns = sorted(
            tce_df.columns.tolist(),
            key=lambda x: (
                int(x[0]) if str(x[0]).isdigit() else 9999,
                rank_order.get(x[1], 99)
            )
        )

        tce_df = tce_df.reindex(
            columns=pd.MultiIndex.from_tuples(
                sorted_columns,
                names=["馬號", "名次"]
            )
        )

        # 按時間排序
        tce_df = tce_df.sort_index()

        # ==================================================
        # 儲存歷史資料
        # ==================================================

        st.session_state["tce_investment_df"] = tce_df

        return tce_df

    except Exception as e:

        st.warning(f"TCEInvest 請求失敗: {e}")

        st.session_state["tce_investment_df"] = tce_df

        return tce_df




# ============================================================
# 1. 標準化馬號及時間
# ============================================================

def normalize_tce_horse_no(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    value = str(value).strip()
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (ValueError, TypeError):
        pass
    return value


def normalize_tce_datetime_index(index):
    dt_index = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    if dt_index.tz is not None:
        dt_index = dt_index.tz_convert(HK_TZ).tz_localize(None)
    return dt_index


def normalize_tce_timestamp(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(HK_TZ).tz_localize(None)
    return timestamp


# ============================================================
# 2. 取得馬名
# ============================================================

def get_tce_horse_metadata(race_no):
    horse_name_map = {}
    race_dataframes = st.session_state.get("race_dataframes", {})
    race_card_df = race_dataframes.get(race_no)

    if race_card_df is None:
        race_card_df = race_dataframes.get(str(race_no))

    if race_card_df is not None and not race_card_df.empty:
        for idx, row in race_card_df.iterrows():
            horse_no = normalize_tce_horse_no(row.get("馬號", idx))
            horse_name = row.get("馬名", "")
            if horse_no:
                horse_name_map[horse_no] = (
                    str(horse_name).strip() if pd.notna(horse_name) else ""
                )
    return horse_name_map


# ============================================================
# 3. 取得當刻至 4 分鐘前的 WIN 賠率
# ============================================================

def get_tce_win_odds_history(reference_time):
    odds_dict = st.session_state.get("odds_dict", {})
    odds_df = odds_dict.get("WIN", pd.DataFrame())

    if odds_df is None or odds_df.empty:
        return {}

    odds_history = odds_df.copy()
    odds_history.index = normalize_tce_datetime_index(odds_history.index)
    odds_history = odds_history.loc[~odds_history.index.isna()]
    odds_history = odds_history.sort_index()
    odds_history = odds_history[~odds_history.index.duplicated(keep="last")]

    if odds_history.empty:
        return {}

    reference_time = normalize_tce_timestamp(reference_time)
    odds_maps = {}

    # 分別取得當刻、1、2、3、4 分鐘前的賠率
    for minute in range(5):
        target_time = reference_time - pd.Timedelta(minutes=minute)
        available = odds_history[odds_history.index <= target_time]
        odds_map = {}

        if not available.empty:
            latest_row = available.iloc[-1]
            for horse_no, odds in latest_row.items():
                horse_no = normalize_tce_horse_no(horse_no)
                if not horse_no:
                    continue
                try:
                    odds_map[horse_no] = float(odds)
                except (TypeError, ValueError):
                    odds_map[horse_no] = np.nan

        odds_maps[minute] = odds_map

    return odds_maps


# ============================================================
# 4. 格式化投注額及賠率
# ============================================================

def format_tce_amount(amount):
    if pd.isna(amount):
        return "-"
    return f"{float(amount) / 1000:,.2f}K"


def format_tce_difference(difference):
    if pd.isna(difference):
        return "-"
    return f"{float(difference) / 1000:+,.2f}K"


def format_tce_odds(odds):
    if pd.isna(odds):
        return "-"
    if np.isinf(odds):
        return "SCR"
    return f"{float(odds):.1f}"


# ============================================================
# 5. 賠率箭咀比較及五階賠率顯示
# ============================================================

def get_odds_arrow(newer, older):
    try:
        newer = float(newer)
        older = float(older)
        if not np.isfinite(newer) or not np.isfinite(older):
            return "-"
        if newer < older:
            return "↓"
        elif newer > older:
            return "↑"
        else:
            return "→"
    except (TypeError, ValueError):
        return "-"


def format_tce_odds_history(row):
    odds_values = [
        row.get("當刻獨贏賠率", np.nan),
        row.get("1分鐘前獨贏賠率", np.nan),
        row.get("2分鐘前獨贏賠率", np.nan),
        row.get("3分鐘前獨贏賠率", np.nan),
        row.get("4分鐘前獨贏賠率", np.nan)
    ]

    if all(pd.isna(x) for x in odds_values):
        return "-"

    parts = [format_tce_odds(odds_values[0])]

    for i in range(1, 5):
        odds_str = format_tce_odds(odds_values[i])
        arrow = get_odds_arrow(odds_values[i - 1], odds_values[i])
        parts.append(f"{odds_str} {arrow}")

    return " - ".join(parts)


# ============================================================
# 6. 取得指定時間之前最近一次投注額
# ============================================================

def get_tce_amount_at_or_before(horse_history, target_time):
    history_before = horse_history[horse_history.index <= target_time]
    if history_before.empty:
        return np.nan
    return history_before.iloc[-1]


# ============================================================
# 7. TCE 投注額分析
# ============================================================

def analyze_tce_investment(tce_df, race_no):

    # --- 時間處理與開跑倒數 ---
    HK_TZ = timezone(timedelta(hours=8))
    now = datetime.now(HK_TZ)
    post_time_dict = st.session_state.get("post_time_dict", {})
    post_time_raw = post_time_dict.get(
        race_no,
        post_time_dict.get(str(race_no))
    )

    if post_time_raw is not None and not pd.isna(post_time_raw):
        try:
            post_time = pd.Timestamp(post_time_raw)
            if post_time.tzinfo is None:
                post_time = post_time.tz_localize(HK_TZ)
            else:
                post_time = post_time.tz_convert(HK_TZ)

            seconds_left = (post_time - pd.Timestamp(now)).total_seconds()
            time_str = (
                "🏁 已開跑"
                if seconds_left <= 0
                else f" {int(seconds_left // 60)} 分"
            )
        except (TypeError, ValueError):
            time_str = "未載入"
    else:
        time_str = "未載入"

    # --- 最後同步時間 ---
    last_update = st.session_state.get("last_update")
    if last_update is not None:
        try:
            last_update_time = pd.Timestamp(last_update)
            if last_update_time.tzinfo is not None:
                last_update_time = last_update_time.tz_convert(HK_TZ)
            last_upd = last_update_time.strftime("%H:%M:%S")
        except (TypeError, ValueError):
            last_upd = "N/A"
    else:
        last_upd = "N/A"

    st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")

    # --- 檢查 TCE 資料 ---
    if tce_df is None or tce_df.empty:
        st.warning("暫時沒有 TCE 投注資料。")
        return None

    if not isinstance(tce_df.columns, pd.MultiIndex):
        st.warning("TCE DataFrame 欄位格式不正確，預期欄位為 (馬號, 名次) 的 MultiIndex。")
        return None

    # --- 整理時間 Index ---
    df = tce_df.copy()
    df.index = normalize_tce_datetime_index(df.index)
    df = df.loc[~df.index.isna()]

    if df.empty:
        st.warning("TCE 資料沒有有效時間。")
        return None

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    latest_time = df.index[-1]
    one_min_ago = latest_time - pd.Timedelta(minutes=1)
    three_min_ago = latest_time - pd.Timedelta(minutes=3)

    # --- 取得馬名及五個時間點的 WIN 賠率 ---
    horse_name_map = get_tce_horse_metadata(race_no)
    odds_maps = get_tce_win_odds_history(latest_time)

    # --- 整理 TCE 欄位 ---
    # MultiIndex Level 0 = 馬號，Level 1 = 名次
    horse_columns = {}

    for col in df.columns:
        if not isinstance(col, tuple) or len(col) < 1:
            continue
        horse_no = normalize_tce_horse_no(col[0])
        if not horse_no:
            continue
        horse_columns.setdefault(horse_no, []).append(col)

    if not horse_columns:
        st.warning("找不到有效的 TCE 馬匹資料。")
        return None

    # --- 逐匹馬分析投注額及賠率 ---
    results = []

    for horse_no, columns in horse_columns.items():
        horse_df = df[columns].copy()
        horse_df = horse_df.apply(pd.to_numeric, errors="coerce")
        horse_history = horse_df.sum(axis=1, min_count=1).dropna().sort_index()

        if horse_history.empty or latest_time not in horse_history.index:
            continue

        latest_amount = horse_history.loc[latest_time]
        if pd.isna(latest_amount):
            continue

        # 一分鐘及三分鐘前投注額
        one_min_amount = get_tce_amount_at_or_before(horse_history, one_min_ago)
        three_min_amount = get_tce_amount_at_or_before(horse_history, three_min_ago)

        # 計算資金差距
        one_min_change = (
            latest_amount - one_min_amount
            if pd.notna(one_min_amount) else np.nan
        )
        three_min_change = (
            latest_amount - three_min_amount
            if pd.notna(three_min_amount) else np.nan
        )

        # 取得當刻至 4 分鐘前的獨贏賠率
        current_odds = odds_maps.get(0, {}).get(horse_no, np.nan)
        one_min_odds = odds_maps.get(1, {}).get(horse_no, np.nan)
        two_min_odds = odds_maps.get(2, {}).get(horse_no, np.nan)
        three_min_odds = odds_maps.get(3, {}).get(horse_no, np.nan)
        four_min_odds = odds_maps.get(4, {}).get(horse_no, np.nan)

        results.append({
            "馬號": horse_no,
            "馬名": horse_name_map.get(horse_no, ""),
            "當刻獨贏賠率": current_odds,
            "1分鐘前獨贏賠率": one_min_odds,
            "2分鐘前獨贏賠率": two_min_odds,
            "3分鐘前獨贏賠率": three_min_odds,
            "4分鐘前獨贏賠率": four_min_odds,
            "三分鐘前總投注額": three_min_amount,
            "三分鐘資金變化": three_min_change,
            "一分鐘前總投注額": one_min_amount,
            "一分鐘資金變化": one_min_change,
            "最新總投注額": latest_amount
        })

    if not results:
        st.warning("沒有足夠的 TCE 投注資料進行分析。")
        return None

    # --- 建立分析 DataFrame ---
    summary_df = pd.DataFrame(results)

    # --- 排序：一分鐘資金變化由高至低，當刻賠率由低至高 ---
    # 不限制馬匹數量
    summary_df = summary_df.sort_values(
        by=["一分鐘資金變化", "當刻獨贏賠率"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort"
    ).reset_index(drop=True)

    # --- 計算總投注額及資金變化 ---
    latest_total = summary_df["最新總投注額"].sum(min_count=1)
    one_min_total_change = summary_df["一分鐘資金變化"].sum(min_count=1)
    three_min_total_change = summary_df["三分鐘資金變化"].sum(min_count=1)

    # --- 顯示總投注額及資金變化 ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("最新總投注", format_tce_amount(latest_total))
    with col2:
        st.metric("三分鐘資金變化", format_tce_difference(three_min_total_change))
    with col3:
        st.metric("一分鐘資金變化", format_tce_difference(one_min_total_change))

    # --- 建立顯示表格 ---
    display_df = pd.DataFrame({
        "馬號": summary_df["馬號"],
        "馬名": summary_df["馬名"],
        "獨贏賠率": summary_df.apply(format_tce_odds_history, axis=1),
        "三分鐘前": summary_df["三分鐘資金變化"].apply(format_tce_difference),
        "一分鐘前": summary_df["一分鐘資金變化"].apply(format_tce_difference),
        "最新總投注": summary_df["最新總投注額"].apply(format_tce_amount)
    })

    #st.caption(
    #    "獨贏賠率順序：當刻 - 1分鐘前 - 2分鐘前 - 3分鐘前 - 4分鐘前。  \n"
    #    "每個箭咀均與前一個時間點比較：↓ 下跌，↑ 上升，→ 不變。"
    #)
    #st.caption("按一分鐘資金變化由高至低排序；正數代表投注增加，負數代表投注減少。")
    st.table(display_df)

    return {
        "horse_summary": summary_df,
        "display_df": display_df,
        "latest_total": latest_total,
        "one_min_total_change": one_min_total_change,
        "three_min_total_change": three_min_total_change,
        "latest_time": latest_time
    }


# ============================================================
# TCE Top Ranking
# ============================================================

def top_tce(tce_df, race_no):

    result = {
        "main_table": None,
        "plus_table": None,
        "plus_df": None,
        "notice_table": None
    }

    # --------------------------------------------------------
    # 1. 檢查資料
    # --------------------------------------------------------

    if (
        tce_df is None
        or tce_df.empty
        or not isinstance(tce_df.columns, pd.MultiIndex)
    ):
        return result

    df = tce_df.copy()

    HK_TZ = timezone(timedelta(hours=8))

    def normalize_index(index):
        index = pd.DatetimeIndex(
            pd.to_datetime(index, errors="coerce")
        )

        if index.tz is not None:
            index = index.tz_convert(HK_TZ).tz_localize(None)

        return index

    df.index = normalize_index(df.index)

    df = df.loc[~df.index.isna()]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if df.empty:
        return result

    # --------------------------------------------------------
    # 2. 整理每匹馬的三個名次投注額
    # --------------------------------------------------------

    horse_columns = {}

    for col in df.columns:

        if not isinstance(col, tuple) or len(col) < 2:
            continue

        horse_no = normalize_tce_horse_no(col[0])

        if horse_no:
            horse_columns.setdefault(horse_no, []).append(col)

    if not horse_columns:
        return result

    # 將第一、第二、第三名投注額加總
    total_df = pd.DataFrame(index=df.index)

    for horse_no, columns in horse_columns.items():

        values = df[columns].apply(
            pd.to_numeric,
            errors="coerce"
        )
        total_df[horse_no] = values.sum(
            axis=1,
            min_count=1)

    total_df = total_df.fillna(0)
    # --------------------------------------------------------
    # 3. 取得最初、目前、一分鐘及三分鐘前的投注額
    # --------------------------------------------------------

    latest_time = total_df.index[-1]
    def snapshot_at_or_before(target_time):
        available = total_df[total_df.index <= target_time]
        if available.empty:
            return total_df.iloc[0]

        return available.iloc[-1]

    first_row = total_df.iloc[0]
    last_row = total_df.iloc[-1]

    one_min_row = snapshot_at_or_before(latest_time - pd.Timedelta(minutes=1))
    three_min_row = snapshot_at_or_before(latest_time - pd.Timedelta(minutes=3))

    # --------------------------------------------------------
    # 4. 計算不同時間的排名
    # --------------------------------------------------------

    def calculate_rank(row):
        return (
            pd.to_numeric(row, errors="coerce")
            .fillna(0)
            .rank(method="min", ascending=False)
            .astype(int)
        )

    initial_rank = calculate_rank(first_row)
    current_rank = calculate_rank(last_row)
    previous_rank = calculate_rank(one_min_row)

    # 排名格式：1(+2)、3(-1)、5(0)
    def rank_change_text(old_rank, new_rank):
        change = int(old_rank) - int(new_rank)
        change_text = (
            f"+{change}" if change > 0
            else str(change))

        return f"{int(old_rank)}({change_text})"
    # --------------------------------------------------------
    # 5. 取得 WIN 賠率作參考
    # --------------------------------------------------------
    win_df = st.session_state.get("odds_dict", {}).get("WIN", pd.DataFrame())

    if isinstance(win_df, pd.DataFrame) and not win_df.empty:

        win_history = win_df.copy()
        win_history.index = normalize_index(win_history.index)
        win_history = win_history.loc[
            ~win_history.index.isna()
        ].sort_index()

    else:
        win_history = pd.DataFrame()

    def get_win_odds_at(target_time):
        if win_history.empty:
            return {}
       
        available = win_history[win_history.index <= target_time]
        if available.empty:
            return {}

        row = available.iloc[-1]
        odds_map = {}

        for horse_no, odds in row.items():
            horse_no = normalize_tce_horse_no(horse_no)
            if not horse_no:
                continue

            try:
                odds_map[horse_no] = float(odds)
            except (TypeError, ValueError):
                continue

        return odds_map

    initial_odds_map = get_win_odds_at(total_df.index[0])
    current_odds_map = get_win_odds_at(latest_time)
    horse_name_map = get_tce_horse_metadata(race_no)
    # --------------------------------------------------------
    # 6. 建立排名表
    # --------------------------------------------------------
    rows = []
    for horse_no in total_df.columns:

        latest_amount = float(last_row[horse_no])
        initial_amount = float(first_row[horse_no])

        one_min_amount = float(one_min_row[horse_no])
        three_min_amount = float(three_min_row[horse_no])

        now_rank = int(current_rank[horse_no])
        first_rank = int(initial_rank[horse_no])
        prev_rank = int(previous_rank[horse_no])
        
        rows.append({
            "馬號": horse_no,
            "馬名": horse_name_map.get(
                horse_no, ""
            ),
            "賠率": current_odds_map.get(
                horse_no, np.nan
            ),
            "最初賠率": initial_odds_map.get(
                horse_no, np.nan
            ),
            "排名": now_rank,
            "最初排名": rank_change_text(
                first_rank, now_rank
            ),
            "上一次排名": rank_change_text(
                prev_rank, now_rank
            ),
            # 所有金額統一使用 K
            "投注變化": (
                latest_amount - initial_amount
            ) / 1000,
            "投注": latest_amount / 1000,
            "一分鐘投注": (
                latest_amount - one_min_amount
            ) / 1000,
            "三分鐘投注": (
                latest_amount - three_min_amount
            ) / 1000
        })
    final_df = pd.DataFrame(rows)
    # --------------------------------------------------------
    # 7. 排序
    # --------------------------------------------------------
    final_df = final_df.sort_values(
        by=["排名", "賠率"],
        ascending=[True, True],
        na_position="last",
        kind="mergesort"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 8. 找出排名上升的馬匹
    # --------------------------------------------------------
    rows_with_plus = final_df[
        final_df["最初排名"].astype(str).str.contains(
            r"\+"
        )
        |
        final_df["上一次排名"].astype(str).str.contains(
            r"\+"
        )
    ][
        [
            "馬號",
            "馬名",
            "賠率",
            "最初排名",
            "上一次排名",
            "投注變化",
            "一分鐘投注",
            "三分鐘投注"
        ]
    ]
    # --------------------------------------------------------
    # 9. Styling
    # --------------------------------------------------------
    styled_df = final_df.style.format({
        "賠率": lambda x: format_tce_odds(x),
        "最初賠率": lambda x: format_tce_odds(x),
        "投注變化": "{:,.2f}k",
        "投注": "{:,.2f}k",
        "一分鐘投注": "{:,.2f}k",
        "三分鐘投注": "{:,.2f}k"
    }).map(
        highlight_change,
        subset=["最初排名", "上一次排名"]
    ).bar(
        subset=[
            "投注變化",
            "一分鐘投注",
            "三分鐘投注"
        ],
        color="rgba(173, 216, 230, 0.5)"
    ).hide(axis="index")
    result["main_table"] = styled_df
    result["plus_df"] = final_df
    if not rows_with_plus.empty:
        styled_plus = rows_with_plus.style.format({
            "賠率": lambda x: format_tce_odds(x),
            "投注變化": "{:,.2f}k",
            "一分鐘投注": "{:,.2f}k",
            "三分鐘投注": "{:,.2f}k"
        }).map(
            highlight_change,
            subset=["最初排名", "上一次排名"]
        ).bar(
            subset=[
                "投注變化",
                "一分鐘投注",
                "三分鐘投注"
            ],
            color="rgba(173, 216, 230, 0.5)"
        ).hide(axis="index")
        result["plus_table"] = styled_plus
    return result

# ============================================================
# 顯示 TCE Top
# ============================================================

def print_top_tce(tce_df, race_no):
    tables = top_tce(tce_df, race_no)
    if tables["main_table"] is None:
        st.info("暫時沒有足夠的 TCE 排名資料。")
        return
    st.markdown("### 三重彩 (TCE) 投注排名")
    st.caption(
        "排名按每匹馬第一、第二、第三名投注額總和計算。"
        "一分鐘投注及三分鐘投注均表示該段時間內的投注變化。")

    st.write(tables["main_table"].to_html(),unsafe_allow_html=True)
    if tables["plus_table"] is not None:
        st.markdown("#### 📈 排名上升的馬匹")
        st.write(tables["plus_table"].to_html(),unsafe_allow_html=True)

# ==================== 3. 繪圖函數 (簡化版) ====================
def print_bar_chart(time_now):
  post_time = st.session_state.post_time_dict[race_no]
  #st.write(post_time)
  #st.write(time_now)  
  time_25_minutes_before = np.datetime64((post_time - timedelta(minutes=25)).replace(tzinfo=None) )
  time_5_minutes_before = np.datetime64((post_time - timedelta(minutes=5)).replace(tzinfo=None))
  
  for method in print_list:
      odds_list = pd.DataFrame()
      df = pd.DataFrame()
      if method == 'overall':
          df = st.session_state.overall_investment_dict[method]
          change_data = st.session_state.diff_dict[method].iloc[-1]
      elif method == 'WIN&QIN':
          df = st.session_state.overall_investment_dict['WIN'] + st.session_state.overall_investment_dict['QIN']
          change_data_1 = st.session_state.diff_dict['WIN'].tail(30).sum(axis = 0) 
          change_data_2 = st.session_state.diff_dict['QIN'].tail(30).sum(axis = 0)
          odds_list = st.session_state.odds_dict['WIN']
      elif method == 'PLA&QPL':
          df = st.session_state.overall_investment_dict['PLA'] + st.session_state.overall_investment_dict['QPL']
          change_data_1 = st.session_state.diff_dict['PLA'].tail(30).sum(axis=0)
          change_data_2 = st.session_state.diff_dict['QPL'].tail(30).sum(axis=0)
          odds_list = st.session_state.odds_dict['PLA']
      elif method in methodlist:
          df = st.session_state.overall_investment_dict[method]
          change_data_1 = st.session_state.diff_dict[method].tail(30).sum(axis = 0)
          change_data_2 = pd.Series(0, index=df.columns)
          odds_list = st.session_state.odds_dict[method]
      if df.empty:
        continue
      fig, ax1 = plt.subplots(figsize=(12, 6))
      df.index = pd.to_datetime(df.index)
      df_1st = pd.DataFrame()
      df_1st_2nd = pd.DataFrame()
      df_2nd = pd.DataFrame()
      #df_3rd = pd.DataFrame()
      df_1st = df[df.index< time_25_minutes_before].tail(1)
      df_1st_2nd = df[df.index >= time_25_minutes_before].head(1)
      df_2nd = df[df.index >= time_25_minutes_before].tail(1)
      df_3rd = df[df.index>= time_5_minutes_before].tail(1)
       
      change_df_1 = pd.DataFrame([change_data_1.apply(lambda x: x*1 if x > 0 else x*1)],columns=change_data_1.index,index =[df.index[-1]])
      change_df_2 = pd.DataFrame([change_data_2.apply(lambda x: x*1 if x > 0 else x*1)],columns=change_data_2.index,index =[df.index[-1]])

      if method in ['WIN', 'PLA', 'WIN&QIN','PLA&QPL']:
        odds_list.index = pd.to_datetime(odds_list.index)
        odds_1st = odds_list[odds_list.index< time_25_minutes_before].tail(1)
        odds_2nd = odds_list[odds_list.index >= time_25_minutes_before].tail(1)
        #odds_3rd = odds_list[odds_list.index>= time_5_minutes_before].tail(1)

      bars_1st = None
      bars_2nd = None
      #bars_3rd = None
      # Initialize data_df
      if not df_1st.empty:
          data_df = df_1st
          data_df = data_df._append(df_2nd)
      elif not df_1st_2nd.empty:
          data_df = df_1st_2nd
          if not df_2nd.empty and not df_2nd.equals(df_1st_2nd):  # Avoid appending identical df_2nd
              data_df = data_df._append(df_2nd)
      else:
          data_df = pd.DataFrame()  # Fallback if both are empty
      #final_data_df = data_df._append(df_3rd)
      final_data_df = data_df
      sorted_final_data_df = final_data_df.sort_values(by=final_data_df.index[0], axis=1, ascending=False)
      diff = sorted_final_data_df.diff().dropna()
      diff[diff < 0] = 0
      X = sorted_final_data_df.columns
      X_axis = np.arange(len(X))
      sorted_change_1 = change_df_1[X]
      sorted_change_2 = change_df_2[X]
      if df_3rd.empty:
                  bar_colour = 'blue'
      else:
                  bar_colour = 'red'
      if not df_1st.empty:
          if df_2nd.empty:
                bars_1st = ax1.bar(X_axis, sorted_final_data_df.iloc[0], 0.4, label='投注額', color='pink')
          else:
                bars_2nd = ax1.bar(X_axis - 0.2, sorted_final_data_df.iloc[1], 0.4, label='25分鐘', color=bar_colour)
                bar = ax1.bar(X_axis+0.2,sorted_change_1.iloc[0],0.4,label='WIN/PLA改變',color='grey')
                if not sorted_change_2.empty:
                    bar = ax1.bar(X_axis+0.2,sorted_change_2.iloc[0].clip(lower=0),0.4,label='QIN/QPL改變',color='green',bottom = sorted_change_1.iloc[0].clip(lower=0))
                    bar = ax1.bar(X_axis+0.2,sorted_change_2.iloc[0].clip(upper=0),0.4,color='green',bottom = sorted_change_1.iloc[0].clip(upper=0))
                    
                #if not df_3rd.empty:
                    #bars_3rd = ax1.bar(X_axis, diff.iloc[0], 0.3, label='5分鐘', color='red')
      else:
            if df_2nd.equals(df_1st_2nd):
              bars_2nd = ax1.bar(X_axis - 0.2, sorted_final_data_df.iloc[0], 0.4, label='25分鐘', color=bar_colour)
            else:
                bars_2nd = ax1.bar(X_axis - 0.2, sorted_final_data_df.iloc[1], 0.4, label='25分鐘', color=bar_colour)
                bar = ax1.bar(X_axis+0.2,sorted_change_1.iloc[0],0.4,label='WIN/PLA改變',color='grey')
                if not sorted_change_2.empty:
                    bar = ax1.bar(X_axis+0.2,sorted_change_2.iloc[0].clip(lower=0),0.4,label='QIN/QPL改變',color='green',bottom = sorted_change_1.iloc[0].clip(lower=0))
                    bar = ax1.bar(X_axis+0.2,sorted_change_2.iloc[0].clip(upper=0),0.4,color='green',bottom = sorted_change_1.iloc[0].clip(upper=0))
                #if not df_3rd.empty:
                    #bars_3rd = ax1.bar(X_axis, diff.iloc[0], 0.3, label='5分鐘', color='red')
            #else:
                #bars_3rd = ax1.bar(X_axis-0.2, sorted_final_data_df.iloc[0], 0.4, label='5分鐘', color='red')
                #bar = ax1.bar(X_axis+0.2,sorted_change_df.iloc[0],0.4,label='改變',color='grey')

      # Add numbers above bars
      if method in ['WIN', 'PLA','WIN&QIN','PLA&QPL']:
        if bars_2nd is not None:
          sorted_odds_list_2nd = odds_2nd[X].iloc[0]
          for bar, odds in zip(bars_2nd, sorted_odds_list_2nd):
              yval = bar.get_height()
              ax1.text(bar.get_x() + bar.get_width() / 2, yval, odds, ha='center', va='bottom')
        #if bars_3rd is not None:
          #sorted_odds_list_3rd = odds_3rd[X].iloc[0]
          #for bar, odds in zip(bars_3rd, sorted_odds_list_3rd):
               # yval = bar.get_height()
                #ax1.text(bar.get_x() + bar.get_width() / 2, yval, odds, ha='center', va='bottom')
        elif bars_1st is not None:
          sorted_odds_list_1st = odds_1st[X].iloc[0]
          for bar, odds in zip(bars_1st, sorted_odds_list_1st):
              yval = bar.get_height()
              ax1.text(bar.get_x() + bar.get_width() / 2, yval, odds, ha='center', va='bottom')
      namelist_raw = st.session_state.race_dataframes[race_no]['馬名']
      namelist_sort = [str(i) + '. ' + str(namelist_raw.iloc[i - 1]) for i in X]
      formatted_namelist = [label.split('.')[0] + '.' + '\n'.join(label.split('.')[1]) for label in namelist_sort]
      
      plt.xticks(X_axis, formatted_namelist, fontsize=16)
      ax1.grid(color='lightgrey', axis='y', linestyle='--')
      ax1.set_ylabel('投注額',fontsize=15)
      ax1.tick_params(axis='y')
      fig.legend()
      HK_TZ = timezone(timedelta(hours=8))
      now_naive = datetime.now()
      now = now_naive + datere.relativedelta(hours=8)
      now = now.replace(tzinfo=HK_TZ)
      post_time_raw = st.session_state.post_time_dict.get(race_no)
            
      if post_time_raw is None:
                time_str = "未載入"
      else:
                # 確保 post_time 也有時區
                if post_time_raw.tzinfo is None:
                    post_time = post_time_raw.replace(tzinfo=HK_TZ)
                else:
                    post_time = post_time_raw  # 已有時區
            
                seconds_left = (post_time - now).total_seconds()
                
                if seconds_left <= 0:
                    time_str = "已開跑"
                else:
                    minutes = int(seconds_left // 60)
                    time_str = f"離開跑 {minutes} 分"  
      if method == 'overall':
          plt.title('綜合', fontsize=15)
      elif method == 'QIN':
          plt.title('連贏', fontsize=15)
      elif method == 'QPL':
          plt.title('位置Q', fontsize=15)
      elif method == 'WIN':
          plt.title('獨贏', fontsize=15)
      elif method == 'PLA':
          plt.title('位置', fontsize=15)
      elif method == 'WIN&QIN':
          plt.title(f'獨贏及連贏 | {time_str}', fontsize=15)
      elif method == 'PLA&QPL':
          plt.title(f'位置及位置Q | {time_str}', fontsize=15)          
      st.pyplot(fig)
def print_bubble(race_no, print_list):
    # 確保有數據
    if 'WIN' not in st.session_state.overall_investment_dict or st.session_state.overall_investment_dict['WIN'].empty:
        return

    for method in print_list:
        if method not in ['WIN&QIN', 'PLA&QPL']: continue
        
        try:
            if method == 'WIN&QIN':
                vol_win = st.session_state.overall_investment_dict.get('WIN', pd.DataFrame())
                vol_qin = st.session_state.overall_investment_dict.get('QIN', pd.DataFrame())
                diff_win = st.session_state.diff_dict.get('WIN', pd.DataFrame())
                diff_qin = st.session_state.diff_dict.get('QIN', pd.DataFrame())
                method_name = ['WIN','QIN']
            else:
                vol_win = st.session_state.overall_investment_dict.get('PLA', pd.DataFrame())
                vol_qin = st.session_state.overall_investment_dict.get('QPL', pd.DataFrame())
                diff_win = st.session_state.diff_dict.get('PLA', pd.DataFrame())
                diff_qin = st.session_state.diff_dict.get('QPL', pd.DataFrame())
                method_name = ['PLA','QPL']

            if vol_win.empty or vol_qin.empty or diff_win.empty or diff_qin.empty:
                continue

            total_volume = vol_win.tail(1) + vol_qin.tail(1)
            # Sum last 10 periods for delta
            delta_I = diff_win.tail(10).sum(axis=0) * 10
            delta_Q = diff_qin.tail(10).sum(axis=0) * 10
            
            df = pd.DataFrame({
                'horse': total_volume.columns.astype(str),
                'ΔI': delta_I.values,
                'ΔQ': delta_Q.values,
                '總投注量': total_volume.iloc[0].fillna(0).round(0).astype(int).values
            })
            
            df = df[df['總投注量'] > 0] # Filter out scratched
            if df.empty: continue

            HK_TZ = timezone(timedelta(hours=8))
            now_naive = datetime.now()
            now = now_naive + datere.relativedelta(hours=8)
            now = now.replace(tzinfo=HK_TZ)
            post_time_raw = st.session_state.post_time_dict.get(race_no)
            
            if post_time_raw is None:
                time_str = "未載入"
            else:
                # 確保 post_time 也有時區
                if post_time_raw.tzinfo is None:
                    post_time = post_time_raw.replace(tzinfo=HK_TZ)
                else:
                    post_time = post_time_raw  # 已有時區
            
                seconds_left = (post_time - now).total_seconds()
                
                if seconds_left <= 0:
                    time_str = "已開跑"
                else:
                    minutes = int(seconds_left // 60)
                    time_str = f"離開跑 {minutes} 分"
            # Normalization for bubble size
            raw_size = df['總投注量']
            bubble_size = 20 + (raw_size - raw_size.min()) / (raw_size.max() - raw_size.min() + 1e-6) * 80
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['ΔI'], y=df['ΔQ'],
                mode='markers+text',
                text=df['horse'],
                textposition="middle center",
                textfont=dict(color="white", size=22, weight="bold"),
                marker=dict(
                    size=bubble_size,
                    sizemode='area',
                    sizeref=2.*bubble_size.max()/(60**2),
                    color=df['ΔI'],
                    colorscale='Bluered_r',
                    reversescale=True,
                    line=dict(width=1, color='white'),
                    opacity=0.8
                ),
                hovertemplate="<b>馬號：%{text}</b><br>總量：%{customdata:,}K<br>Δ%{yaxis.title.text}: %{y:.1f}K<br>Δ%{xaxis.title.text}: %{x:.1f}K",
                customdata=df['總投注量']
            ))

            fig.add_hline(y=0, line_color="lightgrey")
            fig.add_vline(x=0, line_color="lightgrey")
            fig.update_layout(
                title=f"{method} 氣泡圖 (第{race_no}場) | {time_str}",
                xaxis_title=method_name[0],
                yaxis_title=method_name[1],
                height=500,
                margin=dict(l=20, r=20, t=40, b=20),
                dragmode=False
            )
            st.plotly_chart(fig, width='stretch')
            
        except Exception as e:
            st.error(f"Bubble Chart Error: {e}")
def top(method_odds_df, method_investment_df, method):
    result = {
        "main_table": None,
        "plus_table": None,
        "plus_df": None,
        "notice_table": None
    }
    one_min_no = int (60 / time_delay + 1) 
    third_min_no = int ((one_min_no - 1) * 3 + 1)
    # Extract the first row from odds DataFrame
    first_row_odds = method_odds_df.iloc[0]
    first_row_odds_df = first_row_odds.to_frame(name='Odds').reset_index()
    first_row_odds_df.columns = ['Combination', 'Odds']

    # Extract the last row from odds DataFrame
    last_row_odds = method_odds_df.iloc[-1]
    last_row_odds_df = last_row_odds.to_frame(name='Odds').reset_index()
    last_row_odds_df.columns = ['Combination', 'Odds']
    third_last_row_index = max(-len(method_odds_df), -third_min_no)
    third_last_row_odds = method_odds_df.iloc[third_last_row_index]
    third_last_row_odds_df = third_last_row_odds.to_frame(name='Odds').reset_index()
    third_last_row_odds_df.columns = ['Combination', 'Odds']
    # Extract the second last row from odds DataFrame (or the closest available row)
    second_last_row_index = max(-len(method_odds_df), -one_min_no)
    second_last_row_odds = method_odds_df.iloc[second_last_row_index]
    second_last_row_odds_df = second_last_row_odds.to_frame(name='Odds').reset_index()
    second_last_row_odds_df.columns = ['Combination', 'Odds']

    # Calculate the initial rank and initial odds
    first_row_odds_df['Initial_Rank'] = first_row_odds_df['Odds'].rank(method='min').astype(int)
    first_row_odds_df['Initial_Odds'] = first_row_odds_df['Odds']

    # Calculate the current rank and current odds
    last_row_odds_df['Current_Rank'] = last_row_odds_df['Odds'].rank(method='min').astype(int)
    last_row_odds_df['Initial_Rank'] = first_row_odds_df['Initial_Rank'].values
    last_row_odds_df['Initial_Odds'] = first_row_odds_df['Initial_Odds'].values

    # Calculate the previous rank using the second last row
    second_last_row_odds_df['Previous_Rank'] = second_last_row_odds_df['Odds'].rank(method='min').astype(int)
    last_row_odds_df['Previous_Rank'] = second_last_row_odds_df['Previous_Rank'].values

    # Calculate the change of rank
    last_row_odds_df['Change_of_Rank'] = last_row_odds_df['Initial_Rank'] - last_row_odds_df['Current_Rank']
    last_row_odds_df['Change_of_Rank'] = last_row_odds_df['Change_of_Rank'].apply(lambda x: f'+{x}' if x > 0 else (str(x) if x < 0 else '0'))

    # Combine the initial rank and change of rank into the same column format like 10 (+1)
    last_row_odds_df['Initial_Rank'] = last_row_odds_df.apply(lambda row: f"{row['Initial_Rank']}" f"({row['Change_of_Rank']})", axis=1)

    # Calculate the difference between the current rank and previous rank and add this difference to the previous rank in the format 10 (+1)
    last_row_odds_df['Change_of_Previous_Rank'] = last_row_odds_df['Previous_Rank'] - last_row_odds_df['Current_Rank']
    last_row_odds_df['Change_of_Previous_Rank'] = last_row_odds_df['Change_of_Previous_Rank'].apply(lambda x: f'+{x}' if x > 0 else (str(x) if x < 0 else '0'))
    last_row_odds_df['Previous_Rank'] = last_row_odds_df.apply(lambda row: f"{row['Previous_Rank']}" f"({row['Change_of_Previous_Rank']})", axis=1)

    # Rearrange the columns as requested
    final_df = last_row_odds_df[['Combination', 'Odds', 'Initial_Odds', 'Current_Rank', 'Initial_Rank', 'Previous_Rank']]

    # Format the odds to one decimal place using .loc to avoid SettingWithCopyWarning
    final_df.loc[:, 'Odds'] = final_df['Odds'].round(1)
    final_df.loc[:, 'Initial_Odds'] = final_df['Initial_Odds'].round(1)

    # Extract the first row from investment DataFrame
    first_row_investment = method_investment_df.iloc[0]
    first_row_investment_df = first_row_investment.to_frame(name='Investment').reset_index()
    first_row_investment_df.columns = ['Combination', 'Investment']

    # Extract the last row from investment DataFrame
    last_row_investment = method_investment_df.iloc[-1]
    last_row_investment_df = last_row_investment.to_frame(name='Investment').reset_index()
    last_row_investment_df.columns = ['Combination', 'Investment']

    # Extract the second last row from investment DataFrame (or the closest available row)
    second_last_row_index = max(-len(method_investment_df), -one_min_no)
    second_last_row_investment = method_investment_df.iloc[second_last_row_index]
    second_last_row_investment_df = second_last_row_investment.to_frame(name='Investment').reset_index()
    second_last_row_investment_df.columns = ['Combination', 'Investment']
    third_last_row_index = max(-len(method_investment_df), -third_min_no)
    third_last_row_investment = method_investment_df.iloc[third_last_row_index]
    third_last_row_investment_df = third_last_row_investment.to_frame(name='Investment').reset_index()
    third_last_row_investment_df.columns = ['Combination', 'Investment']
    # Calculate the difference in investment before sorting
    last_row_investment_df['Investment_Change'] = last_row_investment_df['Investment'] - first_row_investment_df['Investment'].values
    last_row_investment_df['Investment_Change'] = last_row_investment_df['Investment_Change'].apply(lambda x: x if x > 0 else 0)
    second_last_row_investment_df['Previous_Investment_Change'] = last_row_investment_df['Investment'] - second_last_row_investment_df['Investment'].values
    second_last_row_investment_df['Previous_Investment_Change'] = second_last_row_investment_df['Previous_Investment_Change'].apply(lambda x: x if x > 0 else 0)
    third_last_row_investment_df['Previous_Investment_Change'] = last_row_investment_df['Investment'] - third_last_row_investment_df['Investment'].values
    third_last_row_investment_df['Previous_Investment_Change'] = third_last_row_investment_df['Previous_Investment_Change'].apply(lambda x: x if x > 0 else 0)

    # Sort the final DataFrame by odds value
    final_df = final_df.sort_values(by='Odds')

    # Combine the investment data with the final DataFrame based on the combination
    final_df = final_df.merge(last_row_investment_df[['Combination', 'Investment_Change', 'Investment']], on='Combination', how='left')
    final_df = final_df.merge(second_last_row_investment_df[['Combination', 'Previous_Investment_Change']], on='Combination', how='left')
    final_df = final_df.merge(third_last_row_investment_df[['Combination', 'Previous_Investment_Change']], on='Combination', how='left')

    if method in ['WIN','PLA']:
        final_df.columns = ['馬匹', '賠率', '最初賠率', '排名', '最初排名', '上一次排名', '投注變化', '投注', '一分鐘投注','三分鐘投注']
        target_df = final_df
        rows_with_plus = target_df[
              target_df['最初排名'].astype(str).str.contains(r'\+') |
              target_df['上一次排名'].astype(str).str.contains(r'\+')
        ][['馬匹', '賠率', '最初排名', '上一次排名']]
          # Apply the conditional formatting to the 初始排名 and 前一排名 columns and add a bar to the 投資變化 column
        styled_df = final_df.style.format({
            '賠率': '{:.1f}',
            '最初賠率': '{:.1f}',
            '投注變化': '{:.2f}k',
            '投注': '{:.2f}k',
            '一分鐘投注': '{:.2f}k',
            '三分鐘投注': '{:.2f}k'
          }).map(highlight_change, subset=['最初排名', '上一次排名']).bar(subset=['投注變化', '一分鐘投注','三分鐘投注'], color='rgba(173, 216, 230, 0.5)').hide(axis='index')
        styled_rows_with_plus = rows_with_plus.style.format({'賠率': '{:.1f}'}).map(highlight_change, subset=['最初排名', '上一次排名']).hide(axis='index')
          # Display the styled DataFrame
        result["main_table"] = styled_df
        result["plus_table"] = styled_rows_with_plus 
        result["plus_df"] = target_df
      #st.write(styled_df.to_html(), unsafe_allow_html=True)
      #st.write(styled_rows_with_plus.to_html(), unsafe_allow_html=True)


    else:
        final_df.columns = ['組合', '賠率', '最初賠率', '排名', '最初排名', '上一次排名', '投注變化', '投注', '一分鐘投注','三分鐘投注']
        target_df = final_df.head(15)
        target_special_df = final_df.head(50)
        rows_with_plus = target_special_df[
              target_special_df['最初排名'].astype(str).str.contains(r'\+') |
              target_special_df['上一次排名'].astype(str).str.contains(r'\+')
        ][['組合', '賠率', '最初排名', '上一次排名', '一分鐘投注','三分鐘投注']]
        
    
          # Apply the conditional formatting to the 初始排名 and 前一排名 columns and add a bar to the 投資變化 column
        styled_df = target_df.style.format({
            '賠率': '{:.1f}',
            '最初賠率': '{:.1f}',
            '投注變化': '{:.2f}k',
            '投注': '{:.2f}k',
            '一分鐘投注': '{:.2f}k',
            '三分鐘投注': '{:.2f}k'
        }).map(highlight_change, subset=['最初排名', '上一次排名']).bar(subset=['投注變化', '一分鐘投注','三分鐘投注'], color='rgba(173, 216, 230, 0.5)').hide(axis='index')
        styled_rows_with_plus = rows_with_plus.style.format({
            '賠率': '{:.1f}',
            '一分鐘投注': '{:.2f}k',
            '三分鐘投注': '{:.2f}k'
        }).bar(subset=['一分鐘投注', '三分鐘投注'], color='rgba(173, 216, 230, 0.5)').map(highlight_change, subset=['最初排名', '上一次排名']).hide(axis='index')
          # Display the styled DataFrame
        result["main_table"] = styled_df
        result["plus_table"] = styled_rows_with_plus  
        result["plus_df"] = final_df
      #st.write(styled_df.to_html(), unsafe_allow_html=True)
        notice_df = None  
        if method in ["QIN","QPL","FCT","TRI","FF"]:
            if method in ["QIN"]:
              notice_df = final_df[(final_df['一分鐘投注'] >= 100) | (final_df['三分鐘投注'] >= 300)][['組合', '賠率', '一分鐘投注', '三分鐘投注']]
            elif method in ["QPL"]:
              notice_df = final_df[(final_df['一分鐘投注'] >= 200) | (final_df['三分鐘投注'] >= 600)][['組合', '賠率', '一分鐘投注', '三分鐘投注']]
            elif method in ["FCT"]:
              notice_df = final_df[(final_df['一分鐘投注'] >= 10) | (final_df['三分鐘投注'] >= 30)][['組合', '賠率', '一分鐘投注', '三分鐘投注']]
            else:
              notice_df = final_df[(final_df['一分鐘投注'] >= 5) | (final_df['三分鐘投注'] >= 15)][['組合', '賠率', '一分鐘投注', '三分鐘投注']]
        if notice_df is not None:
            styled_notice_df = notice_df.style.format({'賠率': '{:.1f}','一分鐘投注': '{:.2f}k','三分鐘投注': '{:.2f}k'}).bar(subset=['一分鐘投注','三分鐘投注'], color='rgba(173, 216, 230, 0.5)').hide(axis='index')
        result["notice_table"] = styled_notice_df  

    return result
      #col1, col2 = st.columns(2)
      #with col1:
        #st.write(styled_rows_with_plus.to_html(), unsafe_allow_html=True)
      #with col2:
        #st.write(styled_notice_df.to_html(), unsafe_allow_html=True)

def print_top():
  for method in top_list:
        if method == 'QIN':
            st.markdown("### 連贏賠率排名")
        elif method == 'QPL':
            st.markdown("### 位置Q賠率排名")
                  # --- 1. 時間處理與合併顯示 ---
        HK_TZ = timezone(timedelta(hours=8))
        now = datetime.now(HK_TZ)
        
        # 獲取開跑倒數
        post_time_raw = st.session_state.post_time_dict[race_no]
        if post_time_raw:
            post_time = post_time_raw.replace(tzinfo=HK_TZ) if post_time_raw.tzinfo is None else post_time_raw
            seconds_left = (post_time - now).total_seconds()
            time_str = "🏁 已開跑" if seconds_left <= 0 else f"⏳ 離開跑 {int(seconds_left // 60)} 分"
        else:
            time_str = "未載入"
        
        last_upd = st.session_state.last_update.strftime('%H:%M:%S') if st.session_state.get('last_update') else "N/A"
        st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")
        
        tables = top(st.session_state.odds_dict[method], st.session_state.investment_dict[method], method)
        if tables["main_table"]:
            st.write(tables["main_table"].to_html(), unsafe_allow_html=True)
        if tables["plus_table"] or tables["notice_table"]:
            col1, col2 = st.columns(2)
            with col1:
                if tables["plus_table"]:
                    st.write(tables["plus_table"].to_html(), unsafe_allow_html=True)
            with col2:
                if tables["notice_table"]:
                    st.write(tables["notice_table"].to_html(), unsafe_allow_html=True)
                    
def highlight_change(val):
    color = 'limegreen' if '+' in val else 'crimson' if '-' in val else ''
    return f'color: {color}'

import plotly.graph_objects as go
import pandas as pd
from datetime import datetime, timedelta

def print_plotly_advanced_bar(race_no, method): # 建議傳入 method 區分
    # 1. 取得對應數據 (這裡以 WIN/QIN 為例，你可以根據 method 調整)
    # 假設你的 method 分別是 'WIN&QIN' 或 'PLA&QPL'
    for method in print_list:
        # --- 1. 數據源判斷與提取 ---
        if method == 'WIN&QIN':
            df_base, df_top = st.session_state.overall_investment_dict['WIN'], st.session_state.overall_investment_dict['QIN']
            diff_base, diff_top = st.session_state.diff_dict['WIN'], st.session_state.diff_dict['QIN']
            odds_df = st.session_state.odds_dict['WIN']
            label_base, label_top = "WIN", "QIN"
        elif method == 'PLA&QPL':
            df_base, df_top = st.session_state.overall_investment_dict['PLA'], st.session_state.overall_investment_dict['QPL']
            diff_base, diff_top = st.session_state.diff_dict['PLA'], st.session_state.diff_dict['QPL']
            odds_df = st.session_state.odds_dict['PLA']
            label_base, label_top = "PLA", "QPL"
        elif method == 'PLA':
            df_base = st.session_state.overall_investment_dict['PLA']
            df_top = pd.DataFrame(0, index=df_base.index, columns=df_base.columns)
            diff_base = st.session_state.diff_dict['PLA']
            diff_top = pd.DataFrame(0, index=diff_base.index, columns=diff_base.columns)
            odds_df = st.session_state.odds_dict['PLA']
            label_base, label_top = "PLA", ""
    
        all_ts = df_base.index
        data_len = len(all_ts)
        if data_len < 1: return
    
        # --- 2. 準備馬名與排序 (以最新數據為準固定 X 軸) ---
        current_total = (df_base + df_top).iloc[-1]
        sorted_cols = current_total.sort_values(ascending=False).index
        namelist_raw = st.session_state.race_dataframes[race_no]['馬名']
        horse_labels = []
        for c in sorted_cols:
            name = namelist_raw.iloc[c-1]
            # 讓馬名垂直排列：每個字中間加 <br>
            vertical_name = "<br>".join(list(name))
            horse_labels.append(f"{c}.<br>{vertical_name}")
        post_time = st.session_state.post_time_dict[race_no].replace(tzinfo=None)
    
        # --- 3. 預先計算所有動畫幀 (Frames) ---
        frames = []
        for i, ts in enumerate(all_ts):
            ts_raw = ts.replace(tzinfo=None)
            time_diff = (post_time - ts_raw).total_seconds() / 60
            
            # 根據該幀的時間決定顏色
            if time_diff <= 5: 
                current_frame_color = 'rgb(255, 99, 132)'   # 紅 (5分內)
                show_diff = True
            elif time_diff <= 25: 
                current_frame_color = 'rgb(54, 162, 235)'   # 藍 (5-25分)
                show_diff = True
            else: 
                current_frame_color = 'rgb(255, 205, 210)' # 粉 (>25分)
                show_diff = False
    
            # 建立該幀的數據圖層
            frame_data = [
                go.Bar(
                    x=horse_labels, 
                    y=(df_base + df_top).iloc[i][sorted_cols], 
                    marker_color=current_frame_color, # ⬅️ 確保顏色被寫入這一幀
                    offsetgroup=1, 
                    text=odds_df.iloc[i][sorted_cols], 
                    textposition='outside', 
                    name='總投注'
                )
            ]
            
            # 25分內才顯示變動棒
            if time_diff <= 25:
                start_idx = max(0, i - 9)
                raw_c_base = diff_base.iloc[start_idx:i+1].sum(axis=0)[sorted_cols]
                raw_c_top = diff_top.iloc[start_idx:i+1].sum(axis=0)[sorted_cols]
                
                # --- 關鍵：執行放大邏輯 (正數 * 6, 負數 * 3) ---
                def amplify(val):
                    return val * 6 if val > 0 else val * 3
    
                amp_c_base = raw_c_base.apply(amplify)
                amp_c_top = raw_c_top.apply(amplify)
                frame_data.append(go.Bar(x=horse_labels, y=amp_c_base, marker_color='grey', offsetgroup=2, name=f'{label_base}變'))
                if method != 'PLA':
                    frame_data.append(go.Bar(x=horse_labels, y=amp_c_top, marker_color='green', offsetgroup=2, base=amp_c_base, name=f'{label_top}變'))
    
            frames.append(go.Frame(data=frame_data, name=ts.strftime("%H:%M:%S")))
    
            # --- 4. 配置佈局與 Plotly 滑塊 ---
            fig = go.Figure(
            data=frames[-1].data,
            layout=go.Layout(
                title=f"{method} 數據回溯",
                barmode='group',
                dragmode=False,
                # 1. 顯著增加高度 (例如從 500 改為 700 或 800)
                height=850, 
                
                # 2. 移除不必要的空白邊距，讓圖表充滿畫布
                # t (top), b (bottom), l (left), r (right)
                margin=dict(l=20, r=20, t=60, b=350), 
                
                xaxis={
                    'fixedrange': True,
                    'tickangle': 0,      # 既然馬名已經垂直處理，角度設為 0
                    'automargin': True,  # 強制自動補償標籤高度
                    'tickfont': {'size': 14}
                },
                yaxis={
                    'fixedrange': True,
                    # 確保金額不會被切掉
                    'automargin': True 
                },
                
                # 3. 圖例位置優化 (放在頂部，不佔用側面寬度)
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
    
                # 4. 滑塊配置
                sliders=[{
                    "active": data_len - 1,
                    "currentvalue": {"prefix": "時間: ", "offset": 30},
                    "pad": {"t": 180},
                    "steps": [
                        {
                            # 關鍵：redraw 設為 True，確保顏色切換能被渲染
                            "args": [[f.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                            "label": f.name,
                            "method": "animate",
                        } for f in frames
                    ]
                }]
            ),
            frames=frames
        )
    
        # 5. 使用 use_container_width=True 讓圖表隨網頁寬度自動撐滿
        latest_ts = all_ts[-1].strftime("%H%M%S")
        st.plotly_chart(fig, width='stretch', key=f"fluent_{race_no}_{method}_{latest_ts}")
def get_rank_font_colors(series):
    """
    對應原本的 highlight_change 邏輯：
    '+' -> limegreen (綠色)
    '-' -> crimson (紅色)
    其餘 -> white (白色)
    """
    colors = []
    for val in series:
        val_str = str(val)
        if '+' in val_str:
            colors.append('limegreen')
        elif '-' in val_str:
            colors.append('crimson')
        else:
            colors.append('white') # 預設顏色
    return colors
def print_henery_model(gamma=1.18):
    """
    Henery Model
    1. 保留原本 Henery 計算公式
    2. 全場過熱組合
    3. 個別馬匹過熱組合：Plotly 按鈕切換，不觸發 Streamlit rerun
    4. 歷史 Heatmap：按過熱組合數量排序，並顯示現時及之前賠率
    5. 個別馬匹表格高度按實際行數自動調整
    """

    # =========================================================
    # 1. 時間處理
    # =========================================================
    HK_TZ = timezone(timedelta(hours=8))
    now = datetime.now(HK_TZ)

    post_time_raw = st.session_state.post_time_dict.get(race_no)

    if post_time_raw:
        post_time = (
            post_time_raw.replace(tzinfo=HK_TZ)
            if post_time_raw.tzinfo is None
            else post_time_raw
        )
        seconds_left = (post_time - now).total_seconds()
        time_str = (
            "🏁 已開跑"
            if seconds_left <= 0
            else f"⏳ 離開跑 {int(seconds_left // 60)} 分"
        )
    else:
        time_str = "未載入"

    last_upd = (
        st.session_state.last_update.strftime('%H:%M:%S')
        if st.session_state.get('last_update')
        else "N/A"
    )

    st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")

    # =========================================================
    # 2. 數據檢查
    # =========================================================
    if 'odds_dict' not in st.session_state:
        return pd.DataFrame()

    win_df = st.session_state.odds_dict.get('WIN')
    qin_df = st.session_state.odds_dict.get('QIN')

    if (
        win_df is None or qin_df is None
        or win_df.empty or qin_df.empty
    ):
        return pd.DataFrame()

    # =========================================================
    # 3. 處理 WIN 獨贏賠率
    # =========================================================
    latest_win = win_df.iloc[-1]

    win_probs = {}
    win_odds_map = {}
    inv_sum = 0

    for col, odds in latest_win.items():
        try:
            h_num = int(float(str(col).strip()))
            val = pd.to_numeric(odds, errors='coerce')

            if pd.notna(val) and val > 0 and np.isfinite(val):
                win_probs[h_num] = 1.0 / val
                win_odds_map[h_num] = float(val)
                inv_sum += 1.0 / val

        except (ValueError, TypeError):
            continue

    if inv_sum == 0:
        return pd.DataFrame()

    for h in win_probs:
        win_probs[h] /= inv_sum
    all_horse_list = sorted(win_probs.keys())
    # =========================================================
    # 4. 處理 QIN 連贏賠率
    # =========================================================
    latest_qin = qin_df.iloc[-1]
    actual_qin = {}

    for comb_col, odds in latest_qin.items():
        val = pd.to_numeric(odds, errors='coerce')

        if pd.notna(val) and val > 0 and np.isfinite(val):
            nums = re.findall(r'\d+', str(comb_col))

            if len(nums) == 2:
                n1, n2 = int(nums[0]), int(nums[1])
                key = tuple(sorted([n1, n2]))
                actual_qin[key] = float(val)

    # =========================================================
    # 5. Henery Model 計算
    # =========================================================
    results = []
    horses = sorted(win_probs.keys())

    for h1, h2 in itertools.combinations(horses, 2):

        p1 = win_probs[h1]
        p2 = win_probs[h2]

        denom1 = sum(
            win_probs[h] ** gamma
            for h in horses if h != h1
        )

        denom2 = sum(
            win_probs[h] ** gamma
            for h in horses if h != h2
        )

        if denom1 <= 0 or denom2 <= 0:
            continue

        p_qin = (
            p1 * (p2 ** gamma / denom1)
            + p2 * (p1 ** gamma / denom2)
        )

        if p_qin <= 0:
            continue

        theo_odds = 1.0 / p_qin
        actual_odds = actual_qin.get((h1, h2))

        if actual_odds is not None:
            val_score = actual_odds / theo_odds

            results.append({
                "組合": f"{h1}-{h2}",
                "實時Q": actual_odds,
                "理論Q": round(theo_odds, 1),
                "Value": round(val_score, 2)
            })

    # =========================================================
    # 6. 取得原本排名資料
    # =========================================================
    plus_df_clean = pd.DataFrame(
        columns=['組合', '排名', '最初排名', '上一次排名']
    )

    investment_df = st.session_state.get(
        'investment_dict', {}
    ).get('QIN')

    if (
        not qin_df.empty
        and investment_df is not None
        and not investment_df.empty
    ):
        try:
            tables = top(
                st.session_state.odds_dict["QIN"],
                investment_df,
                "QIN"
            )

            plus_df = tables.get("plus_df")

            if (
                isinstance(plus_df, pd.DataFrame)
                and not plus_df.empty
                and '組合' in plus_df.columns
            ):
                for col in ['排名', '最初排名', '上一次排名']:
                    if col not in plus_df.columns:
                        plus_df[col] = ''

                plus_df_clean = plus_df[
                    ['組合', '排名', '最初排名', '上一次排名']
                ].copy()

                def normalize_comb(comb_str):
                    nums = re.findall(r'\d+', str(comb_str))

                    if len(nums) == 2:
                        n1, n2 = sorted(
                            [int(nums[0]), int(nums[1])]
                        )
                        return f"{n1}-{n2}"

                    return comb_str

                plus_df_clean['組合'] = (
                    plus_df_clean['組合'].apply(normalize_comb)
                )

        except Exception as e:
            st.warning(f"排名資料暫時無法載入：{e}")

    # =========================================================
    # 7. 建立完整 DataFrame
    # =========================================================
    full_df = pd.DataFrame(
        results,
        columns=['組合', '實時Q', '理論Q', 'Value']
    )

    if not full_df.empty:

        full_df = pd.merge(
            full_df,
            plus_df_clean,
            on='組合',
            how='left'
        )

        for col in ['排名', '最初排名', '上一次排名']:
            if col not in full_df.columns:
                full_df[col] = ''

        full_df = full_df[
            [
                '組合', '排名', '最初排名', '上一次排名',
                '實時Q', '理論Q', 'Value'
            ]
        ]

        full_df = full_df[
            pd.to_numeric(full_df['實時Q'], errors='coerce') < 100
        ]

    else:
        full_df = pd.DataFrame(
            columns=[
                '組合', '排名', '最初排名', '上一次排名',
                '實時Q', '理論Q', 'Value'
            ]
        )

    # =========================================================
    # 8. 全場過熱組合
    # =========================================================
    st.error("🔥 **過熱組合 (Value < 0.9)**")

    ov_df = full_df[
        pd.to_numeric(full_df['Value'], errors='coerce') < 0.9
    ].copy()

    def get_table_html(df, cmap_name):
        return (
            df.style
            .background_gradient(
                subset=['Value'],
                cmap=cmap_name
            )
            .format({
                "實時Q": "{:.1f}",
                "理論Q": "{:.1f}",
                "Value": "{:.2f}"
            })
            .hide(axis='index')
            .map(
                highlight_change,
                subset=['最初排名', '上一次排名']
            )
            .set_table_attributes(
                'style="width:100%; border-collapse:collapse; white-space:nowrap;"'
            )
            .to_html()
        )

    if not ov_df.empty:

        # 保留原本全場最多顯示 25 個過熱組合
        overheated_df = ov_df.copy()
        overheated_df['_排名排序'] = pd.to_numeric(
            overheated_df['排名'], errors='coerce'
        )
        overheated_df = (
            overheated_df
            .sort_values(
                ['_排名排序', '實時Q'],
                ascending=[True, True],
                na_position='last'
            )
            .head(25)
            .drop(columns='_排名排序')
        )

        st.markdown(
            get_table_html(overheated_df, 'Reds_r'),
            unsafe_allow_html=True
        )

    else:
        st.info("目前無過熱組合")
 
    # =========================================================
    # 10. 歷史過熱組合 Heatmap
    # =========================================================
    st.markdown("---")
    st.subheader("🔥 歷史熱度掃描 (Heatmap)")

    st.markdown(
        f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`"
    )

    # 使用 WIN 歷史時間作為 Heatmap 的時間軸
    sync_time = pd.to_datetime(
        win_df.index[-1],
        errors='coerce'
    )

    if pd.isna(sync_time):
        sync_time = pd.Timestamp.now(tz=HK_TZ)

    # ---------------------------------------------------------
    # 建立每匹馬的當刻過熱組合數量
    # ---------------------------------------------------------
    current_horse_counts = {
        str(h): 0 for h in all_horse_list
    }

    for h_num in all_horse_list:

        mask = ov_df['組合'].apply(
            lambda x: h_num in [
                int(n) for n in re.findall(r'\d+', str(x))
            ]
        )

        current_horse_counts[str(h_num)] = int(mask.sum())

    # ---------------------------------------------------------
    # 儲存歷史資料
    # ---------------------------------------------------------
    if 'horse_count_history' not in st.session_state:
        st.session_state.horse_count_history = {}

    if race_no not in st.session_state.horse_count_history:
        st.session_state.horse_count_history[race_no] = pd.DataFrame()

    hist_df = st.session_state.horse_count_history[race_no].copy()

    if not hist_df.empty:
        hist_df.index = pd.to_datetime(
            hist_df.index,
            errors='coerce'
        )
        hist_df = hist_df[~hist_df.index.isna()]
        hist_df.columns = hist_df.columns.astype(str)

    new_entry = pd.DataFrame(
        [current_horse_counts],
        index=[sync_time]
    )

    # 同一個時間點更新資料，不重複新增
    plot_data = pd.concat([
        hist_df,
        new_entry
    ])

    plot_data = plot_data[
        ~plot_data.index.duplicated(keep='last')
    ].tail(40)

    st.session_state.horse_count_history[race_no] = plot_data

    # ---------------------------------------------------------
    # 取得賠率資料
    # ---------------------------------------------------------
    latest_win = win_df.iloc[-1]

    # 保留原本使用的歷史位置
    prev_win = (
        win_df.iloc[-4]
        if len(win_df) >= 4
        else win_df.iloc[0]
    )

    prev_3_win = (
        win_df.iloc[-10]
        if len(win_df) >= 10
        else win_df.iloc[0]
    )

    # 建立馬號與 DataFrame 欄位的對照
    win_column_map = {}

    for col in win_df.columns:
        try:
            h_num = int(float(str(col).strip()))
            win_column_map[h_num] = col
        except (ValueError, TypeError):
            continue

    def get_horse_odds(row, horse_num):
        col_key = win_column_map.get(horse_num)

        if col_key is None:
            return np.nan

        val = pd.to_numeric(
            row.get(col_key, np.nan),
            errors='coerce'
        )

        if pd.notna(val) and np.isfinite(val) and val > 0:
            return float(val)

        return np.nan

    # ---------------------------------------------------------
    # Heatmap 排序
    # 第一排序：過熱組合數量由多至少
    # 第二排序：現時賠率由低至高
    # ---------------------------------------------------------
    if not plot_data.empty:

        # 只顯示目前過熱組合數量大於 2 的馬匹
        active_horses = [
            str(h)
            for h in plot_data.columns
            if pd.to_numeric(
                plot_data[h].iloc[-1],
                errors='coerce'
            ) > 2
        ]

        if active_horses:

            def heatmap_sort_key(h):

                count = pd.to_numeric(
                    plot_data[h].iloc[-1],
                    errors='coerce'
                )

                if pd.isna(count):
                    count = 0

                horse_num = int(h)

                odds = get_horse_odds(
                    latest_win,
                    horse_num
                )

                if pd.isna(odds):
                    odds = float('inf')

                return (-count, odds)

            # 按過熱數量排序；相同數量按賠率排序
            active_horses = sorted(
                active_horses,
                key=heatmap_sort_key
            )

            # -------------------------------------------------
            # 建立 Z 矩陣
            # -------------------------------------------------
            z_df = (
                plot_data[active_horses]
                .T
            )

            # -------------------------------------------------
            # Y 軸顯示馬號 + 即時賠率 + 之前賠率
            # -------------------------------------------------
            y_labels = []

            for h_str in active_horses:

                h_num = int(h_str)

                curr_o = get_horse_odds(
                    latest_win,
                    h_num
                )

                prev_o = get_horse_odds(
                    prev_win,
                    h_num
                )

                prev_3_o = get_horse_odds(
                    prev_3_win,
                    h_num
                )

                curr_text = (
                    f"{curr_o:.1f}"
                    if pd.notna(curr_o)
                    else "-"
                )

                prev_text = (
                    f"{prev_o:.1f}"
                    if pd.notna(prev_o)
                    else "-"
                )

                prev_3_text = (
                    f"{prev_3_o:.1f}"
                    if pd.notna(prev_3_o)
                    else "-"
                )

                label = (
                    f"<b>{h_num:02d} 號</b><br>"
                    f"<span>現時 {curr_text}</span><br>"
                    f"<span style='color:#999999'>"
                    f"之前 {prev_text} ｜ 更早 {prev_3_text}"
                    f"</span>"
                )

                y_labels.append(label)

            # -------------------------------------------------
            # Heatmap 顏色
            # -------------------------------------------------
            colorscale_thresholds = [
                [0.0, '#FFFFFF'],
                [0.1, '#FFEEEE'],
                [0.2, '#FFFF99'],
                [0.4, '#FFFF00'],
                [0.6, '#FF9999'],
                [0.8, '#FF0000'],
                [1.0, '#330066']
            ]

            max_count = pd.to_numeric(
                z_df.stack(),
                errors='coerce'
            ).max()

            if pd.isna(max_count):
                max_count = 10

            fixed_zmax = max(10, int(max_count))

            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=z_df.fillna(0).values,
                    x=z_df.columns,
                    y=y_labels,
                    ygap=2.5,
                    zmin=0,
                    zmax=fixed_zmax,
                    colorscale=colorscale_thresholds,
                    showscale=True,
                    colorbar=dict(
                        title=dict(
                            text="過熱組合數",
                            font=dict(
                                color="white",
                                size=18
                            )
                        ),
                        tickfont=dict(
                            color="white",
                            size=17
                        )
                    ),
                    hovertemplate=(
                        "時間: %{x|%H:%M:%S}<br>"
                        "%{y}<br>"
                        "過熱組合數: %{z}"
                        "<extra></extra>"
                    )
                )
            )

            # -------------------------------------------------
            # Heatmap 自動高度
            # 按實際顯示的馬匹數量調整
            # -------------------------------------------------
            dynamic_height = max(
                300,
                140 + len(active_horses) * 65
            )

            fig_heat.update_layout(
                height=dynamic_height,
                margin=dict(
                    t=20,
                    b=20,
                    l=230,
                    r=40
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                dragmode=False,
                font=dict(
                    color="white",
                    size=18
                ),
                xaxis=dict(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    fixedrange=True
                ),
                yaxis=dict(
                    showgrid=False,
                    title=dict(
                        text="馬號 / 賠率",
                        font=dict(size=19)
                    ),
                    fixedrange=True,
                    tickfont=dict(size=18),
                    autorange='reversed'
                )
            )

            st.plotly_chart(
                fig_heat,
                width='stretch',
                config={'displayModeBar': False}
            )

        else:
            st.info("目前沒有足夠數量的過熱組合可顯示 Heatmap。")

    return full_df
    
def get_adaptive_colors(values, cmap_name='Reds_r'):
    """
    回傳背景色列表與對應的字體顏色列表 (黑或白)
    """
    if len(values) == 0: return [], []
    
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=0.2, vmax=1.0) 
    
    bg_colors = []
    font_colors = []
    
    for v in values:
        # 1. 取得背景 RGBA
        rgba = cmap(norm(v))
        bg_hex = mcolors.to_hex(rgba)
        bg_colors.append(bg_hex)
        
        # 2. 計算亮度 (Luminance) 演算法
        # 公式: 0.299*R + 0.587*G + 0.114*B
        r, g, b, _ = rgba
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        
        # 3. 根據亮度決定字體顏色 (閾值通常設為 0.5)
        font_colors.append('white' if luminance < 0.5 else '#31333F')
        
    return bg_colors, font_colors
    
def plot_racing_monitor_dashboard():
    """
    整合賠率與投注量監控，併排顯示兩張獨立圖表
    """
    # 1. 檢查數據來源
    if 'odds_dict' not in st.session_state or 'overall_investment_dict' not in st.session_state:
        st.warning("數據加載中，請稍候...")
        return

    # 取得數據
    df_odds = st.session_state.odds_dict.get('WIN', pd.DataFrame())
    inv_dict = st.session_state.overall_investment_dict
    
    if df_odds.empty:
        st.info("暫無賠率數據")
        return

    # ---------------------------------------------------------
    # 2. 核心排序邏輯 (兩圖統一按賠率排序)
    # ---------------------------------------------------------
    latest_odds = df_odds.iloc[-1].sort_values()
    sorted_horses = latest_odds.index.tolist()
    top_6_horses = sorted_horses[:6]
    
    # 統一顏色序列
    colors = px.colors.qualitative.Dark24
    def get_horse_color(horse_name):
        # 根據馬號固定顏色，避免排名變動時顏色亂跳
        try:
            return colors[int(horse_name) % len(colors)]
        except:
            return "#FFFFFF"

    # ---------------------------------------------------------
    # 3. 繪製賠率圖 (Odds Chart)
    # ---------------------------------------------------------
    fig_odds = go.Figure()
    for horse in sorted_horses:
        is_top_6 = horse in top_6_horses
        fig_odds.add_trace(go.Scatter(
            x=df_odds.index, y=df_odds[horse],
            name=f"{horse} 號",
            mode='lines+markers',
            marker=dict(size=4),
            visible=True if is_top_6 else "legendonly",
            line=dict(width=3 if is_top_6 else 2, color=get_horse_color(horse)),
            hovertemplate=f"馬號 {horse}<br>賠率: %{{y:.1f}}<extra></extra>"
        ))

    fig_odds.update_layout(
        title="📉 獨贏賠率 (熱門在上)",
        template="plotly_dark",
        yaxis=dict(type='log',  tickformat=".1f", dtick=0.301, gridcolor='rgba(255,255,255,0.1)'), #autorange='reversed',
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        dragmode=False, hovermode="x unified",
        legend=dict(itemclick="toggle", itemdoubleclick="toggleothers", traceorder="normal"),
        height=600, margin=dict(t=80, b=50, l=60, r=20)
    )

    # ---------------------------------------------------------
    # 4. 繪製金額圖 (Investment Chart)
    # ---------------------------------------------------------
    # 合併 WIN 與 QIN 投注額 (假設馬號是相同的 Index)
    df_win_inv = pd.DataFrame(inv_dict.get("WIN", {}))
    df_qin_inv = pd.DataFrame(inv_dict.get("QIN", {}))
    # 這裡假設你是想加總同一隻馬在不同池的表現，或者是對比
    df_total_inv = df_win_inv.add(df_qin_inv, fill_value=0) if not df_win_inv.empty else df_qin_inv

    fig_inv = go.Figure()
    # 保持與賠率圖「完全相同」的馬匹順序添加 Trace，讓 Legend 對齊
    for horse in sorted_horses:
        if horse not in df_total_inv.columns: continue
        is_top_6 = horse in top_6_horses
        
        fig_inv.add_trace(go.Scatter(
            x=df_total_inv.index, y=df_total_inv[horse],
            name=f"{horse} 號",
            mode='lines+markers',
            marker=dict(size=4),
            visible=True if is_top_6 else "legendonly",
            line=dict(width=3 if is_top_6 else 1.5, color=get_horse_color(horse)),
            hovertemplate=f"馬號 {horse}<br>金額: %{{y:,.0f}}<extra></extra>"
        ))

    fig_inv.update_layout(
        title="💰 投注量走勢 (對齊賠率排序)",
        template="plotly_dark",
        yaxis=dict(side='right', tickformat=",.0f", gridcolor='rgba(255,255,255,0.1)'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        dragmode=False, hovermode="x unified",
        legend=dict(itemclick="toggle", itemdoubleclick="toggleothers", traceorder="normal"),
        height=600, margin=dict(t=80, b=50, l=20, r=60)
    )

    # ---------------------------------------------------------
    # 5. Streamlit Layout 併排顯示
    # ---------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_odds, width='content', config={'displayModeBar': False})
    #with c2:
        #st.plotly_chart(fig_inv, width='stretch', config={'displayModeBar': False})

def render_qin_overall_heat_table(
    qin_df: pd.DataFrame,               # st.session_state.overall_investment_dict['QIN']
    win_odds_df: pd.DataFrame,          # st.session_state.odds_dict['WIN']
    max_minutes: int = 10               # 展示 10 格 (10 分鐘)
) -> None:
    """
    將累積 QIN 數據轉為「每 1 分鐘資金增量 (Delta)」，並透過 Plotly Frames + Sliders 
    提供可拖動的時間軸，實現歷史時間點的資金熱力圖回溯。
    """
    if qin_df is None or qin_df.empty:
        st.info("尚無 QIN 投注額歷史數據。")
        return

    st.markdown("---")
    st.subheader("🔥 QIN 連贏每分鐘資金變化 (右軸與色帶分離版)")
        # --- 1. 時間處理與合併顯示 ---
    HK_TZ = timezone(timedelta(hours=8))
    now = datetime.now(HK_TZ)
    
    # 獲取開跑倒數
    post_time_raw = st.session_state.post_time_dict[race_no]
    if post_time_raw:
        post_time = post_time_raw.replace(tzinfo=HK_TZ) if post_time_raw.tzinfo is None else post_time_raw
        seconds_left = (post_time - now).total_seconds()
        time_str = "🏁 已開跑" if seconds_left <= 0 else f"⏳ 離開跑 {int(seconds_left // 60)} 分"
    else:
        time_str = "未載入"
    
    last_upd = st.session_state.last_update.strftime('%H:%M:%S') if st.session_state.get('last_update') else "N/A"
    st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")
    # 1. 確保 Index 為 DatetimeIndex
    qin_df_copy = qin_df.copy()
    if not isinstance(qin_df_copy.index, pd.DatetimeIndex):
        qin_df_copy.index = pd.to_datetime(qin_df_copy.index)

    # 2. 1分鐘採樣 + 計算增量 (Delta)
    qin_1min_cum_df = qin_df_copy.resample('1min').last().ffill()
    qin_1min_delta_df = qin_1min_cum_df.diff()

    if len(qin_1min_delta_df) > 0:
        qin_1min_delta_df.iloc[0] = qin_1min_delta_df.iloc[0].fillna(qin_1min_cum_df.iloc[0])
    qin_1min_delta_df = qin_1min_delta_df.fillna(0)

    all_ts = qin_1min_delta_df.index
    if len(all_ts) == 0:
        st.info("數據不足 1 分鐘。")
        return

    # 3. 獲取馬號與排序 (依最新獨贏賠率)
    horse_cols = qin_1min_delta_df.columns.tolist()
    if win_odds_df is not None and not win_odds_df.empty:
        latest_win_series = win_odds_df.iloc[-1]
        sorted_horse_cols = sorted(
            horse_cols,
            key=lambda h: pd.to_numeric(
                latest_win_series.get(int(h) if str(h).isdigit() and int(h) in latest_win_series else h, 999), 
                errors='coerce'
            )
        )
    else:
        sorted_horse_cols = sorted(horse_cols, key=lambda h: int(h) if str(h).isdigit() else str(h))

    num_horses = len(sorted_horse_cols)

    # 4. Y 軸富文本標籤 (馬號 + 最新獨贏賠率 + 最新累積總投注額)
    y_axis_rich_labels = []
    latest_win_series = win_odds_df.iloc[-1] if win_odds_df is not None and not win_odds_df.empty else None
    latest_cum_series = qin_1min_cum_df.iloc[-1] if not qin_1min_cum_df.empty else None

    for h in sorted_horse_cols[::-1]:
        horse_int = int(h) if str(h).isdigit() else h
        col_key = horse_int if (latest_win_series is not None and horse_int in latest_win_series) else str(h)
        
        odds_str = f"{pd.to_numeric(latest_win_series[col_key], errors='coerce'):.1f}" if (latest_win_series is not None and col_key in latest_win_series) else "-"
        inv_str = f"{pd.to_numeric(latest_cum_series[h], errors='coerce'):.0f}K" if (latest_cum_series is not None and h in latest_cum_series) else "-"
            
        rich_label = (
            f"<b>{horse_int:02d} 號</b> <span>{odds_str}</span><br>"
            f"<span font-size:12px'>總投: {inv_str}</span>"
        )
        y_axis_rich_labels.append(rich_label)

    # 高對比度 5 色階梯色系
    z_min, z_max = 0.0, 500.0
    custom_colorscale = [
        [0.0, 'rgba(40, 40, 40, 0.4)'],      # < 100K: 深灰底色
        [0.1999, 'rgba(40, 40, 40, 0.4)'], 
        [0.20, '#00D2FF'],                   # >= 100K: 冰藍色
        [0.3999, '#00D2FF'],                
        [0.40, '#00E676'],                   # >= 200K: 鮮綠色
        [0.5999, '#00E676'],                
        [0.60, '#FFEA00'],                   # >= 300K: 檸檬黃
        [0.7999, '#FFEA00'],                
        [0.80, '#FF1744'],                   # >= 400K: 鮮紅色
        [0.9999, '#FF1744'],                
        [1.00, '#D500F9']                    # >= 500K+: 電光紫色
    ]

    # 5. 構建時間軸動畫幀 (Frames)
    frames = []
    start_idx = min(max_minutes - 1, len(all_ts) - 1)

    for i in range(start_idx, len(all_ts)):
        frame_sub_df = qin_1min_delta_df.iloc[max(0, i - max_minutes + 1) : i + 1]
        matrix_df = frame_sub_df[sorted_horse_cols].T.iloc[::-1]

        x_labels = [
            t.strftime('%H:%M') if isinstance(t, (datetime, pd.Timestamp)) else str(t)
            for t in matrix_df.columns
        ]

        text_matrix = np.where(
            matrix_df.values >= 1.0, 
            np.vectorize(lambda v: f"+{v:.0f}K")(matrix_df.values), 
            ""
        )

        ts_label = all_ts[i].strftime("%H:%M")

        frames.append(go.Frame(
            data=[go.Heatmap(
                z=matrix_df.values,
                x=x_labels,
                y=y_axis_rich_labels,
                text=text_matrix,
                texttemplate="%{text}",
                textfont={"size": 15, "family": "Arial Black, sans-serif"},
                hovertemplate="時間: %{x}<br>馬號: %{y}<br>單分鐘新增: %{z:.1f}K<extra></extra>"
            )],
            name=ts_label
        ))

    if not frames:
        st.info("數據不足以繪製時間軸。")
        return

    # 6. 主熱力圖與預設顯示
    initial_frame = frames[-1]

    heatmap_trace = go.Heatmap(
        z=initial_frame.data[0].z,
        x=initial_frame.data[0].x,
        y=initial_frame.data[0].y,
        ygap=3,
        xgap=2,
        zmin=z_min,
        zmax=z_max,
        colorscale=custom_colorscale,
        showscale=True,
        colorbar=dict(
            title="單分鐘資金增量",
            tickvals=[0, 100, 200, 300, 400, 500],
            ticktext=['<100K', '100K', '200K', '300K', '400K', '500K+'],
            x=1.18,      # 🎯 修改處：將 Colorbar 向右移動至 x=1.18，避開右側 Y 軸文字
            xpad=10
        ),
        text=initial_frame.data[0].text,
        texttemplate="%{text}",
        textfont={"size": 15, "family": "Arial Black, sans-serif"},
        hovertemplate="時間: %{x}<br>馬號: %{y}<br>單分鐘新增: %{z:.1f}K<extra></extra>"
    )

    # 觸發右側 Y 軸顯示的 Dummy Trace
    dummy_y2_trace = go.Scatter(
        x=[initial_frame.data[0].x[0]] * num_horses,
        y=y_axis_rich_labels,
        yaxis='y2',
        mode='markers',
        marker=dict(opacity=0, size=0),
        showlegend=False,
        hoverinfo='skip'
    )

    fig_heat = go.Figure(
        data=[heatmap_trace, dummy_y2_trace],
        layout=go.Layout(
            height=max(480, 180 + (num_horses * 42)),
            # 🎯 修改處：將右邊距（r）從 130 加大至 220，確保 Colorbar 移動後不會被切掉
            margin=dict(t=30, b=100, l=130, r=220),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            dragmode=False,
            
            # 左側 Y 軸
            yaxis=dict(showgrid=False, title="馬號 / 賠率 / 總投注額", fixedrange=True, tickfont=dict(size=13)),
            
            # 右側 Y 軸
            yaxis2=dict(
                title="",               # 清空右標題，避免文字重複干擾
                overlaying='y',
                side='right',
                matches='y',
                showgrid=False,
                fixedrange=True,
                tickfont=dict(size=13)
            ),
            
            xaxis=dict(showticklabels=True, showgrid=False, zeroline=False, fixedrange=True, tickangle=0),
            
            # 時間軸滑塊配置
            sliders=[{
                "active": len(frames) - 1,
                "currentvalue": {
                    "prefix": "🕒 回溯截至時間: ",
                    "font": {"size": 14, "color": "#FFD700"},
                    "offset": 10
                },
                "pad": {"t": 40, "b": 10},
                "steps": [
                    {
                        "args": [[f.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                        "label": f.name,
                        "method": "animate",
                    } for f in frames
                ]
            }]
        ),
        frames=frames
    )

    latest_ts = all_ts[-1].strftime("%H%M%S")
    st.plotly_chart(fig_heat, width="stretch",key=f"qin_table_{race_no}_{time_now.strftime('%H%M%S')}_{latest_ts}")

def print_henery_model_tri(gamma=1.18):
    """
    單T (TRI / Trio) Henery Model
    - 以獨贏機率推算理論 Trio 機率（6 個名次順序加總）
    - 找出過熱組合 (Value < 0.9)
    - 不產生 Heatmap
    """

    # =========================================================
    # 1. 時間處理
    # =========================================================
    HK_TZ = timezone(timedelta(hours=8))
    now = datetime.now(HK_TZ)

    post_time_raw = st.session_state.post_time_dict.get(race_no)

    if post_time_raw:
        post_time = (
            post_time_raw.replace(tzinfo=HK_TZ)
            if post_time_raw.tzinfo is None
            else post_time_raw
        )
        seconds_left = (post_time - now).total_seconds()
        time_str = (
            "🏁 已開跑"
            if seconds_left <= 0
            else f"⏳ 離開跑 {int(seconds_left // 60)} 分"
        )
    else:
        time_str = "未載入"

    last_upd = (
        st.session_state.last_update.strftime('%H:%M:%S')
        if st.session_state.get('last_update')
        else "N/A"
    )

    st.markdown(f"#### {time_str} ｜ 📟 數據最後同步: `{last_upd}`")

    # =========================================================
    # 2. 數據檢查
    # =========================================================
    if 'odds_dict' not in st.session_state:
        st.warning("尚無賠率資料")
        return pd.DataFrame()

    win_df = st.session_state.odds_dict.get('WIN')
    tri_df = st.session_state.odds_dict.get('TRI')

    if (
        win_df is None or tri_df is None
        or win_df.empty or tri_df.empty
    ):
        st.warning("需要 WIN 與 TRI 賠率資料才能計算單T Henery Model。請確認已啟動監控並包含 TRI。")
        return pd.DataFrame()

    # =========================================================
    # 3. 處理 WIN 獨贏賠率 → 正規化機率
    # =========================================================
    latest_win = win_df.iloc[-1]

    win_probs = {}
    win_odds_map = {}
    inv_sum = 0.0

    for col, odds in latest_win.items():
        try:
            h_num = int(float(str(col).strip()))
            val = pd.to_numeric(odds, errors='coerce')

            if pd.notna(val) and val > 0 and np.isfinite(val):
                win_probs[h_num] = 1.0 / val
                win_odds_map[h_num] = float(val)
                inv_sum += 1.0 / val
        except (ValueError, TypeError):
            continue

    if inv_sum == 0:
        return pd.DataFrame()

    for h in win_probs:
        win_probs[h] /= inv_sum

    horses = sorted(win_probs.keys())

    # =========================================================
    # 4. 處理 TRI 單T 賠率（不排序，combString 已升序）
    # =========================================================
    latest_tri = tri_df.iloc[-1]
    actual_tri = {}

    for comb_col, odds in latest_tri.items():
        val = pd.to_numeric(odds, errors='coerce')

        if pd.notna(val) and val > 0 and np.isfinite(val):
            nums = re.findall(r'\d+', str(comb_col))

            if len(nums) == 3:
                n1, n2, n3 = sorted([int(nums[0]), int(nums[1]), int(nums[2])])
                key = (n1, n2, n3)
                actual_tri[key] = float(val)

    if not actual_tri:
        st.warning("找不到有效的 TRI 組合賠率。")
        return pd.DataFrame()

    # =========================================================
    # 5. Henery Model 計算（Trio = 6 個有序機率加總）
    # =========================================================
    results = []

    def ordered_prob(a, b, c, gamma):
        """計算 a > b > c 的有序機率"""
        p_a = win_probs[a]
        remaining_after_a = [h for h in horses if h != a]
        denom_b = sum(win_probs[h] ** gamma for h in remaining_after_a)
        if denom_b <= 0:
            return 0.0
        p_b_given_a = (win_probs[b] ** gamma) / denom_b

        remaining_after_ab = [h for h in remaining_after_a if h != b]
        denom_c = sum(win_probs[h] ** gamma for h in remaining_after_ab)
        if denom_c <= 0:
            return 0.0
        p_c_given_ab = (win_probs[c] ** gamma) / denom_c

        return p_a * p_b_given_a * p_c_given_ab

    for h1, h2, h3 in itertools.combinations(horses, 3):
        # 6 個可能名次順序
        p_tri = 0.0
        for perm in itertools.permutations([h1, h2, h3]):
            p_tri += ordered_prob(perm[0], perm[1], perm[2], gamma)

        if p_tri <= 0:
            continue

        theo_odds = 1.0 / p_tri
        key = tuple(sorted([h1, h2, h3]))
        actual_odds = actual_tri.get(key)

        if actual_odds is not None:
            val_score = actual_odds / theo_odds
            results.append({
                "組合": f"{h1}-{h2}-{h3}",
                "實時TRI": actual_odds,
                "理論TRI": round(theo_odds, 1),
                "Value": round(val_score, 2)
            })

    # =========================================================
    # 6. 取得排名資料（若有）
    # =========================================================
    plus_df_clean = pd.DataFrame(
        columns=['組合', '排名', '最初排名', '上一次排名']
    )

    investment_df = st.session_state.get('investment_dict', {}).get('TRI')

    if (
        not tri_df.empty
        and investment_df is not None
        and not investment_df.empty
    ):
        try:
            tables = top(
                st.session_state.odds_dict["TRI"],
                investment_df,
                "TRI"
            )
            plus_df = tables.get("plus_df")

            if (
                isinstance(plus_df, pd.DataFrame)
                and not plus_df.empty
                and '組合' in plus_df.columns
            ):
                for col in ['排名', '最初排名', '上一次排名']:
                    if col not in plus_df.columns:
                        plus_df[col] = ''

                plus_df_clean = plus_df[
                    ['組合', '排名', '最初排名', '上一次排名']
                ].copy()

                def normalize_tri_comb(comb_str):
                    nums = re.findall(r'\d+', str(comb_str))
                    if len(nums) == 3:
                        n1, n2, n3 = sorted([int(nums[0]), int(nums[1]), int(nums[2])])
                        return f"{n1}-{n2}-{n3}"
                    return comb_str

                plus_df_clean['組合'] = plus_df_clean['組合'].apply(normalize_tri_comb)

        except Exception as e:
            st.warning(f"單T 排名資料暫時無法載入：{e}")

    # =========================================================
    # 7. 建立完整 DataFrame
    # =========================================================
    full_df = pd.DataFrame(
        results,
        columns=['組合', '實時TRI', '理論TRI', 'Value']
    )

    if not full_df.empty:
        full_df = pd.merge(
            full_df,
            plus_df_clean,
            on='組合',
            how='left'
        )

        for col in ['排名', '最初排名', '上一次排名']:
            if col not in full_df.columns:
                full_df[col] = ''

        full_df = full_df[
            [
                '組合', '排名', '最初排名', '上一次排名',
                '實時TRI', '理論TRI', 'Value'
            ]
        ]

        # 只保留合理賠率的組合（避免極端高賠率噪音）
        full_df = full_df[
            pd.to_numeric(full_df['實時TRI'], errors='coerce') < 500
        ]
    else:
        full_df = pd.DataFrame(
            columns=[
                '組合', '排名', '最初排名', '上一次排名',
                '實時TRI', '理論TRI', 'Value'
            ]
        )

    # =========================================================
    # 8. 全場過熱組合
    # =========================================================
    st.error("🔥 **單T 過熱組合 (Value < 0.9)**")

    ov_df = full_df[
        pd.to_numeric(full_df['Value'], errors='coerce') < 0.9
    ].copy()

    def get_table_html(df, cmap_name):
        return (
            df.style
            .background_gradient(
                subset=['Value'],
                cmap=cmap_name
            )
            .format({
                "實時TRI": "{:.1f}",
                "理論TRI": "{:.1f}",
                "Value": "{:.2f}"
            })
            .hide(axis='index')
            .map(
                highlight_change,
                subset=['最初排名', '上一次排名']
            )
            .set_table_attributes(
                'style="width:100%; border-collapse:collapse; white-space:nowrap;"'
            )
            .to_html()
        )

    if not ov_df.empty:
        overheated_df = ov_df.copy()
        overheated_df['_排名排序'] = pd.to_numeric(
            overheated_df['排名'], errors='coerce'
        )
        overheated_df = (
            overheated_df
            .sort_values(
                ['_排名排序', '實時TRI'],
                ascending=[True, True],
                na_position='last'
            )
            .head(30)
            .drop(columns='_排名排序')
        )

        st.markdown(
            get_table_html(overheated_df, 'Reds_r'),
            unsafe_allow_html=True
        )
        st.caption("Value = 實時賠率 / 理論賠率。Value < 0.9 代表市場賠率明顯低於 Henery 模型推算（過熱）。")
    else:
        st.info("目前無單T 過熱組合 (Value < 0.9)")

    # 額外顯示 Value 最低的前幾名（即使 >0.9 也可參考）
    if not full_df.empty:
        st.markdown("---")
        st.subheader("📉 Value 最低的單T 組合（參考）")
        lowest_df = (
            full_df
            .sort_values('Value', ascending=True)
            .head(15)
        )
        st.markdown(
            get_table_html(lowest_df, 'YlOrRd_r'),
            unsafe_allow_html=True
        )

    return full_df
# ==================== 4. 主介面邏輯 ====================

# --- 輸入區 ---
with st.sidebar:
    st.header("設定")
    Date = st.date_input('日期:', value=datetime.now(timezone(timedelta(hours=8))).date())
    place = st.selectbox('場地:', ['ST', 'HV', 'S1', 'S2', 'S3' , 'S4', 'S5'])
    race_no = st.selectbox('場次:', np.arange(1, 12))
    
    st.markdown("---")
    st.subheader("監控選項")
    
    # 監控開關
    monitoring_on = st.toggle("啟動即時監控", value=False)
    keep_keys = ["show_bubble", "show_bar", "show_move_bar", "show_top", "show_henery","bar_key", 
                 "bubble_key","save_db","show_qin_overall_heat_table","show_money_table","show_moneyflow_alerts","show_prediction_table","show_tri","show_tce","show_henery_tri"]
    if st.button("重置所有數據"):
        for key in list(st.session_state.keys()):
            if key not in keep_keys:
                del st.session_state[key]
        st.rerun()
        
    show_bubble = st.toggle("📍 顯示氣泡圖", key="show_bubble", value=False)
    show_bar = st.toggle("📊 顯示長條圖", key="show_bar", value=False)
    show_move_bar = st.toggle("📊 顯示移動長條圖", key="show_move_bar", value=True)
    show_money_table = st.toggle("💰顯示資金表格", key="show_money_table", value=True)
    show_moneyflow_alerts = st.toggle("🚨顯示資金異常表格", key="show_moneyflow_alerts", value=True)
    show_prediction_table = st.toggle("🎯顯示綜合評分表格", key="show_prediction_table", value=False)
    show_top = st.toggle("🏆 顯示連贏賠率排名", key="show_top", value=True)
    show_henery = st.toggle("🚀 顯示Henery Model 預測", key="show_henery", value=True)
    save_db = st.toggle("📜儲存database", key="save_db", value=False)
    show_qin_overall_heat_table = st.toggle("🎯儲存連贏圖", key="show_qin_overall_heat_table", value=False)
    show_tri = st.toggle("🎯 顯示單T (TRI) 排名", key="show_tri", value=False)
    show_tce = st.toggle("🎯 顯示三重彩 (TCE) 排名", key="show_tce", value=False)
    show_henery_tri = st.toggle("🚀 顯示單T Henery Model", key="show_henery_tri", value=False)
# --- 賽事資料加載 ---
@st.cache_data(ttl=3600)
def fetch_race_card(date_str, venue):
    # 這是一個簡化的 RaceCard 抓取，只抓基本資料以顯示
    # 完整邏輯較長，這裡保留核心概念：抓取馬名與基本資料
    url = 'https://info.cld.hkjc.com/graphql/base/'
    #headers = {'Content-Type': 'application/json'}
    headers = {
    "accept": "*/*",
    "accept-language": "en,zh-TW;q=0.9,zh;q=0.8",
    "content-type": "application/json",
    "origin": "https://bet.hkjc.com",
    "referer": "https://bet.hkjc.com/",
    "sec-ch-ua": '"Google Chrome";v="149", "Chromium";v="149", "Not)A;Brand";v="24"',
    "sec-ch-ua-mobile": "?1",
    "sec-ch-ua-platform": '"Android"',
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-site",
    "user-agent": (
        "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/149.0.0.0 Mobile Safari/537.36"
    ),
    }

    # ⚠️ 這個字串不能改任何一個字元（包含換行）
    CARD_QUERY = "query racing($date: String, $venueCode: String) {\n  raceMeetings(date: $date, venueCode: $venueCode) {\n    status\n    currentNumberOfRace\n    totalInvestment\n    races {\n      no\n      status\n      runners {\n        id\n        no\n        standbyNo\n        status\n        name_ch\n        name_en\n        horse {\n          id\n          code\n        }\n        color\n        barrierDrawNumber\n        handicapWeight\n        currentWeight\n        currentRating\n        internationalRating\n        gearInfo\n        racingColorFileName\n        allowance\n        trainerPreference\n        last6run\n        saddleClothNo\n        trumpCard\n        priority\n        finalPosition\n        deadHeat\n        winOdds\n        jockey {\n          code\n          name_en\n          name_ch\n        }\n        trainer {\n          code\n          name_en\n          name_ch\n        }\n      }\n    }\n  }\n}"
    payload = {
        "operationName": "racing",          # 必須是 racing
        "variables": {
            "date": date_str,               # e.g. "2026-10-22"
            "venueCode": venue              # "ST" 或 "HV"
        },
        "query": CARD_QUERY
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        if response.status_code == 200:
            data = response.json()
            races = data.get('data', {}).get('raceMeetings', [])
            race_info = {}
            for meeting in races:
                for race in meeting.get('races', []):
                    r_no = race['no']
                    runners = race.get('runners', [])
                    #st.write(runners)
                    # 關鍵修改：過濾後備馬匹 (standbyNo 為空字串或 None)
                    filtered_runners = [r for r in runners if not r.get('standbyNo')]

                    data_list = []
                    for r in filtered_runners:
                        
                        # --- 關鍵修正：將字串評分轉換為整數 ---
                        try:
                            # 讀取字串並轉換為整數 (int("059") -> 59)
                            rating_val = int(r.get('currentRating', '0'))
                        except (ValueError, TypeError):
                            rating_val = 0
                            
                        # 排位和負磅也同樣進行穩健的數字轉換
                        try:
                            draw_val = int(r.get('barrierDrawNumber', '0'))
                        except (ValueError, TypeError):
                            draw_val = 0

                        try:
                            weight_val = int(r.get('handicapWeight', '0'))
                        except (ValueError, TypeError):
                            weight_val = 0
                        data_list.append({
                            "馬號": r['no'],
                            "馬名": r['name_ch'],
                            "騎師": r['jockey']['name_ch'] if r['jockey'] else '',
                            "練馬師": r['trainer']['name_ch'] if r['trainer'] else '',
                            "近績": r.get('last6run', ''),
                            
                            # 使用轉換後的數值
                            "評分": rating_val,
                            "排位": draw_val,
                            "負磅": weight_val
                        })

                    df = pd.DataFrame(data_list)
                    if not df.empty:
                        # 將馬號轉換為數字並排序，確保順序正確
                        df['馬號_int'] = pd.to_numeric(df['馬號'], errors='coerce')
                        df = df.sort_values("馬號_int").drop(columns=['馬號_int']).set_index("馬號")
                    df_age = fetch_horse_age_only(date_str, venue, r_no)
                    if df_age is not None and not df_age.empty:
                        # 使用馬號索引進行左連接 (Left Join)
                        # df_age 的索引需要是馬號，對應 df 的索引
                        df = df.join(df_age[['馬齡']], how='left')
                    else:
                        # 如果抓不到馬齡，補上空值欄位避免後續計算報錯
                        df['馬齡'] = ""
                    # Post Time
                    pt_str = race.get("postTime")
                    pt = datetime.fromisoformat(pt_str) if pt_str else None
                    
                    race_info[r_no] = {"df": df, "post_time": pt}
            return race_info
    except Exception as e:
        st.error(e)
    return {}

def fetch_race_card_oversea(date_val, place_val,race_no):
        date_str = str(date_val).replace('-', '')
        headers = {
            'accept': '*/*',
            'accept-language': 'en-us,en;q=0.9',
            'content-type': 'application/json',
            'origin': 'https://racing.hkjc.com',
            'priority': 'u=1, i',
            'referer': 'https://racing.hkjc.com/',
            'sec-ch-ua': '"Not(A:Brand";v="8", "Chromium";v="144", "Google Chrome";v="144"',
            'sec-ch-ua-mobile': '?0',
            'sec-ch-ua-platform': '"Windows"',
            'sec-fetch-dest': 'empty',
            'sec-fetch-mode': 'cors',
            'sec-fetch-site': 'same-site',
            'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36',
        }
        
        json_data = {
            'variables': {
                'date': str(date_val),
                'venueCode': str(place_val),
                'type': 'LIEF_TIME',
                'meetingDate': date_str,
                'raceNumber': str(race_no),
                'venCode': str(place_val),
            },
            'query': '\nquery RaceCardProfile($date: String, $venueCode: String, $type: STStatType, $ids: [String!], $raceNumber: String, $meetingDate: String) {\n  raceMeetingProfile(date: $date, venueCode: $venueCode) {\n    totalNumberOfRace\n    status\n    pmPools {\n      leg {\n        races\n      }\n      status\n      oddsType\n    }\n    races {\n      id\n      no\n      status\n      postTime\n      raceName_en\n      raceName_ch\n      raceResults {\n        status\n      }\n      countryCodeNm {\n        code\n        english\n        chinese\n      }\n      distance\n      raceCourse {\n        code\n        description_en\n        description_ch\n      }\n      raceTrack {\n        code\n        description_en\n        description_ch\n      }\n      raceType_en\n      raceType_ch\n      raceClass_en\n      raceClass_ch\n      country_en\n      country_ch\n      winningMargin {\n        seqNo\n        lbw\n      }\n      go_en\n      go_ch\n      remarks {\n        name_en\n        name_ch\n        seqNo\n      }\n      runners {\n        horse {\n          name_en\n          name_ch\n          id\n        }\n        status\n        color\n        no\n        handicapWeight\n        jockey {\n          code\n          name_en\n          name_ch\n        }\n        trainer {\n          code\n          name_en\n          name_ch\n        }\n        id\n        last6run\n        internationalRating\n        currentRating \n        sire\n        sexNm {\n          chinese\n          english\n          code\n        }\n        age\n        barrierDrawNumber\n        gearInfo\n        stat(type: $type) {\n          statType\n          numStarts\n          numFirst\n          numSecond\n          numThird\n        }\n        damNm {\n          code\n          chinese\n          english\n        }\n        sireOfDamNm {\n          code\n          chinese\n          english\n        }\n        ownerNm {\n          code\n          chinese\n          english\n        }\n        colorNm {\n          code\n          chinese\n          english\n        }\n      }\n    }\n    date\n    venueCode\n  }\n\n  simulcastHorse(ids: $ids, raceNumber: $raceNumber, meetingDate: $meetingDate, venCode: $venueCode) {\n    id\n    brandNumber\n    earings\n    performanceStats {\n      type\n      firstPlace\n      secondPlace\n      thirdPlace\n      totalRun\n      ssn\n    } \n  }\n}\n',
        }
        
        
        try:
            response = requests.post('https://info.cld.hkjc.com/graphql/base/', headers=headers, json=json_data)

            if response.status_code == 200:
                res_json = response.json()
            # 1. 深入資料層級
            # 這裡假設 variables 傳入的是特定場次，races 通常會是一個列表
                data = res_json.get('data', {})
                profile_list = data.get('raceMeetingProfile', [])
                race_info = {}
                # 注意：races 是 [ ] 列表，所以這裡不能接著 .get('runners')
                for profile in profile_list:
                    # 現在的 profile 是字典了，可以使用 .get()
                    races_list = profile.get('races', [])
                    for race in races_list:
                        runners = race.get('runners', [])
                        r_no = race['no']
                        data_list = []
                        for r in runners:
                            # 模仿你的邏輯：抓取 編號、馬名、馬齡
                            h = r.get('horse', {})
                            rating_val = int(r.get('currentRating')) if r.get('currentRating') else 0
                            draw_val = int(r.get('barrierDrawNumber')) if r.get('barrierDrawNumber') else 0
                            weight_val = int(r.get('handicapWeight')) if r.get('handicapWeight') else 0
                            data_list.append({
                                "馬號": str(r.get('no', '')),
                                "馬名": h.get('name_ch', ''),
                                "馬齡": str(r.get('age', '')),
                                "騎師": r['jockey']['name_ch'] if r.get('jockey') else '',
                                "練馬師": r['trainer']['name_ch'] if r.get('trainer') else '',
                                "近績": r.get('last6run', ''),
                                "評分": rating_val,
                                "排位": draw_val,
                                "負磅": weight_val
                            })
                        df = pd.DataFrame(data_list)
                        if not df.empty:
                            # 將馬號轉換為數字並排序，確保順序正確
                            df['馬號_int'] = pd.to_numeric(df['馬號'], errors='coerce')
                            df = df.sort_values("馬號_int").drop(columns=['馬號_int']).set_index("馬號")
                        # Post Time
                        pt_str = race.get("postTime")
                        pt = datetime.fromisoformat(pt_str) if pt_str else None

                        race_info[r_no] = {"df": df, "post_time": pt}
                    # 返回 DataFrame 並設定編號為索引
                return race_info
        except Exception as e:
            st.error(f"解析發生錯誤: {e}")

def parse_form_score(last6run_str):
    """
    將 '1/2/4/11/2' 這樣的字串轉換為實力分數 (0-100)
    名次越小分數越高。
    """
    if not last6run_str or last6run_str == '-': return 50
    
    ranks = []
    # 處理如 "1/2/3" 或 "1 2 3" 的格式
    parts = re.split(r'[/ ]', str(last6run_str))
    for p in parts:
        p = p.strip()
        if p.isdigit(): ranks.append(int(p))
        elif p == '10': ranks.append(10)
        elif p in ['UR', 'FE', 'DISQ']: ranks.append(14) # 意外視為最後

    if not ranks: return 50
    
    # 只取最近 4 場，權重：0.4, 0.3, 0.2, 0.1
    ranks = ranks[:4]
    weights = [0.4, 0.3, 0.2, 0.1][:len(ranks)]
    # 歸一化權重
    weights = [w / sum(weights) for w in weights]
    
    weighted_rank = sum(r * w for r, w in zip(ranks, weights))
    
    # 趨勢獎勵：如果最近一場比前一場好
    bonus = 0
    if len(ranks) >= 2:
        if ranks[0] < ranks[1]: bonus += 5
        if ranks[0] <= 3: bonus += 5 # 進入前三名獎勵
        
    score = 100 - (weighted_rank - 1) * 7.5 + bonus
    return max(0, min(100, score))

def calculate_jockey_score(jockey_name, ranking_df):
    """
    計算騎師評分
    """
    # 錯誤代碼 51: DataFrame 為空或未定義
    if ranking_df is None or not isinstance(ranking_df, pd.DataFrame) or ranking_df.empty:
        return 54.0

    # 處理輸入名稱
    target_name = str(jockey_name).strip()
    
    # 使用 str.contains 進行模糊搜尋，na=False 防止 NaN 導致崩潰
    # 加入 regex=False 提高效能並防止名稱中含特殊字元
    jockey_row = ranking_df[ranking_df['騎師'].str.contains(target_name, na=False, regex=False)]
    
    # 錯誤代碼 52: 找不到該騎師
    if jockey_row.empty:
        return 52.0

    # 修正：使用對應的欄位名稱 '勝' 與 '出賽'
    wins = jockey_row['勝'].iloc[0]
    runs = jockey_row['出賽'].iloc[0]
    
    # 錯誤代碼 53: 出賽數為 0
    if runs == 0:
        return 53.0
    
    # 計算該騎師勝率
    win_rate = wins / runs
    
    # 取得全港最高勝率作為基準 (篩選出賽超過 10 次的騎師，避免 1 戰 1 勝這種極端值)
    bench_df = ranking_df[ranking_df['出賽'] > 10].copy()
    
    if not bench_df.empty:
        # 計算基準勝率
        bench_df['wr'] = bench_df['勝'] / bench_df['出賽']
        max_rate = bench_df['wr'].max()
    else:
        max_rate = 0.20 # 預設基準
    
    # 確保 max_rate 不為 0
    max_rate = max(max_rate, 0.01)
    
    # 計算分數 (0-100)，並限制最小分數為 15 分
    score = (win_rate / max_rate) * 100
    return round(min(max(score, 15), 100), 1)


def calculate_trainer_score(trainer_name, trainer_df):
    """
    計算練馬師評分
    """
    # 51: 數據表為空
    if trainer_df is None or trainer_df.empty:
        return 54.0

    target_name = str(trainer_name).strip()
    # 模糊匹配
    row = trainer_df[trainer_df['練馬師'].str.contains(target_name, na=False, regex=False)]
    
    # 52: 找不到該人
    if row.empty:
        return 52.0

    wins = row['勝'].iloc[0]
    runs = row['出賽'].iloc[0]
    
    # 53: 出賽數為 0
    if runs == 0:
        return 53.0
    
    win_rate = wins / runs
    
    # 基準勝率 (排除出賽太少的練馬師)
    bench_df = trainer_df[trainer_df['出賽'] > 10].copy()
    if not bench_df.empty:
        bench_df['wr'] = bench_df['勝'] / bench_df['出賽']
        max_rate = bench_df['wr'].max()
    else:
        max_rate = 0.15 # 練馬師勝率通常比頂尖騎師低一點，給個合理的預設
    
    max_rate = max(max_rate, 0.01)
    
    score = (win_rate / max_rate) * 100
    return round(min(max(score, 15), 100), 1)
def calculate_smart_score(race_no):
    """
    計算單場賽事的綜合評分，並將所有中間結果整合到單一 df。
    """
    
    # ----------------------------------------------------
    # I. 數據準備與初始 df 建立
    # ----------------------------------------------------
    
    # 1. 獲取最新賠率 (Odds)
    if 'WIN' not in st.session_state.odds_dict or st.session_state.odds_dict['WIN'].empty:
        return pd.DataFrame()
        
    latest_odds = st.session_state.odds_dict['WIN'].tail(1).T
    latest_odds.columns = ['Odds']
    
    # 2. 獲取資金流向 (MoneyFlow)
    # 建立一個基礎的 DataFrame，索引與 latest_odds 一致，初始值為 0
    total_money_flow = pd.DataFrame(0, index=latest_odds.index, columns=['MoneyFlow'])
    total_overall_flow = pd.DataFrame(0, index=latest_odds.index, columns=['OverallMoneyFlow'])
    for method in methodlist:
        # 檢查該種類是否存在於 session_state 且不為空
        if method in st.session_state.diff_dict and not st.session_state.diff_dict[method].empty:
            # 提取最近 10 筆數據並加總
            # .sum() 會根據欄位加總，確保索引對齊
            current_method_sum = st.session_state.diff_dict[method].tail(10).sum()
            all_time_sum = st.session_state.diff_dict[method].sum()
            # 將加總後的數據加到總表中 (使用 add 函數可以自動處理索引不匹配的情況)
            total_money_flow['MoneyFlow'] = total_money_flow['MoneyFlow'].add(current_method_sum, fill_value=0)
            total_overall_flow['OverallMoneyFlow'] = total_overall_flow['OverallMoneyFlow'].add(all_time_sum, fill_value=0)
    # 最後得到的 money_flow 就是四個種類加總後的結果
    money_flow = total_money_flow
        
    # 3. 建立基礎 df (包含動態數據)
    df = pd.concat([latest_odds, money_flow, total_overall_flow], axis=1)
    
    # 4. 獲取靜態數據
    if race_no not in st.session_state.race_dataframes:
        return pd.DataFrame()
        
    # 我們只需要 '馬號' 和計算分數所需的欄位
    static_df = st.session_state.race_dataframes[race_no].copy()
    
    # ----------------------------------------------------
    # II. 索引標準化 (確保合併成功)
    # ----------------------------------------------------
    
    # 確保 static_df 以 '馬號' 作為索引
    if static_df.index.name != '馬號':
        static_df = static_df.reset_index().set_index('馬號')
        
    # **關鍵步驟：強制將兩個 DataFrame 的索引類型統一為字串**
    try:
        df.index = df.index.astype(str)
        static_df.index = static_df.index.astype(str)
    except Exception as e:
        st.error(f"索引轉換錯誤: {e}")
        return pd.DataFrame()
        
    # ----------------------------------------------------
    # III. 靜態數據分數計算 (在 static_df 上計算)
    # ----------------------------------------------------
    
    # 檢查並補齊必要的欄位
    required_cols = ['近績', '評分', '排位'] # 只需要計算所需欄位
    for col in required_cols:
        if col not in static_df.columns:
            static_df[col] = 0
            
    # 1. 狀態分數 (Form Score) - 權重 40%
    static_df['FormScore'] = static_df['近績'].apply(parse_form_score)
    
    # 2. 騎師分數 (Jockey Score) - 權重 15% (取代部分 Synergy)
    j_df, j_err = fetch_hkjc_jockey_ranking()
    t_df, t_err = fetch_hkjc_trainer_ranking()
    static_df['JockeyScore'] = static_df['騎師'].apply(
        lambda x: calculate_jockey_score(str(x).strip(), j_df)
    )
    
    # 練馬師分數 (15%)
    static_df['TrainerScore'] = static_df['練馬師'].apply(
        lambda x: calculate_trainer_score(str(x).strip(), t_df)
    )
    
    # 3. 適應性分數 (Draw Score) - 權重 20%
    static_df['排位_int'] = pd.to_numeric(static_df['排位'], errors='coerce').fillna(99)
    static_df['DrawScore'] = 100 - (static_df['排位_int'] - 1) * (100 / 13) 
    
    # 4. 負擔分數 (Rating Score) - 權重 10%
    static_df['Rating_int'] = pd.to_numeric(static_df['評分'], errors='coerce').fillna(0)
    max_rating = static_df['Rating_int'].replace(0, np.nan).max() # 避免 max_rating 為 0
    
    if pd.isna(max_rating):
        static_df['RatingDiffScore'] = 50
    else:
        static_df['RatingDiffScore'] = (static_df['Rating_int'] / max_rating) * 100 
    
    # 最終靜態加權公式
    static_df['TotalFormScore'] = (static_df['FormScore'] * 0.4) + \
                                  (static_df['JockeyScore'] * 0.15) + \
                                  (static_df['TrainerScore'] * 0.15) + \
                                  (static_df['DrawScore'] * 0.2) + \
                                  (static_df['RatingDiffScore'] * 0.1)
    
    # ----------------------------------------------------
    # IV. 使用 join/merge 將靜態分數整合到 df (達成單一 df 目的)
    # ----------------------------------------------------
    
    # 只取出計算好的分數欄位
    static_scores = static_df[['馬名','馬齡','騎師','排位','練馬師','TotalFormScore', 'FormScore', 'JockeyScore','TrainerScore', 'DrawScore', 'RatingDiffScore']]
    
    # 使用 join 進行合併：左連接，以 df 的馬號為準。
    # 由於索引已統一為字串，join 將正確地按馬號匹配。
    df = df.join(static_scores, how='left')
    df['顯示名稱'] = df.index.astype(str) + ". " + df['馬名'].fillna("未知")
    # 如果有馬匹在靜態數據中找不到 (例如 TotalFormScore 為 NaN)，則填入預設值
    df['TotalFormScore'] = df['TotalFormScore'].fillna(50) 
    
    # ----------------------------------------------------
    # V. 在單一 df 上計算最終綜合得分 (TotalScore)
    # ----------------------------------------------------
    
    # A. 資金分數 (MoneyScore)
    min_flow = df['MoneyFlow'].min()
    max_flow = df['MoneyFlow'].max()
    
    # 避免 MoneyFlow 都是 0 時除以 0
    if max_flow != min_flow:
        df['MoneyScore'] = (df['MoneyFlow'] - min_flow) / (max_flow - min_flow) * 100
    else:
        df['MoneyScore'] = 50
        
    # B. 價值分數 (ValueScore: 隱含勝率/熱度)
    # 避免 Odds 為 0 或 NaN 時除以 0
    df['ValueScore'] = np.where(df['Odds'].replace(0, np.nan).isna(), 0, (1 / df['Odds']) * 100)
    
    # C. 最終加權公式 (實力 30% + 資金流向 50% + 賠率熱度 20%)
    df['TotalScore'] = (df['TotalFormScore'] * 0.3) + \
                       (df['MoneyScore'] * 0.5) + \
                       (df['ValueScore'] * 0.2)
    df.loc[np.isinf(df['Odds']), 'TotalScore'] = 0                        
    return df.sort_values('TotalScore', ascending=False)
    
def calculate_smart_score_static(race_no):
    """
    核心預測算法（靜態版）：專為比賽前一日，缺乏賠率和資金流數據時設計。
    權重：狀態 (40%) + 配搭 (30%) + 適應性 (20%) + 負擔 (10%)
    """
    if race_no not in st.session_state.race_dataframes:
        return pd.DataFrame()
    
    static_df = st.session_state.race_dataframes[race_no].copy()
    
    # 確保所有馬匹都有一個馬號索引
    if static_df.index.name != '馬號':
        static_df = static_df.reset_index().set_index('馬號')

    # 檢查關鍵欄位是否存在 (如果沒有，需要先在 fetch_race_card 中獲取)
    required_cols = ['近績', '評分', '排位', '騎師', '練馬師']
    for col in required_cols:
        if col not in static_df.columns:
            # 這是為了兼容，但建議您去 fetch_race_card 補齊這些欄位
            static_df[col] = 0 
            
    # 1. 狀態分數 (Form Score) - 權重 40%
    # 使用原有的 parse_form_score
    static_df['FormScore'] = static_df['近績'].apply(parse_form_score)
    
    # 2. 騎師分數 (Jockey Score) - 權重 15% (取代部分 Synergy)
    j_df, j_err = fetch_hkjc_jockey_ranking()
    t_df, t_err = fetch_hkjc_trainer_ranking()
    static_df['JockeyScore'] = static_df['騎師'].apply(
        lambda x: calculate_jockey_score(str(x).strip(), j_df)
    )
    
    # 練馬師分數 (15%)
    static_df['TrainerScore'] = static_df['練馬師'].apply(
        lambda x: calculate_trainer_score(str(x).strip(), t_df)
    )
    
    # 3. 適應性分數 (Adaptability Score) - 權重 20%
    # 排位（檔位）：在該場地/距離下，外檔或內檔表現如何？
    # 假設：通常內檔 (1-4) 較好，中檔 (5-8) 次之，外檔 (9+) 較差
    
    static_df['排位_int'] = pd.to_numeric(static_df['排位'], errors='coerce').fillna(99)
    static_df['DrawScore'] = 100 - (static_df['排位_int'] - 1) * (100 / 13) # 1號檔 100分，14號檔 0分
    
    # 4. 負擔分數 (Burden Score) - 權重 10%
    # 評分與負磅的關係：評分越高負磅越重，負擔越大
    # 簡化：評分最高的馬匹，給予負擔分數較低（因為大家都看好它，但它要負重）
    static_df['Rating_int'] = pd.to_numeric(static_df['評分'], errors='coerce').fillna(0).astype(float)

    # 2. 計算最大評分
    max_rating = static_df['Rating_int'].max()
    
    # 3. 評分差異分數 (相對分數)
    # 加入條件判斷：如果最高評分大於 0 才進行除法，否則全給 0 分（或 100 分，取決於你的邏輯）
    if max_rating > 0:
        static_df['RatingDiffScore'] = (static_df['Rating_int'] / max_rating) * 100
    else:
        static_df['RatingDiffScore'] = 0.0
    
    # 4. 如果你最後一定要轉換回整數，請再次確保填補可能產生的 inf/nan
    static_df['RatingDiffScore'] = static_df['RatingDiffScore'].replace([np.inf, -np.inf], 0).fillna(0).astype(int)
    
    # --- 最終加權公式 (完全基於靜態數據) ---
    df = static_df.copy()
    
    df['TotalScore'] = (df['FormScore'] * 0.40) + \
                       (df['JockeyScore'] * 0.15) + \
                       (df['TrainerScore'] * 0.15) + \
                       (df['DrawScore'] * 0.20) + \
                       (df['RatingDiffScore'] * 0.10)
                       
    # 清理並輸出
    output_cols = ['馬名','馬齡','騎師','排位','練馬師','FormScore', 'JockeyScore', 'TrainerScore', 
                   'DrawScore', 'RatingDiffScore', 'TotalScore']
    
    # 只選取存在的欄位
    final_cols = [col for col in output_cols if col in df.columns]

    df = df[final_cols].sort_values('TotalScore', ascending=False)
    
    return df
    
def print_high_moneyflow_alerts(race_no, minutes, time_str):
    """
    計算 smart score，更新異常大額資金流警示 (MoneyFlow > 500)，並顯示 expander 表格
    """
    prediction_df = calculate_smart_score(race_no)
    
    if prediction_df.empty:
        st.warning(f"第 {race_no} 場目前沒有預測資料")
        return
    
    # ----------------------------------------------------
    # 1. 處理異常大額資金流警示 (MoneyFlow > 500)
    # ----------------------------------------------------
    high_flow_df = prediction_df[prediction_df['MoneyFlow'] > 500]
    
    if not high_flow_df.empty:
        new_alerts = []
        for horse_no, row in high_flow_df.iterrows():
            new_alerts.append({
                "分鐘": minutes,
                "時間": time_str,
                "馬號": horse_no,
                "當刻賠率": f"{row['Odds']:.1f}" if pd.notna(row['Odds']) else "-",
                "moneyflow": round(row['MoneyFlow'], 1)
            })
        new_alerts_df = pd.DataFrame(new_alerts)
        
        # 合併並去重（保留 moneyflow 最大的那一筆）
        combined_df = pd.concat(
            [st.session_state.high_moneyflow_alerts, new_alerts_df],
            ignore_index=True
        )
        
        st.session_state.high_moneyflow_alerts = (
            combined_df
            .sort_values(by='moneyflow', ascending=False)
            .drop_duplicates(subset=['時間', '馬號'], keep='first')
            .reset_index(drop=True)
        )
    
    # ----------------------------------------------------
    # 2. 顯示警示區塊
    # ----------------------------------------------------
    with st.expander("🚨 異常大額資金流紀錄 (MoneyFlow > 500)", expanded=False):
        if st.session_state.high_moneyflow_alerts.empty:
            st.info("目前尚無大於 500 的資金流紀錄。")
        else:
            display_alerts = (
                st.session_state.high_moneyflow_alerts
                .sort_values(by="分鐘", ascending=True)
                .copy()
            )
            display_alerts["moneyflow"] = display_alerts["moneyflow"].apply(lambda x: f"{x:.1f}")
            
            st.table(
                display_alerts[["時間", "馬號", "當刻賠率", "moneyflow"]],
                width='stretch',
                hide_index=True
            )

def print_prediction_table(race_no, title="🎯實時資金流綜合預測排名"):
    """
    計算 smart score 並顯示主要預測表格
    欄位：馬名、馬齡、騎師、排位、練馬師、當前賠率、近期資金流
    """
    prediction_df = calculate_smart_score(race_no)
    
    if prediction_df.empty:
        st.warning(f"第 {race_no} 場目前沒有預測資料")
        return
    
    display_df = prediction_df[['馬名', '馬齡', '騎師', '排位', '練馬師', 'Odds', 'MoneyFlow']].copy()
    display_df.columns = ['馬名', '馬齡', '騎師', '排位', '練馬師', '當前賠率', '近期資金流']
    
    display_df['當前賠率'] = display_df['當前賠率'].apply(lambda x: f"{x:.1f}")
    display_df['近期資金流'] = display_df['近期資金流'].apply(lambda x: f"{x:.1f}k")
    
    # 樣式
    st.markdown("""
        <style>
        .stTable td {
            white-space: nowrap !important;
            vertical-align: middle;
        }
        .stTable th {
            white-space: normal !important;
            min-width: 60px;
            font-size: 14px !important;
            line-height: 1.1;
        }
        </style>
        """, unsafe_allow_html=True)
    
    if title:
        st.markdown(f"### {title}")
    
    st.table(display_df.style.hide(axis='index'))
    
def calculate_money_flow_only(race_no):
    """
    只計算 Money Flow，不計算 Static Score。
    五階段 WIN 賠率：當刻、1、2、3、4 分鐘前。
    每分鐘按 4 格取樣；歷史資料不足顯示 NaN。
    """
    # 1. 取得 WIN 賠率
    odds_dict = st.session_state.get('odds_dict', {})
    if 'WIN' not in odds_dict or odds_dict['WIN'].empty:
        return pd.DataFrame()

    odds_df = odds_dict['WIN'].copy().sort_index()
    latest_odds = odds_df.iloc[-1].rename('Odds')

    # 每分鐘 4 格：當刻、4、8、12、16 格前
    odds_columns = {
        'Odds': 0,
        'OneMinOdds': 4,
        'TwoMinOdds': 8,
        'ThreeMinOdds': 12,
        'FourMinOdds': 16
    }

    odds_series = {}
    for column, rows_back in odds_columns.items():
        row_position = len(odds_df) - 1 - rows_back
        if row_position >= 0:
            odds_series[column] = odds_df.iloc[row_position].rename(column)
        else:
            odds_series[column] = pd.Series(
                np.nan,
                index=latest_odds.index,
                name=column
            )

    # 2. 計算 Money Flow（近期 10 筆）
    total_money_flow = pd.DataFrame(
        0.0,
        index=latest_odds.index,
        columns=['MoneyFlow']
    )

    diff_dict = st.session_state.get('diff_dict', {})
    for method in methodlist:
        if method in diff_dict and not diff_dict[method].empty:
            current_method_sum = diff_dict[method].tail(10).sum()
            total_money_flow['MoneyFlow'] = (
                total_money_flow['MoneyFlow'].add(
                    current_method_sum,
                    fill_value=0
                )
            )

    # 3. 合併賠率及資金流
    df = pd.concat(
        [
            odds_series['Odds'],
            odds_series['OneMinOdds'],
            odds_series['TwoMinOdds'],
            odds_series['ThreeMinOdds'],
            odds_series['FourMinOdds'],
            total_money_flow
        ],
        axis=1
    )

    # 只根據當刻賠率過濾退出馬匹
    df = df[~df['Odds'].isin([np.inf, -np.inf])]
    df = df[pd.notna(df['Odds'])]

    if df.empty:
        return pd.DataFrame()

    # 4. 加入馬匹基本資料
    race_dataframes = st.session_state.get('race_dataframes', {})
    static_df = race_dataframes.get(race_no)

    if static_df is None:
        static_df = race_dataframes.get(str(race_no))

    if static_df is None or static_df.empty:
        return pd.DataFrame()

    static_df = static_df.copy()

    try:
        df.index = df.index.astype(str)

        if '馬號' in static_df.columns:
            static_df = static_df.set_index('馬號')
        elif static_df.index.name != '馬號':
            static_df = static_df.reset_index().set_index('馬號')

        static_df.index = static_df.index.astype(str)

    except Exception as e:
        st.error(f"索引轉換錯誤: {e}")
        return pd.DataFrame()

    basic_cols = ['馬名', '馬齡', '排位', '騎師', '練馬師']
    available_cols = [
        col for col in basic_cols
        if col in static_df.columns
    ]

    df = df.join(static_df[available_cols], how='left')

    # 5. 排序
    if (df['MoneyFlow'] == 0).all():
        df = df.sort_values('Odds', ascending=True)
    else:
        df = df.sort_values('MoneyFlow', ascending=False)

    return df


def print_money_table(race_no, title="💰 Money Flow 專用表"):
    """
    顯示 Money Flow 表格。
    五階段賠率：當刻 - 1分鐘前 - 2分鐘前 - 3分鐘前 - 4分鐘前。
    每個箭咀比較相鄰時間點。
    歷史資料不足顯示 --。
    不限制顯示行數，不設表格內部捲動。
    """
    money_df = calculate_money_flow_only(race_no)

    if money_df.empty:
        st.warning(f"第 {race_no} 場目前沒有 Money Flow 資料")
        return

    # 1. 格式化賠率
    def format_odds(value):
        if pd.isna(value):
            return "--"
        try:
            value = float(value)
            if np.isinf(value):
                return "SCR"
            return f"{value:.1f}"
        except (TypeError, ValueError):
            return "--"

    # 2. 比較相鄰賠率
    def get_odds_arrow(newer, older):
        try:
            newer = float(newer)
            older = float(older)

            if not np.isfinite(newer) or not np.isfinite(older):
                return "--"

            if newer < older:
                return "↓"
            elif newer > older:
                return "↑"
            else:
                return "→"

        except (TypeError, ValueError):
            return "--"

    # 3. 五階段賠率格式
    def format_odds_change(row):
        odds_values = [
            row['Odds'],
            row['OneMinOdds'],
            row['TwoMinOdds'],
            row['ThreeMinOdds'],
            row['FourMinOdds']
        ]

        if pd.isna(odds_values[0]):
            return "--"

        parts = [format_odds(odds_values[0])]

        for i in range(1, 5):
            current_value = odds_values[i]

            if pd.isna(current_value):
                parts.append("--")
            else:
                previous_value = odds_values[i - 1]
                arrow = get_odds_arrow(
                    previous_value,
                    current_value
                )
                parts.append(
                    f"{format_odds(current_value)} {arrow}"
                )

        return " - ".join(parts)

    # 4. 建立顯示 DataFrame
    display_money = money_df.copy()
    display_money['賠率變化'] = display_money.apply(
        format_odds_change,
        axis=1
    )

    display_money = display_money[
        [
            '馬名',
            '馬齡',
            '排位',
            '騎師',
            '練馬師',
            '賠率變化',
            'MoneyFlow'
        ]
    ].copy()

    display_money.columns = [
        '馬名',
        '馬齡',
        '排位',
        '騎師',
        '練馬師',
        '當前賠率',
        '近期資金流'
    ]

    # 5. 格式化資金流
    display_money['近期資金流'] = display_money[
        '近期資金流'
    ].apply(
        lambda x: f"{x:.1f}k" if pd.notna(x) else "--"
    )

    # 6. 練馬師名稱縮短，完整名稱放在 Tooltip
    trainer_full = display_money['練馬師'].fillna('').astype(str)

    display_money['練馬師'] = trainer_full.apply(
        lambda x: x if len(x) <= 6 else x[:6] + '…'
    )

    tooltip_df = pd.DataFrame(
        '',
        index=display_money.index,
        columns=display_money.columns
    )
    tooltip_df['練馬師'] = trainer_full

    # 7. 建立 Pandas Styler
    styled_money = (
        display_money.style
        .hide(axis='index')
        .set_tooltips(
            tooltip_df,
            props=(
                "visibility:hidden; position:absolute; z-index:100; "
                "background-color:#222; color:white; "
                "border:1px solid #666; padding:5px; "
                "border-radius:4px; white-space:normal;"
            )
        )
        .set_properties(
            subset=['練馬師'],
            **{
                'white-space': 'nowrap',
                'max-width': '110px',
                'overflow': 'hidden',
                'text-overflow': 'ellipsis'
            }
        )
        .set_properties(
            subset=['當前賠率'],
            **{
                'white-space': 'normal',
                'min-width': '190px',
                'line-height': '1.6'
            }
        )
        .set_table_attributes(
            'style="width:100%; border-collapse:collapse;"'
        )
    )

    # --- 顯示標題 ---
    st.markdown(f"### {title}")
    
    #st.caption(
    #    "賠率順序：當刻 - 1分鐘前 - 2分鐘前 - 3分鐘前 - 4分鐘前\n"
    #    "箭咀比較相鄰賠率：↓ 下跌，↑ 上升，→ 不變；-- 代表沒有歷史資料。"
    #)
    
    # --- 使用 st.table 顯示全部馬匹 ---
    st.table(display_money.style.hide(axis='index'))

GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"

# ⚠️ 這串是從 bet.hkjc.com 抓到的白名單 query，不要改空白/換行/欄位
RACE_MEETINGS_QUERY = (
    'fragment raceFragment on Race{id no status raceName_en raceName_ch postTime '
    'country_en country_ch distance wageringFieldSize go_en go_ch ratingType '
    'raceTrack{description_en description_ch}raceCourse{description_en description_ch displayCode}'
    'claCode raceClass_en raceClass_ch judgeSigns{value_en}}'
    'fragment racingBlockFragment on RaceMeeting{'
    'jpEsts:pmPools(oddsTypes:[WIN PLA TCE TRI FF QTT DT TT SixUP]filters:["jackpot" "estimatedDividend"])'
    '{leg{number races}oddsType jackpot estimatedDividend mergedPoolId}'
    'poolInvs:pmPools(oddsTypes:[WIN PLA QIN QPL CWA CWB CWC IWN FCT TCE TRI FF QTT DBL TBL DT TT SixUP])'
    '{id leg{races}}'
    'penetrometerReadings(filters:["first"]){reading readingTime}'
    'hammerReadings(filters:["first"]){reading readingTime}'
    'changeHistories(filters:["top3"]){type time raceNo runnerNo horseName_ch horseName_en '
    'jockeyName_ch jockeyName_en scratchHorseName_ch scratchHorseName_en handicapWeight scrResvIndicator}}'
    'query raceMeetings($date:String $venueCode:String){timeOffset{rc}'
    'activeMeetings:raceMeetings{id venueCode date status races{no postTime status wageringFieldSize}'
    'poolInvs:pmPools(oddsTypes:[WIN PLA QIN QPL CWA CWB CWC IWN FCT TCE TRI FF QTT DBL TBL DT TT SixUP]){status}}'
    'raceMeetings(date:$date venueCode:$venueCode){id status venueCode date totalNumberOfRace '
    'currentNumberOfRace dateOfWeek meetingType totalInvestment country{code namech nameen seq}'
    'races{...raceFragment runners{id no standbyNo status name_ch name_en horse{id code}color '
    'barrierDrawNumber handicapWeight currentWeight currentRating internationalRating gearInfo '
    'racingColorFileName allowance trainerPreference last6run saddleClothNo trumpCard priority '
    'finalPosition deadHeat winOdds jockey{code name_en name_ch}trainer{code name_en name_ch}}}'
    'obSt:pmPools(oddsTypes:[WIN PLA]){leg{races}oddsType comingleStatus}'
    'poolInvs:pmPools(oddsTypes:[WIN PLA QIN QPL CWA CWB CWC IWN FCT TCE TRI FF QTT DBL TBL DT TT SixUP])'
    '{id leg{number races}status sellStatus oddsType investment mergedPoolId lastUpdateTime}'
    '...racingBlockFragment pmPools(oddsTypes:[]){id}'
    'jkcInstNo:foPools(oddsTypes:[JKC]filters:["top"]){instNo}'
    'tncInstNo:foPools(oddsTypes:[TNC]filters:["top"]){instNo}}}'
)


def fetch_post_times(date_str: str, venue: str) -> dict:
    """
    回傳 {race_no: datetime 或 None}
    例如 {1: datetime(2026, 10, 25, 12, 40, tzinfo=...), 2: ...}
    """
    payload = {
        "operationName": "raceMeetings",
        "variables": {
            "date": str(date_str),
            "venueCode": venue,
        },
        "query": RACE_MEETINGS_QUERY,
    }

    try:
        resp = requests.post(GRAPHQL_URL, headers=HEADERS, json=payload, timeout=15)
        data = resp.json()
    except Exception:
        return {}

    if data.get("errors"):
        return {}

    meetings = (data.get("data") or {}).get("raceMeetings") or []
    if not meetings:
        return {}

    result = {}
    for race in meetings[0].get("races") or []:
        try:
            race_no = int(race.get("no"))
        except (TypeError, ValueError):
            continue

        pt = race.get("postTime")  # "2026-10-25T12:40:00+08:00"
        if not pt:
            result[race_no] = None
            continue

        try:
            result[race_no] = datetime.fromisoformat(pt.replace("Z", "+00:00"))
        except Exception:
            result[race_no] = None

    return result

# 嘗試加載 Race Card
date_str = str(Date)
if not st.session_state.api_called:
    with st.spinner("載入賽事資料中..."):
        if place in ["ST","HV"]:
            race_card_data = fetch_race_card(date_str, place)
        else:
            race_card_data = fetch_race_card_oversea(date_str, place,race_no)

        post_time_dict = fetch_post_times(date_str, place)

        # 若你本來是從 race_card_data 組：
        if race_card_data:
            st.session_state.race_dataframes = {k: v['df'] for k, v in race_card_data.items()}
            # 優先用獨立抓到的 post_time
            st.session_state.post_time_dict = {
                k: post_time_dict.get(k) or v.get('post_time')
                for k, v in race_card_data.items()
            }
            st.session_state.api_called = True
        else:
            st.session_state.post_time_dict = post_time_dict

# --- 顯示賽事資訊 ---
if race_no in st.session_state.race_dataframes:
    pt = st.session_state.post_time_dict.get(race_no)
    pt_str = pt.strftime("%H:%M") if pt else "--:--"
    st.info(f"📍 {place} 第 {race_no} 場 | 🕒 開跑: {pt_str}")
    raw_horse_count = len(st.session_state.race_dataframes[race_no])
    with st.expander("查看排位表", expanded=False):
        st.dataframe(st.session_state.race_dataframes[race_no], width='stretch')
        # 放在排位表下方
        horse_count = st.number_input(
            "實際參賽馬匹數量",
            min_value=1,
            max_value=30,
            value=int(raw_horse_count),
            step=1,
            key=f"horse_count_input_{race_no}"
        )
else:
    st.warning("找不到此場次資料，請確認日期與場地。")
    horse_count = 12

# ==================== 5. 監控循環邏輯 ====================

methodlist = ['WIN', 'PLA', 'QIN', 'QPL','TRI'] # 簡化預設
time_delay = 10

# 3. 關鍵：判斷式必須使用手動覆蓋後的 horse_no，而不是舊的 len(...)
if horse_count < 7:
    print_list = ['WIN&QIN', 'PLA']
else:
    print_list = ['WIN&QIN', 'PLA&QPL']
if horse_count < 7:
    top_list = ['QIN']
else:
    top_list = ['QIN','QPL']
methodCHlist = ['連贏']
for method in methodlist:
    # 確保 odds_dict, investment_dict, overall_investment_dict, diff_dict 都有 WIN/PLA/QIN/QPL 鍵
    st.session_state.odds_dict.setdefault(method, pd.DataFrame())
    st.session_state.investment_dict.setdefault(method, pd.DataFrame())
    st.session_state.overall_investment_dict.setdefault(method, pd.DataFrame())
    st.session_state.diff_dict.setdefault(method, pd.DataFrame())
    
# 確保 overall 鍵存在於整體投注量和差異字典中
st.session_state.overall_investment_dict.setdefault('overall', pd.DataFrame())
st.session_state.diff_dict.setdefault('overall', pd.DataFrame())

# ==================== 5. 監控與顯示邏輯 (使用 Fragment 避免閃爍) ====================
placeholder = st.empty()

if monitoring_on:
    while monitoring_on:
        # --- 實時監控模式 (比賽當日) ---
        #st.markdown("### 🟢 實時監控與資金流預測中...")
        time_now = datetime.now()+timedelta(hours=8)
        time_str = time_now.strftime('%H:%M:%S')
    
        # 1. 抓取數據 (這裡需要您的實際抓取邏輯)
    
    
        odds = get_odds_data(Date, place, race_no, methodlist)
        investments = get_investment_data(Date, place, race_no, methodlist)
    
        if odds and investments:
            with st.spinner(f"更新數據中 ({time_str})..."):
                # 2. 處理數據
                # 這裡需要您的 
                save_odds_data(time_now,odds)
                save_investment_data(time_now,investments,odds)
                get_overall_investment(time_now,investments)
                weird_data(investments)
                change_overall(time_now)
                # 由於篇幅限制，假設已運行
                st.session_state.last_update = time_now
        
        # 3. 顯示結果
        with placeholder.container():
            HK_TZ = timezone(timedelta(hours=8))
            now_naive = datetime.now()
            now = now_naive + datere.relativedelta(hours=8)
            now = now.replace(tzinfo=HK_TZ)
            post_time_raw = st.session_state.post_time_dict.get(race_no)
            
            if post_time_raw is None:
                        time_str = "未載入"
            else:
                        # 確保 post_time 也有時區
                        if post_time_raw.tzinfo is None:
                            post_time = post_time_raw.replace(tzinfo=HK_TZ)
                        else:
                            post_time = post_time_raw  # 已有時區
                    
                        seconds_left = (post_time - now).total_seconds()
                        
                        if seconds_left <= 0:
                            time_str = "已開跑"
                            minutes = -1
                        else:
                            minutes = int(seconds_left // 60)
                            time_str = f"離開跑 {minutes} 分"  
            last_update_str = st.session_state.last_update.strftime('%H:%M:%S') if st.session_state.last_update else "N/A"
            status_icon = "🏁" if "已開跑" in time_str else "⏳"
    
            st.markdown(f"### {status_icon} {time_str} ｜ ⏱️ 最後同步時間：`{last_update_str}`")
            
            # A. 氣泡圖 (資金流向視覺化)
            if show_bubble:
                print_bubble(race_no, print_list)
            if show_bar:    
                print_bar_chart(time_now)
            if show_move_bar:
                print_plotly_advanced_bar(race_no,print_list)
            #plot_racing_monitor_dashboard()
            # B. 實時預測排名
            st.markdown(f"### {status_icon} {time_str} ｜ ⏱️ 最後同步時間：`{last_update_str}`")

            if show_moneyflow_alerts:
                print_high_moneyflow_alerts(race_no, minutes, time_str)

            if show_prediction_table:
                print_prediction_table(race_no)

                # 應用高亮函數
                #st.table(display_df.style.apply(highlight_top_realtime, axis=1).hide(axis='index'))                
                #if len(st.session_state.top_rank_history) > 20:
                    #st.session_state.top_rank_history.pop(0)
                #if len(st.session_state.top_4_history) > 80:
                    #st.session_state.top_4_history = st.session_state.top_4_history[4:]

                #st.markdown("### 🏆 第一名佔有率")
                #counts_1 = Counter(st.session_state.top_rank_history)
                #df_1 = pd.DataFrame({'馬名': list(counts_1.keys()), '次數': list(counts_1.values())})
                #fig1 = px.pie(df_1, values='次數', names='馬名', hole=0.4, color_discrete_sequence=px.colors.qualitative.Set3)
                #fig1.update_traces(
                        #textposition='auto',  # 自動判斷放裡面或外面
                        #textinfo='label+percent',
                        #insidetextorientation='horizontal' # 確保裡面的文字是水平的，比較好讀)
                #st.plotly_chart(fig1, width='stretch', key=f"top1_{time_now.strftime('%H%M%S')}")

                #col1, col2 = st.columns(2) # 使用左右兩欄顯示兩個圖
                
                    
            
                #with col2:
                    #st.markdown("### 🐎 頭 4 名出現頻率")
                    #counts_4 = Counter(st.session_state.top_4_history)
                    #df_4 = pd.DataFrame({'馬名': list(counts_4.keys()), '出現次數': list(counts_4.values())})
                    # 排序讓圖表更好看
                    #df_4 = df_4.sort_values(by='出現次數', ascending=False)
                    #fig4 = px.pie(df_4, values='出現次數', names='馬名', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
                    #fig4.update_traces(
                        #textposition='auto',
                        #textinfo='label+percent',
                        #insidetextorientation='horizontal'
                    #)
                    #st.plotly_chart(fig4, width='stretch', key=f"top4_{time_now.strftime('&H%M%S')}")
            if show_money_table:
                print_money_table(race_no)
                
            if show_tce:
                request_tce_investment(Date,place,race_no,time_now)
                tce_df = st.session_state.get("tce_investment_df", pd.DataFrame())
                tce_result = analyze_tce_investment(tce_df, race_no)
                #if tce_df is not None and not tce_df.empty:
                    #print_top_tce(tce_df, race_no)
                
            if show_top:
                print_top()
                
            if show_qin_overall_heat_table:
                render_qin_overall_heat_table(
                    qin_df=st.session_state.overall_investment_dict.get('QIN'),
                    win_odds_df=st.session_state.odds_dict.get('WIN'),
                    max_minutes=10  # 自動拉取最近 15 分鐘的數據 (共 15 個欄位)
                )
                #st.write(st.session_state.overall_investment_dict.get('QIN'))
                
            if show_henery:
                print_henery_model(gamma=1.18)
                
            if save_db:
                # --- 策略 B：常規賠率 Snapshot 降頻寫入 (例如每 60 秒一次) ---
                current_timestamp = time.time()
                
                # 檢查距離上一次寫入是否已滿 60 秒 (1 分鐘)
                if current_timestamp - st.session_state.last_db_save >= 60:
                    try:
                        # 整理準備寫入的資料格式 (以賠率/資金流快照為例)
                        prediction_df = calculate_smart_score(race_no)
                        
                        if not prediction_df.empty:
                            snapshot_data = []
                            for horse_no, row in prediction_df.iterrows():
                                snapshot_data.append({
                                    "race_date": date_str,
                                    "venue": place,
                                    "race_no": race_no,
                                    "timestamp": time_now.isoformat(),
                                    "horse_no": horse_no,
                                    "horse_name": row['馬名'],
                                    "odds": float(row['Odds']) if pd.notna(row['Odds']) else None,
                                    "moneyflow": float(row['MoneyFlow']) if pd.notna(row['MoneyFlow']) else 0.0
                                })
                            
                            # 批量寫入 Supabase
                            supabase.table("horse_odds_snapshots").insert(snapshot_data).execute()
                            
                            # 關鍵：成功寫入後，更新最後寫入時間
                            st.session_state.last_db_save = current_timestamp
                            st.toast(f"☁️ 已成功同步 1 分鐘快照至 Supabase ({time_str})")
                            
                    except Exception as e:
                        # 加上 try-except 避免 DB 異常導致 10 秒監控循環崩潰
                        print(f"[Supabase 傳送失敗]: {e}")

            if show_tri and 'TRI' in st.session_state.odds_dict and not st.session_state.odds_dict['TRI'].empty:
                st.markdown("### 三重彩 (單T) 賠率排名")
                tables = top(st.session_state.odds_dict['TRI'], st.session_state.investment_dict['TRI'], 'TRI')
                if tables["main_table"]:
                    st.write(tables["main_table"].to_html(), unsafe_allow_html=True)
                if tables.get("notice_table"):
                    st.write(tables["notice_table"].to_html(), unsafe_allow_html=True)
        
            if show_henery_tri:
                print_henery_model_tri(gamma=1.18)
                
            time.sleep(time_delay)
        


else:
    # 4. 賽前預測模式 (靜態)
    st.markdown("### 🔍 賽前靜態預測分析")
    st.info("由於缺乏實時賠率和資金流數據，本分析完全基於馬匹、騎師和場地等靜態資訊。")

    # 執行靜態預測
    static_prediction_df = calculate_smart_score_static(race_no)
    if not static_prediction_df.empty:
        # 整理顯示格式
        display_df = static_prediction_df.copy()
        display_df = display_df[['馬名','馬齡','騎師','排位','練馬師', 'FormScore', 'JockeyScore', 'TrainerScore', 
                   'DrawScore', 'RatingDiffScore', 'TotalScore']]
        display_df.columns = ['馬名','馬齡','騎師','排位','練馬師','近績狀態分','騎師分','練馬師分', '檔位優勢分', '評分負擔分', '🏆 靜態預測分']

        # 格式化
        display_df['近績狀態分'] = display_df['近績狀態分'].astype(int)
        display_df['騎師分'] = display_df['騎師分'].astype(int)
        display_df['練馬師分'] = display_df['練馬師分'].astype(int)
        display_df['檔位優勢分'] = display_df['檔位優勢分'].astype(int)
        display_df['評分負擔分'] = display_df['評分負擔分'].astype(int)
        display_df['🏆 靜態預測分'] = display_df['🏆 靜態預測分'].apply(lambda x: f"{x:.1f}")


        st.dataframe(display_df, width='stretch')
