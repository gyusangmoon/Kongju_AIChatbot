"""app.py를 함수별 실행 시간 측정과 함께 실행합니다.

    streamlit run kongju_rag_chatbot/app_with_function_timing.py

예전에는 app.py 전체를 복사해 두어 두 파일이 서로 다르게 수정되는 문제가 있었으므로,
이제는 프로파일러만 켠 뒤 app.py를 그대로 실행합니다.
로그: kongju_rag_chatbot/times/function_times_<시작시각>.txt
"""

import runpy
from pathlib import Path

from times_profiler import start

APP_FILE = Path(__file__).resolve().with_name("app.py")

start()
runpy.run_path(str(APP_FILE), run_name="__main__")
